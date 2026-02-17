"""Per-client voice session orchestrator.

Wires together: client WebSocket <-> Opus codec <-> Deepgram STT <-> OpenClaw LLM <-> ElevenLabs TTS

Each session gets its own OpenClaw connection (URL/token from client hello)
and uses per-session STT/TTS API keys (from hello, falling back to env vars).
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass

from fastapi import WebSocket

from .audio_codec import OUTPUT_FRAME_MS, OpusDecoder, OpusEncoder
from .config import DEEPGRAM_API_KEY, ELEVENLABS_API_KEY
from .deepgram_stt import DeepgramSTT
from .elevenlabs_tts import ElevenLabsTTS
from .openclaw_client import OpenClawClient

logger = logging.getLogger(__name__)

# Same sentence boundary regex as the gateway (cheeko-chat.ts)
SENTENCE_BOUNDARY_RE = re.compile(r'(?<=[.!?])\s+')

# Silence pause between sentences in milliseconds
SENTENCE_PAUSE_MS = 300


@dataclass
class SessionConfig:
    """Credentials extracted from the client's hello message."""
    openclaw_url: str = ""
    openclaw_token: str = ""

    @classmethod
    def from_hello(cls, msg: dict) -> "SessionConfig":
        """Parse openclaw credentials from a hello message."""
        oc = msg.get("openclaw", {})
        return cls(
            openclaw_url=oc.get("url", ""),
            openclaw_token=oc.get("token", ""),
        )


class VoiceSession:
    """One instance per connected voice client.

    State machine: IDLE -> LISTENING -> PROCESSING -> IDLE
    """

    def __init__(self, ws: WebSocket, session_id: str):
        self.ws = ws
        self.session_id = session_id
        self.state = "idle"
        self.cfg: SessionConfig | None = None
        self.is_esp32 = False

        # Audio codecs
        self._opus_decoder = OpusDecoder()
        self._opus_encoder = OpusEncoder()

        # Per-session OpenClaw client (created on hello)
        self._openclaw: OpenClawClient | None = None

        # STT client (created per utterance)
        self._stt: DeepgramSTT | None = None

        # Track processing task for abort support
        self._processing_task: asyncio.Task | None = None

    def _log(self, level: str, msg: str):
        """Log with session prefix."""
        getattr(logger, level)(f"[{self.session_id[:8]}] {msg}")

    def _set_state(self, new_state: str):
        """Transition state with debug logging."""
        old = self.state
        self.state = new_state
        self._log("debug", f"State: {old} -> {new_state}")

    async def handle_message(self, data):
        """Route an incoming WebSocket message (binary or text)."""
        if isinstance(data, bytes):
            await self._handle_audio(data)
        else:
            await self._handle_json(data)

    async def _handle_audio(self, opus_frame: bytes):
        """Forward Opus frames directly to Deepgram (no decode needed)."""
        if self.state != "listening" or not self._stt:
            # First audio frame while idle -> start listening
            if self.state == "idle":
                await self._start_listening()
                if not self._stt:
                    return
            else:
                return
        try:
            await self._stt.send_audio(opus_frame)
        except Exception as e:
            self._log("error", f"Audio send error: {e}")

    async def _handle_json(self, text: str):
        """Handle a JSON control message from the client."""
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return

        msg_type = msg.get("type")
        self._log("debug", f"Received: {msg_type}")

        if msg_type == "hello":
            self._log("info", f"Incoming hello message: {json.dumps(msg, indent=2)}")

            # Detect ESP32 client (same heuristic as gateway)
            self.is_esp32 = bool(
                msg.get("transport") or msg.get("audio_params") or isinstance(msg.get("version"), (int, float))
            )
            self._log("info", f"Client type: {'ESP32' if self.is_esp32 else 'voice_client'}")

            # Extract per-session config from hello
            self.cfg = SessionConfig.from_hello(msg)
            device_id = msg.get("deviceId", "unknown")
            self._log("info", f"Hello from device {device_id}")

            # Connect to the client's OpenClaw instance
            if self.cfg.openclaw_url:
                self._log("info", f"Connecting to OpenClaw at {self.cfg.openclaw_url}")
                self._openclaw = OpenClawClient(
                    url=self.cfg.openclaw_url,
                    token=self.cfg.openclaw_token,
                )
                try:
                    await self._openclaw.connect()
                    self._log("info", "OpenClaw connected")
                except Exception as e:
                    self._log("error", f"OpenClaw connect failed: {e}")
                    self._openclaw = None
                    await self._send_json({
                        "type": "error",
                        "message": f"Failed to connect to OpenClaw: {e}",
                    })

            # Send hello response matching client protocol
            if self.is_esp32:
                hello_response = {
                    "type": "hello",
                    "transport": "websocket",
                    "session_id": self.session_id,
                    "audio_params": {
                        "format": "opus",
                        "sample_rate": 24000,
                        "channels": 1,
                        "frame_duration": 60,
                    },
                }
            else:
                hello_response = {
                    "type": "hello",
                    "sessionId": self.session_id,
                }
            self._log("info", f"Outgoing hello response message: {json.dumps(hello_response, indent=2)}")
            await self._send_json(hello_response)
            self._log("info", "Hello response sent")

        elif msg_type == "listen":
            # ESP32 listen:start / listen:stop
            state = msg.get("state")
            if state == "start":
                self._log("info", "Listen start received")
                # If busy (TTS/LLM), abort first — same as gateway
                if self.state != "idle":
                    self._log("info", f"Aborting current state ({self.state}) for new listen")
                    await self._handle_abort()
                await self._start_listening()
            elif state == "stop":
                self._log("info", "Listen stop received")
                if self.state == "listening":
                    self._processing_task = asyncio.create_task(self._process_utterance())

        elif msg_type == "speech_end":
            self._log("debug", "Speech end received")
            if self.state == "listening":
                self._processing_task = asyncio.create_task(self._process_utterance())

        elif msg_type == "abort":
            self._log("info", f"Abort received: {msg.get('reason', 'unknown')}")
            await self._handle_abort()

    async def _start_listening(self):
        """Begin a new STT session."""
        if self.state != "idle":
            return

        if not DEEPGRAM_API_KEY:
            await self._send_json({
                "type": "error",
                "message": "DEEPGRAM_API_KEY not configured on bridge",
            })
            return

        self._set_state("listening")
        self._opus_decoder = OpusDecoder()  # fresh decoder per utterance

        async def on_transcript(text: str, is_final: bool):
            tag = "FINAL" if is_final else "partial"
            self._log("debug", f"STT [{tag}]: {text}")
            await self._send_json({
                "type": "transcript",
                "text": text,
                "partial": not is_final,
            })

        self._stt = DeepgramSTT(on_transcript=on_transcript)
        await self._stt.connect()

    async def _handle_abort(self):
        """Cancel in-progress STT/LLM/TTS and return to idle."""
        # Cancel processing task if running
        if self._processing_task and not self._processing_task.done():
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass
            self._processing_task = None

        # Close STT
        if self._stt:
            await self._stt.close()
            self._stt = None

        # Signal stop to client
        if self.is_esp32:
            await self._send_json({"type": "tts", "state": "stop"})
        else:
            await self._send_json({"type": "audio_end"})

        self._set_state("idle")
        self._log("info", "Abort complete, back to idle")

    async def _process_utterance(self):
        """Finalize STT, query LLM, stream TTS back to client."""
        self._set_state("processing_stt")

        try:
            # 1. Finalize Deepgram to get final transcript
            transcript = ""
            if self._stt:
                transcript = await self._stt.finalize()
                await self._stt.close()
                self._stt = None

            if not transcript.strip():
                self._log("info", "Empty transcript, skipping")
                self._set_state("idle")
                return

            self._log("info", f"Transcript: {transcript}")

            # Send final transcript to client
            if self.is_esp32:
                await self._send_json({"type": "stt", "text": transcript})
            else:
                await self._send_json({
                    "type": "transcript",
                    "text": transcript,
                    "partial": False,
                })

            # 2. Query OpenClaw LLM
            if not self._openclaw:
                await self._send_json({
                    "type": "error",
                    "message": "No OpenClaw connection (missing credentials in hello)",
                })
                self._set_state("idle")
                return

            self._set_state("querying_llm")
            await self._send_json({"type": "status", "stage": "thinking"})
            self._log("info", f"Querying OpenClaw: {transcript[:80]}")

            try:
                result, _ = await self._openclaw.send_message_with_quick_timeout(
                    transcript,
                    quick_timeout=60.0,
                    full_timeout=120.0,
                )
                if result is None:
                    result = "Sorry, the request timed out."
            except Exception as e:
                self._log("error", f"OpenClaw error: {e}")
                result = "Sorry, I encountered an error processing your request."

            response_text = result.strip()
            if not response_text:
                response_text = "I didn't get a response."

            self._log("info", f"OpenClaw response ({len(response_text)} chars): {response_text[:120]}")

            # 3. Stream TTS audio back — sentence by sentence
            self._set_state("streaming_tts")

            # Split response into sentences (same regex as gateway)
            sentences = [s.strip() for s in SENTENCE_BOUNDARY_RE.split(response_text) if s.strip()]
            if not sentences:
                sentences = [response_text]
            self._log("info", f"TTS: {len(sentences)} sentence(s) to speak")

            if self.is_esp32:
                await self._send_json({"type": "tts", "state": "start"})
            else:
                await self._send_json({
                    "type": "response_text",
                    "text": response_text,
                    "partial": False,
                })
                await self._send_json({"type": "status", "stage": "speaking"})

            for i, sentence in enumerate(sentences):
                self._log("info", f"TTS sentence {i+1}/{len(sentences)}: {sentence[:80]}")

                # Send sentence_start per sentence
                if self.is_esp32:
                    await self._send_json({"type": "tts", "state": "sentence_start", "text": sentence})

                # Stream TTS audio for this sentence
                await self._stream_tts(sentence)

                # Insert silence pause between sentences (not after the last one)
                if i < len(sentences) - 1:
                    self._log("debug", f"Inserting {SENTENCE_PAUSE_MS}ms silence between sentences")
                    for silence_frame in self._opus_encoder.generate_silence(SENTENCE_PAUSE_MS):
                        await self.ws.send_bytes(silence_frame)

            # Signal audio complete
            if self.is_esp32:
                await self._send_json({"type": "tts", "state": "stop"})
            else:
                await self._send_json({"type": "audio_end"})
            self._log("debug", "Audio stream complete")

        except asyncio.CancelledError:
            self._log("info", "Processing cancelled (abort)")
            raise
        except Exception as e:
            self._log("error", f"Process error: {e}")
            await self._send_json({
                "type": "error",
                "message": str(e),
            })
        finally:
            self._processing_task = None
            self._set_state("idle")

    async def _stream_tts(self, text: str):
        """Send text to ElevenLabs and stream Opus audio back to client.

        Frames are paced at real-time rate (60ms apart) to prevent
        buffer overflow on the client — same as gateway's paceFrames().
        """
        if not ELEVENLABS_API_KEY:
            await self._send_json({
                "type": "error",
                "message": "ELEVENLABS_API_KEY not configured on bridge",
            })
            return

        self._opus_encoder = OpusEncoder()  # fresh encoder
        frame_count = 0
        frame_interval = OUTPUT_FRAME_MS / 1000.0  # 0.06s per frame
        last_send_time = 0.0
        loop = asyncio.get_event_loop()

        async def _send_paced(frame: bytes):
            """Send a single Opus frame, pacing at real-time rate."""
            nonlocal frame_count, last_send_time
            now = loop.time()
            if last_send_time > 0:
                elapsed = now - last_send_time
                if elapsed < frame_interval:
                    await asyncio.sleep(frame_interval - elapsed)
            await self.ws.send_bytes(frame)
            last_send_time = loop.time()
            frame_count += 1

        async def on_audio(pcm_bytes: bytes):
            frames = self._opus_encoder.encode(pcm_bytes)
            for frame in frames:
                await _send_paced(frame)

        tts = ElevenLabsTTS(on_audio=on_audio)

        try:
            await tts.connect()
            await tts.send_text(text)
            await tts.flush_and_close()

            # Flush any remaining PCM in the Opus encoder buffer
            for frame in self._opus_encoder.flush():
                await _send_paced(frame)

            self._log("debug", f"TTS sent {frame_count} Opus frames (paced at {OUTPUT_FRAME_MS}ms)")

        except Exception as e:
            self._log("error", f"TTS error: {e}")
        finally:
            await tts.close()

    async def _send_json(self, obj: dict):
        """Send a JSON message to the client."""
        try:
            self._log("debug", f"Sending: {obj.get('type', 'unknown')}")
            await self.ws.send_json(obj)
        except Exception as e:
            self._log("error", f"Send error ({obj.get('type', '?')}): {e}")

    async def cleanup(self):
        """Clean up STT/TTS/OpenClaw connections."""
        if self._stt:
            await self._stt.close()
            self._stt = None
        if self._openclaw:
            await self._openclaw.disconnect()
            self._openclaw = None
