"""Per-client voice session orchestrator.

Wires together: client WebSocket <-> Opus codec <-> Deepgram STT <-> OpenClaw LLM <-> ElevenLabs TTS

Each session gets its own OpenClaw connection (URL/token from client hello)
and uses per-session STT/TTS API keys (from hello, falling back to env vars).
"""

import asyncio
import json
import logging
from dataclasses import dataclass

from fastapi import WebSocket

from .audio_codec import OpusDecoder, OpusEncoder
from .config import DEEPGRAM_API_KEY, ELEVENLABS_API_KEY
from .deepgram_stt import DeepgramSTT
from .elevenlabs_tts import ElevenLabsTTS
from .openclaw_client import OpenClawClient

logger = logging.getLogger(__name__)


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

        # Audio codecs
        self._opus_decoder = OpusDecoder()
        self._opus_encoder = OpusEncoder()

        # Per-session OpenClaw client (created on hello)
        self._openclaw: OpenClawClient | None = None

        # STT client (created per utterance)
        self._stt: DeepgramSTT | None = None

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
        """Decode Opus from client and forward PCM to Deepgram."""
        if self.state != "listening" or not self._stt:
            # First audio frame while idle -> start listening
            if self.state == "idle":
                await self._start_listening()
                if not self._stt:
                    return
            else:
                return
        try:
            pcm = self._opus_decoder.decode(opus_frame)
            await self._stt.send_audio(pcm)
        except Exception as e:
            self._log("error", f"Audio decode/send error: {e}")

    async def _handle_json(self, text: str):
        """Handle a JSON control message from the client."""
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return

        msg_type = msg.get("type")
        self._log("debug", f"Received: {msg_type}")

        if msg_type == "hello":
            self._log("info", f"Hello payload: {json.dumps(msg, indent=2)}")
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

            self._log("debug", "Sending hello_ack...")
            await self._send_json({
                "type": "hello",
                "sessionId": self.session_id,
            })
            self._log("debug", "hello_ack sent")

        elif msg_type == "speech_end":
            self._log("debug", "Speech end received")
            if self.state == "listening":
                asyncio.create_task(self._process_utterance())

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

            # Send response text to client
            await self._send_json({
                "type": "response_text",
                "text": response_text,
                "partial": False,
            })

            # 3. Stream TTS audio back
            self._set_state("streaming_tts")
            await self._send_json({"type": "status", "stage": "speaking"})
            await self._stream_tts(response_text)

            # Signal audio complete
            await self._send_json({"type": "audio_end"})
            self._log("debug", "Audio stream complete")

        except Exception as e:
            self._log("error", f"Process error: {e}")
            await self._send_json({
                "type": "error",
                "message": str(e),
            })
        finally:
            self._set_state("idle")

    async def _stream_tts(self, text: str):
        """Send text to ElevenLabs and stream Opus audio back to client."""
        if not ELEVENLABS_API_KEY:
            await self._send_json({
                "type": "error",
                "message": "ELEVENLABS_API_KEY not configured on bridge",
            })
            return

        self._opus_encoder = OpusEncoder()  # fresh encoder
        frame_count = 0

        async def on_audio(pcm_bytes: bytes):
            nonlocal frame_count
            frames = self._opus_encoder.encode(pcm_bytes)
            for frame in frames:
                await self.ws.send_bytes(frame)
                frame_count += 1

        tts = ElevenLabsTTS(on_audio=on_audio)

        try:
            await tts.connect()
            await tts.send_text(text)
            await tts.flush_and_close()

            # Flush any remaining PCM in the Opus encoder buffer
            for frame in self._opus_encoder.flush():
                await self.ws.send_bytes(frame)
                frame_count += 1

            self._log("debug", f"TTS sent {frame_count} Opus frames")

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
