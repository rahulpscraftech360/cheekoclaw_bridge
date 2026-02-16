"""Streaming text-to-speech client using ElevenLabs WebSocket API.

Sends text, receives raw PCM audio (24kHz 16-bit mono) for Opus encoding.
"""

import asyncio
import base64
import inspect
import json
import logging
from typing import Awaitable, Callable, Optional, Union

import websockets

from .config import ELEVENLABS_API_KEY, ELEVENLABS_MODEL_ID, ELEVENLABS_VOICE_ID

logger = logging.getLogger(__name__)

ELEVENLABS_WS_URL = "wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input"


class ElevenLabsTTS:
    """Streaming TTS client that sends text and receives PCM audio chunks."""

    def __init__(
        self,
        on_audio: Optional[Callable[[bytes], Union[None, Awaitable[None]]]] = None,
        on_done: Optional[Callable[[], Union[None, Awaitable[None]]]] = None,
        api_key: str = "",
        voice_id: str = "",
        model_id: str = "",
    ):
        """
        Args:
            on_audio: Called with raw PCM bytes (16-bit LE, 24kHz mono) for each chunk.
                      Can be sync or async.
            on_done: Called when the audio stream is complete. Can be sync or async.
            api_key: ElevenLabs API key. Falls back to ELEVENLABS_API_KEY env var.
            voice_id: ElevenLabs voice ID. Falls back to ELEVENLABS_VOICE_ID env var.
            model_id: ElevenLabs model ID. Falls back to ELEVENLABS_MODEL_ID env var.
        """
        self.on_audio = on_audio
        self.on_done = on_done
        self._api_key = api_key or ELEVENLABS_API_KEY
        self._voice_id = voice_id or ELEVENLABS_VOICE_ID
        self._model_id = model_id or ELEVENLABS_MODEL_ID
        self._ws = None
        self._recv_task: Optional[asyncio.Task] = None
        self._done_event = asyncio.Event()

    async def connect(self):
        """Open a streaming connection to ElevenLabs."""
        url = ELEVENLABS_WS_URL.format(voice_id=self._voice_id)
        url += f"?model_id={self._model_id}&output_format=pcm_24000"

        logger.info("Connecting to ElevenLabs TTS...")
        self._ws = await websockets.connect(
            url,
            additional_headers={"xi-api-key": self._api_key},
        )
        self._done_event.clear()

        # Send initial BOS (beginning of stream) message
        bos = {
            "text": " ",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            },
            "generation_config": {
                "flush": True,
            },
        }
        await self._ws.send(json.dumps(bos))

        self._recv_task = asyncio.create_task(self._recv_loop())
        logger.info("ElevenLabs TTS connected")

    async def send_text(self, text: str):
        """Send text to be synthesized. Can be called multiple times for streaming."""
        if not self._ws:
            return
        msg = {
            "text": text,
            "generation_config": {"flush": True},
        }
        await self._ws.send(json.dumps(msg))

    async def flush_and_close(self):
        """Send EOS (end of stream) and wait for all audio to arrive."""
        if not self._ws:
            return

        # Send empty-string EOS to signal end of input
        eos = {"text": ""}
        try:
            await self._ws.send(json.dumps(eos))
        except Exception as e:
            logger.warning(f"Error sending EOS: {e}")

        # Wait for the recv loop to finish (server closes after final audio)
        try:
            await asyncio.wait_for(self._done_event.wait(), timeout=30.0)
        except asyncio.TimeoutError:
            logger.warning("Timeout waiting for ElevenLabs audio completion")

    async def close(self):
        """Close the connection and cancel the receive loop."""
        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        self._recv_task = None

        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    async def _recv_loop(self):
        """Receive audio chunks from ElevenLabs."""
        try:
            async for raw_msg in self._ws:
                try:
                    msg = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue

                # Audio chunk: base64-encoded PCM
                audio_b64 = msg.get("audio")
                if audio_b64:
                    pcm_bytes = base64.b64decode(audio_b64)
                    if pcm_bytes and self.on_audio:
                        ret = self.on_audio(pcm_bytes)
                        if inspect.isawaitable(ret):
                            await ret

                # Check if this is the final chunk
                is_final = msg.get("isFinal", False)
                if is_final:
                    logger.debug("ElevenLabs stream complete (isFinal)")
                    break

        except websockets.ConnectionClosed:
            logger.debug("ElevenLabs connection closed")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"ElevenLabs recv error: {e}")
        finally:
            if self.on_done:
                ret = self.on_done()
                if inspect.isawaitable(ret):
                    await ret
            self._done_event.set()
