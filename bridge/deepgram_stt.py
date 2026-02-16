"""Streaming speech-to-text client using Deepgram's WebSocket API.

No SDK — uses raw websockets to wss://api.deepgram.com/v1/listen.
"""

import asyncio
import inspect
import json
import logging
from typing import Awaitable, Callable, Optional, Union

import websockets

from .config import DEEPGRAM_API_KEY, DEEPGRAM_MODEL

logger = logging.getLogger(__name__)

DEEPGRAM_WS_URL = "wss://api.deepgram.com/v1/listen"


class DeepgramSTT:
    """Streaming STT client that sends PCM audio and receives transcripts."""

    def __init__(
        self,
        on_transcript: Optional[Callable[[str, bool], Union[None, Awaitable[None]]]] = None,
        api_key: str = "",
        model: str = "",
    ):
        """
        Args:
            on_transcript: Called with (text, is_final) for each transcript result.
                           Can be sync or async.
            api_key: Deepgram API key. Falls back to DEEPGRAM_API_KEY env var.
            model: Deepgram model. Falls back to DEEPGRAM_MODEL env var.
        """
        self.on_transcript = on_transcript
        self._api_key = api_key or DEEPGRAM_API_KEY
        self._model = model or DEEPGRAM_MODEL
        self._ws = None
        self._recv_task: Optional[asyncio.Task] = None
        self._final_transcript = ""
        self._finalize_event = asyncio.Event()

    async def connect(self):
        """Open a streaming connection to Deepgram."""
        params = (
            f"?encoding=linear16"
            f"&sample_rate=16000"
            f"&channels=1"
            f"&model={self._model}"
            f"&interim_results=true"
            f"&punctuate=true"
        )
        url = DEEPGRAM_WS_URL + params
        headers = {"Authorization": f"Token {self._api_key}"}

        logger.info("Connecting to Deepgram STT...")
        self._ws = await websockets.connect(url, additional_headers=headers)
        self._finalize_event.clear()
        self._final_transcript = ""
        self._recv_task = asyncio.create_task(self._recv_loop())
        logger.info("Deepgram STT connected")

    async def send_audio(self, pcm_bytes: bytes):
        """Send raw PCM audio bytes (16-bit LE, 16kHz mono) to Deepgram."""
        if self._ws:
            await self._ws.send(pcm_bytes)

    async def finalize(self) -> str:
        """Send CloseStream message and wait for the final transcript.

        Returns the final transcript text.
        """
        if not self._ws:
            return self._final_transcript

        # Deepgram's CloseStream message triggers final results
        try:
            await self._ws.send(json.dumps({"type": "CloseStream"}))
        except Exception as e:
            logger.warning(f"Error sending CloseStream: {e}")

        # Wait for the final transcript (recv_loop sets the event)
        try:
            await asyncio.wait_for(self._finalize_event.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("Timeout waiting for final Deepgram transcript")

        return self._final_transcript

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
        """Receive and process messages from Deepgram."""
        try:
            async for raw_msg in self._ws:
                try:
                    msg = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue

                msg_type = msg.get("type")

                if msg_type == "Results":
                    channel = msg.get("channel", {})
                    alternatives = channel.get("alternatives", [])
                    if not alternatives:
                        continue

                    text = alternatives[0].get("transcript", "")
                    is_final = msg.get("is_final", False)

                    if text.strip():
                        if self.on_transcript:
                            ret = self.on_transcript(text, is_final)
                            if inspect.isawaitable(ret):
                                await ret

                        if is_final:
                            # Accumulate final segments (Deepgram may send
                            # multiple is_final=True results for long speech)
                            if self._final_transcript:
                                self._final_transcript += " " + text
                            else:
                                self._final_transcript = text

                elif msg_type == "Metadata":
                    # Connection metadata, ignore
                    pass

                elif msg_type == "Error":
                    logger.error(f"Deepgram error: {msg}")

        except websockets.ConnectionClosed:
            logger.debug("Deepgram connection closed")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Deepgram recv error: {e}")
        finally:
            self._finalize_event.set()
