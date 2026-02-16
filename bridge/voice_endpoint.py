"""FastAPI WebSocket endpoint for voice streaming.

Routes /voice/stream to a VoiceSession per client.
"""

import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from .voice_session import VoiceSession

logger = logging.getLogger(__name__)

voice_router = APIRouter()


@voice_router.websocket("/voice/stream")
async def voice_stream(ws: WebSocket):
    """WebSocket endpoint for push-to-talk voice conversations.

    Protocol:
        Client sends hello -> Bridge replies hello_ack
        Client sends binary Opus frames (16kHz mono 20ms)
        Client sends {"type": "speech_end"} to finalize
        Bridge replies with transcript, status, response_text, audio frames, audio_end
    """
    await ws.accept()
    session_id = uuid.uuid4().hex
    session = VoiceSession(ws, session_id)
    logger.info(f"[{session_id[:8]}] Voice client connected")

    try:
        while True:
            data = await ws.receive()

            if data.get("type") == "websocket.disconnect":
                break

            if "bytes" in data and data["bytes"] is not None:
                await session.handle_message(data["bytes"])
            elif "text" in data and data["text"] is not None:
                await session.handle_message(data["text"])

    except WebSocketDisconnect:
        logger.info(f"[{session_id[:8]}] Voice client disconnected")
    except Exception as e:
        logger.error(f"[{session_id[:8]}] Voice stream error: {e}")
    finally:
        await session.cleanup()
        if ws.client_state == WebSocketState.CONNECTED:
            try:
                await ws.close()
            except Exception:
                pass
        logger.info(f"[{session_id[:8]}] Voice session ended")
