"""Opus encode/decode utilities for the voice pipeline.

- decode_client_opus: Opus frame (16kHz mono) → raw PCM bytes for Deepgram
- encode_tts_to_opus: PCM chunk (24kHz mono) → list of 20ms Opus frames for client
"""

import logging

import opuslib

logger = logging.getLogger(__name__)

# Client mic audio: 16kHz mono, 20ms frames
INPUT_SAMPLE_RATE = 16000
INPUT_CHANNELS = 1
INPUT_FRAME_MS = 20
INPUT_SAMPLES_PER_FRAME = INPUT_SAMPLE_RATE * INPUT_FRAME_MS // 1000  # 320

# TTS output audio: 24kHz mono, 20ms frames
OUTPUT_SAMPLE_RATE = 24000
OUTPUT_CHANNELS = 1
OUTPUT_FRAME_MS = 20
OUTPUT_SAMPLES_PER_FRAME = OUTPUT_SAMPLE_RATE * OUTPUT_FRAME_MS // 1000  # 480
OUTPUT_FRAME_BYTES = OUTPUT_SAMPLES_PER_FRAME * 2  # 960 bytes (16-bit PCM)


class OpusDecoder:
    """Decode incoming Opus frames from the client (16kHz mono)."""

    def __init__(self):
        self._decoder = opuslib.Decoder(INPUT_SAMPLE_RATE, INPUT_CHANNELS)

    def decode(self, opus_frame: bytes) -> bytes:
        """Decode a single Opus frame to raw PCM (16-bit LE, 16kHz mono)."""
        return self._decoder.decode(opus_frame, INPUT_SAMPLES_PER_FRAME)


class OpusEncoder:
    """Encode PCM from TTS (24kHz mono) into Opus frames for the client.

    ElevenLabs sends variable-size PCM chunks. This encoder buffers and
    produces fixed 20ms Opus frames (480 samples = 960 bytes at 24kHz).
    """

    def __init__(self):
        self._encoder = opuslib.Encoder(
            OUTPUT_SAMPLE_RATE, OUTPUT_CHANNELS, opuslib.APPLICATION_AUDIO
        )
        self._buffer = b""

    def encode(self, pcm_chunk: bytes) -> list[bytes]:
        """Feed a PCM chunk, return zero or more Opus frames."""
        self._buffer += pcm_chunk
        frames = []
        while len(self._buffer) >= OUTPUT_FRAME_BYTES:
            frame_pcm = self._buffer[:OUTPUT_FRAME_BYTES]
            self._buffer = self._buffer[OUTPUT_FRAME_BYTES:]
            opus_data = self._encoder.encode(frame_pcm, OUTPUT_SAMPLES_PER_FRAME)
            frames.append(opus_data)
        return frames

    def flush(self) -> list[bytes]:
        """Flush remaining buffer (pad with silence if needed)."""
        frames = []
        if self._buffer:
            # Pad to a full frame with silence
            padded = self._buffer + b"\x00" * (OUTPUT_FRAME_BYTES - len(self._buffer))
            self._buffer = b""
            opus_data = self._encoder.encode(padded, OUTPUT_SAMPLES_PER_FRAME)
            frames.append(opus_data)
        return frames
