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

# TTS output audio: 24kHz mono, 60ms frames (matches gateway)
OUTPUT_SAMPLE_RATE = 24000
OUTPUT_CHANNELS = 1
OUTPUT_FRAME_MS = 60
OUTPUT_SAMPLES_PER_FRAME = OUTPUT_SAMPLE_RATE * OUTPUT_FRAME_MS // 1000  # 1440
OUTPUT_FRAME_BYTES = OUTPUT_SAMPLES_PER_FRAME * 2  # 2880 bytes (16-bit PCM)


class OpusDecoder:
    """Decode incoming Opus frames from the client (16kHz mono)."""

    def __init__(self):
        self._decoder = opuslib.Decoder(INPUT_SAMPLE_RATE, INPUT_CHANNELS)

    def decode(self, opus_frame: bytes) -> bytes:
        """Decode a single Opus frame to raw PCM (16-bit LE, 16kHz mono)."""
        # Use max Opus frame duration (120ms) as buffer size to handle any frame length
        return self._decoder.decode(opus_frame, INPUT_SAMPLE_RATE * 120 // 1000)


class OpusEncoder:
    """Encode PCM from TTS (24kHz mono) into Opus frames for the client.

    ElevenLabs sends variable-size PCM chunks. This encoder buffers and
    produces fixed 60ms Opus frames (1440 samples = 2880 bytes at 24kHz).
    Matches the gateway's cheeko-tts.ts encoding parameters.
    """

    def __init__(self):
        self._encoder = opuslib.Encoder(
            OUTPUT_SAMPLE_RATE, OUTPUT_CHANNELS, opuslib.APPLICATION_VOIP
        )
        self._encoder.bitrate = 32000  # 32kbps, same as gateway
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

    def generate_silence(self, duration_ms: int) -> list[bytes]:
        """Generate Opus-encoded silence frames for the given duration."""
        total_samples = OUTPUT_SAMPLE_RATE * duration_ms // 1000
        silence_pcm = b"\x00" * (total_samples * 2)  # 16-bit silence
        frames = []
        offset = 0
        while offset + OUTPUT_FRAME_BYTES <= len(silence_pcm):
            chunk = silence_pcm[offset:offset + OUTPUT_FRAME_BYTES]
            opus_data = self._encoder.encode(chunk, OUTPUT_SAMPLES_PER_FRAME)
            frames.append(opus_data)
            offset += OUTPUT_FRAME_BYTES
        return frames
