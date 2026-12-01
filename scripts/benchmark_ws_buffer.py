"""Measure one full WebSocket audio window using 50 ms PCM blocks.

Run from the repository root in an environment with the server dependencies:
    python -m scripts.benchmark_ws_buffer
"""

from statistics import median
from timeit import repeat

from core.constants import AudioFormat
from core.server.connection.ws_recv import AudioCache


def main() -> None:
    stride = AudioFormat.seconds_to_bytes(60)
    segment_size = AudioFormat.seconds_to_bytes(64)
    block_size = AudioFormat.seconds_to_bytes(0.05)
    block_count = segment_size // block_size
    blocks = [bytes([index % 256]) * block_size for index in range(block_count)]

    def immutable_buffer():
        chunks = b""
        for block in blocks:
            chunks += block
        return chunks[:segment_size], chunks[stride:]

    def audio_cache():
        cache = AudioCache()
        for block in blocks:
            cache.append(block)
        segment = cache.take_segment(segment_size, stride)
        return segment, bytes(cache.chunks)

    if immutable_buffer() != audio_cache():
        raise RuntimeError("Audio windows differ")

    before = median(repeat(immutable_buffer, number=1, repeat=7))
    after = median(repeat(audio_cache, number=1, repeat=7))
    print(f"{block_count} blocks, {segment_size:,} bytes, median of 7 runs")
    print(f"Immutable bytes: {before * 1000:.2f} ms")
    print(f"AudioCache:      {after * 1000:.2f} ms")


if __name__ == "__main__":
    main()
