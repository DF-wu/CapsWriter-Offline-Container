"""Audio segment limits shared by the desktop profile and WebSocket server."""

MIN_SEGMENT_DURATION_SECONDS = 1.0
MAX_SEGMENT_OVERLAP_SECONDS = 8.0
MAX_TASK_AUDIO_SECONDS = 64.0
MAX_LANGUAGE_CHARS = 32
PCM_BYTES_PER_SECOND = 64_000
PCM_BYTES_PER_SAMPLE = 4


def is_segment_sample_aligned(seconds: float) -> bool:
    return int(seconds * PCM_BYTES_PER_SECOND) % PCM_BYTES_PER_SAMPLE == 0
