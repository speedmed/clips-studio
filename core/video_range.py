
"""Canonical validation and identity for selected video ranges.

Range times are measured in seconds relative to the original VOD.
A missing start AND end means full-video processing.
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re


@dataclass(frozen=True)
class VideoRange:
    """A validated video interval, represented at millisecond precision."""

    start_ms: int
    end_ms: int

    @property
    def start_seconds(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_seconds(self) -> float:
        return self.end_ms / 1000.0

    @property
    def duration_seconds(self) -> float:
        return (self.end_ms - self.start_ms) / 1000.0


def _to_milliseconds(value: int | float | Decimal, label: str) -> int:
    """Convert seconds to milliseconds without relying on float rounding."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{label} must be a number of seconds")

    try:
        seconds = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{label} must be a valid number of seconds") from None

    if not seconds.is_finite():
        raise ValueError(f"{label} must be finite")

    if seconds < 0:
        raise ValueError(f"{label} cannot be negative")

    milliseconds = (seconds * 1000).quantize(
        Decimal("1"),
        rounding=ROUND_HALF_UP,
    )
    return int(milliseconds)


def normalize_video_range(
    start_seconds: int | float | Decimal | None,
    end_seconds: int | float | Decimal | None,
) -> VideoRange | None:
    """Validate and normalize a requested interval.

    Returns None when both values are absent (full-video processing).
    Raises ValueError for incomplete or invalid intervals.
    """
    if start_seconds is None and end_seconds is None:
        return None

    if start_seconds is None or end_seconds is None:
        raise ValueError(
            "Both start_seconds and end_seconds must be supplied together"
        )

    start_ms = _to_milliseconds(start_seconds, "start_seconds")
    end_ms = _to_milliseconds(end_seconds, "end_seconds")

    if end_ms <= start_ms:
        raise ValueError("end_seconds must be greater than start_seconds")

    return VideoRange(start_ms=start_ms, end_ms=end_ms)


def make_range_key(video_id: str, video_range: VideoRange | None) -> str | None:
    """Return a stable, filesystem-safe identity for a selected interval.

    A full-video job has no range key.
    """
    if video_range is None:
        return None

    if not isinstance(video_id, str):
        raise ValueError("video_id must be a string")

    video_id = video_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", video_id):
        raise ValueError("video_id contains invalid characters")

    return (
        f"{video_id}__"
        f"{video_range.start_ms}_"
        f"{video_range.end_ms}"
    )


def range_key_for(
    video_id: str,
    start_seconds: int | float | Decimal | None,
    end_seconds: int | float | Decimal | None,
) -> str | None:
    """Validate an interval and return its stable identity."""
    video_range = normalize_video_range(start_seconds, end_seconds)
    return make_range_key(video_id, video_range)
