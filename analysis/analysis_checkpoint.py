"""Safe, reusable checkpoints for standard clip-analysis results.

Checkpoints are intended to avoid repeating expensive analysis after a
required commentary/TTS preflight fails. Specialized pipelines do not use
this module.

Only JSON-safe candidate and rejection data is persisted. Runtime objects,
LLM instances, credentials, and video contents are never stored.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from core.models import ClipCandidate, Rejection


CHECKPOINT_SCHEMA_VERSION = 1
ANALYSIS_ALGORITHM_VERSION = 1


@dataclass(frozen=True)
class AnalysisCheckpoint:
    candidates: list[ClipCandidate]
    rejections: list[Rejection]
    intent_report: dict[str, Any] | None


def _is_secret_key(key: str) -> bool:
    normalized = key.lower().replace("-", "").replace("_", "")

    secret_fragments = (
        "apikey",
        "accesstoken",
        "refreshtoken",
        "clientsecret",
        "password",
        "authorization",
        "cookie",
        "credential",
    )

    return (
        normalized in {"token", "secret"}
        or any(fragment in normalized for fragment in secret_fragments)
    )


def _json_safe(value: Any, *, redact_secrets: bool = False) -> Any:
    """Convert supported values to deterministic JSON-compatible values."""
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value), redact_secrets=redact_secrets)

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, Mapping):
        result = {}

        for key, item in value.items():
            string_key = str(key)

            if redact_secrets and _is_secret_key(string_key):
                continue

            result[string_key] = _json_safe(
                item,
                redact_secrets=redact_secrets,
            )

        return result

    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item, redact_secrets=redact_secrets)
            for item in value
        ]

    if isinstance(value, set):
        converted = [
            _json_safe(item, redact_secrets=redact_secrets)
            for item in value
        ]
        return sorted(
            converted,
            key=lambda item: json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
            ),
        )

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite numbers cannot be checkpointed.")
        return value

    # Support common NumPy scalar/array values without importing NumPy.
    if hasattr(value, "tolist"):
        return _json_safe(
            value.tolist(),
            redact_secrets=redact_secrets,
        )

    if hasattr(value, "item"):
        return _json_safe(
            value.item(),
            redact_secrets=redact_secrets,
        )

    raise TypeError(
        f"Unsupported checkpoint value: {type(value).__name__}"
    )


def build_analysis_fingerprint(
    *,
    video_id: str,
    range_key: str | None,
    source_path: Path,
    source_offset: float,
    duration: float,
    segments: list,
    content_language: str,
    config: Mapping[str, Any],
    llm: Any,
    video_title: str = "",
    creator_context: Any = None,
    creator_preferences: Any = None,
) -> str:
    """Build a fingerprint from all standard-analysis inputs.

    The source is identified by video/range identity and file stat data.
    Transcript content and analysis configuration are included directly.
    Secrets are excluded before hashing.
    """
    source_path = Path(source_path)
    source_stat = source_path.stat()

    transcript_data = []

    for segment in segments:
        transcript_data.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": str(segment.text),
                "words": _json_safe(getattr(segment, "words", None)),
            }
        )

    llm_type = type(llm)

    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "analysis_algorithm_version": ANALYSIS_ALGORITHM_VERSION,
        "video": {
            "title": str(video_title),
            "video_id": str(video_id),
            "range_key": range_key,
            "source_offset": float(source_offset),
            "duration": float(duration),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
        },
        "transcript": transcript_data,
        "content_language": str(content_language or ""),
        "config": _json_safe(config, redact_secrets=True),
        "llm": {
            "type": f"{llm_type.__module__}.{llm_type.__qualname__}",
            "name": str(getattr(llm, "name", "unknown")),
        },
        "creator_context": _json_safe(creator_context),
        "creator_preferences": _json_safe(creator_preferences),
    }

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def _candidate_to_dict(candidate: ClipCandidate) -> dict[str, Any]:
    return {
        "start": candidate.start,
        "end": candidate.end,
        "score": candidate.score,
        "hook": candidate.hook,
        "reason": candidate.reason,
        "source": candidate.source,
        "engagement": candidate.engagement,
        "trending": candidate.trending,
        "subscores": _json_safe(candidate.subscores),
    }


def _candidate_from_dict(data: Any) -> ClipCandidate:
    if not isinstance(data, Mapping):
        raise ValueError("Invalid checkpoint candidate.")

    start = data.get("start")
    end = data.get("end")
    score = data.get("score")
    engagement = data.get("engagement")
    hook = data.get("hook", "")
    reason = data.get("reason", "")
    source = data.get("source", "transcript")
    trending = data.get("trending", False)
    subscores = data.get("subscores")

    if (
        isinstance(start, bool)
        or not isinstance(start, (int, float))
        or not math.isfinite(start)
        or isinstance(end, bool)
        or not isinstance(end, (int, float))
        or not math.isfinite(end)
        or start < 0
        or end <= start
    ):
        raise ValueError("Invalid checkpoint candidate timestamps.")

    if isinstance(score, bool) or not isinstance(score, int):
        raise ValueError("Invalid checkpoint candidate score.")

    if engagement is not None and (
        isinstance(engagement, bool) or not isinstance(engagement, int)
    ):
        raise ValueError("Invalid checkpoint candidate engagement.")

    if not all(isinstance(value, str) for value in (hook, reason, source)):
        raise ValueError("Invalid checkpoint candidate text fields.")

    if not isinstance(trending, bool):
        raise ValueError("Invalid checkpoint candidate trending flag.")

    if subscores is not None and not isinstance(subscores, Mapping):
        raise ValueError("Invalid checkpoint candidate subscores.")

    return ClipCandidate(
        start=float(start),
        end=float(end),
        score=score,
        hook=hook,
        reason=reason,
        source=source,
        engagement=engagement,
        trending=trending,
        subscores=dict(subscores) if subscores is not None else None,
    )


def _rejection_to_dict(rejection: Rejection) -> dict[str, Any]:
    return {
        "candidate": _candidate_to_dict(rejection.candidate),
        "reason": rejection.reason,
        "kept": (
            _candidate_to_dict(rejection.kept)
            if rejection.kept is not None
            else None
        ),
    }


def _rejection_from_dict(data: Any) -> Rejection:
    if not isinstance(data, Mapping):
        raise ValueError("Invalid checkpoint rejection.")

    reason = data.get("reason")
    if not isinstance(reason, str):
        raise ValueError("Invalid checkpoint rejection reason.")

    candidate = _candidate_from_dict(data.get("candidate"))

    kept_data = data.get("kept")
    kept = (
        _candidate_from_dict(kept_data)
        if kept_data is not None
        else None
    )

    return Rejection(
        candidate=candidate,
        reason=reason,
        kept=kept,
    )


def save_analysis_checkpoint(
    path: Path,
    *,
    fingerprint: str,
    candidates: list[ClipCandidate],
    rejections: list[Rejection],
    intent_report: dict[str, Any] | None,
) -> bool:
    """Atomically save a checkpoint.

    Returns False rather than failing the video job if checkpoint storage
    is unavailable or any result cannot be safely serialized.
    """
    path = Path(path)
    temporary_path = None

    try:
        if not isinstance(fingerprint, str) or not fingerprint:
            return False

        if intent_report is not None and not isinstance(intent_report, Mapping):
            return False

        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "candidates": [
                _candidate_to_dict(candidate)
                for candidate in candidates
            ],
            "rejections": [
                _rejection_to_dict(rejection)
                for rejection in rejections
            ],
            "intent_report": (
                _json_safe(intent_report)
                if intent_report is not None
                else None
            ),
        }

        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        path.parent.mkdir(parents=True, exist_ok=True)

        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{path.stem}.",
            suffix=".tmp",
            dir=path.parent,
        )
        os.close(fd)
        temporary_path = Path(temporary_name)

        temporary_path.write_text(encoded, encoding="utf-8")
        os.replace(temporary_path, path)

        return True

    except (OSError, TypeError, ValueError, OverflowError):
        return False

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_analysis_checkpoint(
    path: Path,
    *,
    expected_fingerprint: str,
) -> AnalysisCheckpoint | None:
    """Load a matching, structurally valid checkpoint.

    Missing, stale, malformed, or incompatible checkpoints are cache
    misses. They never prevent a normal analysis run.
    """
    path = Path(path)

    if not path.is_file():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(payload, Mapping):
            return None

        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            return None

        if payload.get("fingerprint") != expected_fingerprint:
            return None

        candidate_data = payload.get("candidates")
        rejection_data = payload.get("rejections")
        intent_report = payload.get("intent_report")

        if not isinstance(candidate_data, list):
            return None

        if not isinstance(rejection_data, list):
            return None

        if intent_report is not None and not isinstance(intent_report, Mapping):
            return None

        candidates = [
            _candidate_from_dict(item)
            for item in candidate_data
        ]

        rejections = [
            _rejection_from_dict(item)
            for item in rejection_data
        ]

        safe_intent = (
            _json_safe(intent_report)
            if intent_report is not None
            else None
        )

        return AnalysisCheckpoint(
            candidates=candidates,
            rejections=rejections,
            intent_report=safe_intent,
        )

    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        return None