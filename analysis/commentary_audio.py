
"""Piper audio generation and caching for original AI commentary.

F03 converts F02 commentary scripts into standalone WAV assets.
It does not modify or combine rendered videos.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from multilingual import dub, voices


CACHE_SCHEMA_VERSION = 1
SYNTHESIS_VERSION = 1


class CommentaryAudioError(RuntimeError):
    """Required commentary speech could not be generated or validated."""


@dataclass(frozen=True)
class CommentaryAudio:
    path: Path
    duration_seconds: float
    voice_id: str
    sample_rate: int
    cached: bool


def _normalize_language(language: str) -> str:
    language = (
        str(language or "")
        .strip()
        .lower()
        .replace("_", "-")
        .split("-", 1)[0]
    )
    if not language:
        raise CommentaryAudioError("The commentary language is missing.")
    return language


def _resolve_voice(
    language: str,
    voice_id: str | None,
) -> tuple[str, int | None, str]:
    """Resolve and validate the selected Piper voice."""
    if not dub.supported(language):
        raise CommentaryAudioError(
            f"Piper does not support commentary language '{language}'."
        )

    if voice_id is not None:
        if not isinstance(voice_id, str) or not voice_id.strip():
            raise CommentaryAudioError("The selected Piper voice ID is invalid.")
        voice_id = voice_id.strip()

    name, speaker = voices.resolve(voice_id, language)

    if not name or not name.startswith(f"{language}_"):
        raise CommentaryAudioError(
            f"The selected Piper voice does not match language '{language}'."
        )

    if voice_id:
        requested_name, separator, requested_speaker = voice_id.partition("#")

        if requested_name != name:
            raise CommentaryAudioError("The selected Piper voice ID is invalid.")

        if separator:
            if not requested_speaker.isdecimal():
                raise CommentaryAudioError("The Piper speaker ID is invalid.")
            if speaker != int(requested_speaker):
                raise CommentaryAudioError("The Piper speaker ID could not be resolved.")

    resolved_id = name if speaker is None else f"{name}#{speaker}"
    return name, speaker, resolved_id


def _fingerprint(
    narration: str,
    language: str,
    resolved_voice_id: str,
) -> str:
    """Identify the exact inputs and synthesis implementation."""
    data = {
        "cache_schema": CACHE_SCHEMA_VERSION,
        "synthesis_version": SYNTHESIS_VERSION,
        "engine": "piper",
        "narration": narration,
        "language": language,
        "voice_id": resolved_voice_id,
        "length_scale": 1.0,
    }
    encoded = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _inspect_wav(path: Path) -> dict[str, Any]:
    """Validate a PCM WAV and return its measurable properties."""
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()

            if (
                wav.getcomptype() != "NONE"
                or frames <= 0
                or sample_rate <= 0
                or channels <= 0
                or sample_width <= 0
            ):
                raise CommentaryAudioError(
                    f"Invalid or empty commentary WAV: {path.name}"
                )

            audio_data = wav.readframes(frames)
            expected_bytes = frames * channels * sample_width

            if len(audio_data) != expected_bytes:
                raise CommentaryAudioError(
                    f"Incomplete commentary WAV: {path.name}"
                )

            duration = frames / sample_rate

        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)

        return {
            "duration_seconds": duration,
            "sample_rate": sample_rate,
            "channels": channels,
            "sample_width": sample_width,
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }

    except CommentaryAudioError:
        raise
    except (OSError, EOFError, wave.Error) as exc:
        raise CommentaryAudioError(
            f"Could not validate commentary WAV '{path.name}': {exc}"
        ) from exc


def _load_cached_audio(
    audio_path: Path,
    metadata_path: Path,
    expected_fingerprint: str,
) -> CommentaryAudio | None:
    """Reuse audio only when its inputs and file integrity still match."""
    if not audio_path.is_file() or not metadata_path.is_file():
        return None

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        if metadata.get("cache_schema") != CACHE_SCHEMA_VERSION:
            return None

        if metadata.get("fingerprint") != expected_fingerprint:
            return None

        info = _inspect_wav(audio_path)

        if info["sha256"] != metadata.get("sha256"):
            return None

        if info["size_bytes"] != metadata.get("size_bytes"):
            return None

        recorded_duration = float(metadata["duration_seconds"])
        if abs(info["duration_seconds"] - recorded_duration) > 0.01:
            return None

        return CommentaryAudio(
            path=audio_path,
            duration_seconds=info["duration_seconds"],
            voice_id=str(metadata["voice_id"]),
            sample_rate=info["sample_rate"],
            cached=True,
        )

    except (OSError, ValueError, TypeError, KeyError, CommentaryAudioError):
        return None


def _save_metadata(
    metadata_path: Path,
    data: dict[str, Any],
) -> None:
    """Write cache metadata atomically."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{metadata_path.stem}.",
        suffix=".tmp",
        dir=metadata_path.parent,
    )
    os.close(fd)
    temporary_path = Path(temporary_name)

    try:
        temporary_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_path, metadata_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def generate_commentary_audio(
    narration: str,
    language: str,
    audio_path: Path,
    voices_dir: Path,
    voice_id: str | None = None,
) -> CommentaryAudio:
    """Generate or reuse one validated commentary WAV.

    The voice model is resolved before checking the cache, so a change to
    the default Piper voice also invalidates old audio.

    A failed synthesis raises CommentaryAudioError. It never returns an
    ordinary clip as a successful substitute.
    """
    narration = str(narration or "").strip()
    if not narration:
        raise CommentaryAudioError("The commentary narration is empty.")

    language = _normalize_language(language)
    voice_name, speaker, resolved_voice_id = _resolve_voice(
        language,
        voice_id,
    )

    audio_path = Path(audio_path)
    if audio_path.suffix.lower() != ".wav":
        raise CommentaryAudioError(
            "Commentary audio output must use a .wav filename."
        )

    metadata_path = audio_path.with_suffix(".tts.json")
    audio_path.parent.mkdir(parents=True, exist_ok=True)

    fingerprint = _fingerprint(
        narration,
        language,
        resolved_voice_id,
    )

    cached = _load_cached_audio(
        audio_path,
        metadata_path,
        fingerprint,
    )
    if cached is not None:
        print(f"      Reusing commentary audio: {audio_path.name}")
        return cached

    try:
        generated_path, duration, installed_voice, installed_speaker = (
            dub.synthesize_wav(
                text=narration,
                language=language,
                out_path=audio_path,
                voices_dir=Path(voices_dir),
                voice_id=voice_id,
            )
        )

        if installed_voice != voice_name or installed_speaker != speaker:
            raise CommentaryAudioError(
                "Piper generated audio using a different voice than requested."
            )

        info = _inspect_wav(generated_path)

        if abs(info["duration_seconds"] - duration) > 0.01:
            raise CommentaryAudioError(
                "Piper returned an inconsistent audio duration."
            )

        metadata = {
            "cache_schema": CACHE_SCHEMA_VERSION,
            "synthesis_version": SYNTHESIS_VERSION,
            "fingerprint": fingerprint,
            "voice_id": resolved_voice_id,
            "language": language,
            "duration_seconds": info["duration_seconds"],
            "sample_rate": info["sample_rate"],
            "channels": info["channels"],
            "sample_width": info["sample_width"],
            "size_bytes": info["size_bytes"],
            "sha256": info["sha256"],
        }

        _save_metadata(metadata_path, metadata)

        return CommentaryAudio(
            path=generated_path,
            duration_seconds=info["duration_seconds"],
            voice_id=resolved_voice_id,
            sample_rate=info["sample_rate"],
            cached=False,
        )

    except CommentaryAudioError:
        raise
    except Exception as exc:
        raise CommentaryAudioError(
            f"Commentary TTS failed for clip audio '{audio_path.name}': {exc}"
        ) from exc
