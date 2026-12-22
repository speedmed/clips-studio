
"""Configuration and validation for optional clip enhancements.

F01 establishes the backend configuration contract.
It does not generate commentary, audio, or visual effects.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from copy import deepcopy
from typing import Any


DEFAULT_ENHANCEMENT_SETTINGS: dict[str, Any] = {
    "commentary": {
        "enabled": False,
        "presentation": "hook_then_replay",
        "style": "explainer",
        "min_clip_duration_seconds": 12,
        "min_hook_seconds": 3,
        "max_hook_seconds": 7,
        "captions": {
            "enabled": True,
            "color": "#FFB86B",
            "font_size": 72,
            "position": "top",
        },
        "audio": {
            "original_during_hook": "duck",
            "duck_db": -14,
        },
        "tts": {
            "enabled": False,
            "voice_id": None,
        },
        "transition": {
            "enabled": True,
            "type": "fade_through_black",
            "duration_ms": 350,
        },
    },
    "visual_analysis": {
        "enabled": False,
        "max_frames": 12,
    },
    "annotations": {
        "enabled": False,
    },
}


class EnhancementSettingsError(ValueError):
    """Raised when enhancement settings are invalid."""


def default_enhancement_settings() -> dict[str, Any]:
    """Return a fresh copy of the default enhancement settings."""
    return deepcopy(DEFAULT_ENHANCEMENT_SETTINGS)


def _merge_settings(
    defaults: dict[str, Any],
    supplied: Mapping[str, Any],
    path: str = "clips.enhancements",
) -> dict[str, Any]:
    """Merge supplied values into defaults and reject unknown settings."""
    unknown = set(supplied) - set(defaults)

    if unknown:
        names = ", ".join(sorted(str(key) for key in unknown))
        raise EnhancementSettingsError(
            f"Unknown setting(s) in {path}: {names}"
        )

    merged = deepcopy(defaults)

    for key, value in supplied.items():
        current_path = f"{path}.{key}"
        default_value = defaults[key]

        if isinstance(default_value, dict):
            if not isinstance(value, Mapping):
                raise EnhancementSettingsError(
                    f"{current_path} must be an object."
                )

            merged[key] = _merge_settings(
                default_value,
                value,
                current_path,
            )
        else:
            merged[key] = value

    return merged


def _boolean(value: Any, path: str) -> None:
    if not isinstance(value, bool):
        raise EnhancementSettingsError(
            f"{path} must be true or false."
        )


def _number(
    value: Any,
    path: str,
    minimum: float,
    maximum: float,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise EnhancementSettingsError(
            f"{path} must be a number between {minimum} and {maximum}."
        )


def _integer(
    value: Any,
    path: str,
    minimum: int,
    maximum: int,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise EnhancementSettingsError(
            f"{path} must be an integer between {minimum} and {maximum}."
        )


def _choice(value: Any, path: str, choices: set[str]) -> None:
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(sorted(choices))
        raise EnhancementSettingsError(
            f"{path} must be one of: {allowed}."
        )


def _voice_id(value: Any, path: str) -> None:
    """Validate an optional Piper voice ID without checking installation."""
    if value is None:
        return

    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > 128
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:#[0-9]+)?", value) is None
    ):
        raise EnhancementSettingsError(
            f"{path} must be null or a valid Piper voice ID, optionally followed by #speaker_id."
        )


def _validate(settings: dict[str, Any]) -> None:
    commentary = settings["commentary"]

    _boolean(
        commentary["enabled"],
        "clips.enhancements.commentary.enabled",
    )

    _choice(
        commentary["presentation"],
        "clips.enhancements.commentary.presentation",
        {
            "hook_then_replay",
            "continuous",
            "intro_then_clip",
            "clip_then_outro",
        },
    )

    _choice(
        commentary["style"],
        "clips.enhancements.commentary.style",
        {
            "reaction",
            "explainer",
            "storyteller",
            "critical_analysis",
        },
    )

    _number(
        commentary["min_clip_duration_seconds"],
        "clips.enhancements.commentary.min_clip_duration_seconds",
        0,
        600,
    )

    _number(
        commentary["min_hook_seconds"],
        "clips.enhancements.commentary.min_hook_seconds",
        0.5,
        30,
    )

    _number(
        commentary["max_hook_seconds"],
        "clips.enhancements.commentary.max_hook_seconds",
        0.5,
        30,
    )

    if commentary["min_hook_seconds"] > commentary["max_hook_seconds"]:
        raise EnhancementSettingsError(
            "Commentary minimum hook duration cannot exceed maximum hook duration."
        )

    captions = commentary["captions"]

    _boolean(
        captions["enabled"],
        "clips.enhancements.commentary.captions.enabled",
    )

    color = captions["color"]

    if not isinstance(color, str) or not re.fullmatch(
        r"#[0-9A-Fa-f]{6}", color
    ):
        raise EnhancementSettingsError(
            "Commentary caption color must be a hexadecimal #RRGGBB color."
        )

    _integer(
        captions["font_size"],
        "clips.enhancements.commentary.captions.font_size",
        12,
        200,
    )

    _choice(
        captions["position"],
        "clips.enhancements.commentary.captions.position",
        {"top", "center", "bottom"},
    )

    audio = commentary["audio"]

    _choice(
        audio["original_during_hook"],
        "clips.enhancements.commentary.audio.original_during_hook",
        {"duck", "mute", "keep"},
    )

    _number(
        audio["duck_db"],
        "clips.enhancements.commentary.audio.duck_db",
        -60,
        0,
    )

    tts = commentary["tts"]

    _boolean(
        tts["enabled"],
        "clips.enhancements.commentary.tts.enabled",
    )

    _voice_id(
        tts["voice_id"],
        "clips.enhancements.commentary.tts.voice_id",
    )

    if tts["enabled"] and not commentary["enabled"]:
        raise EnhancementSettingsError(
            "Commentary TTS requires commentary.enabled to be true."
        )

    transition = commentary["transition"]

    _boolean(
        transition["enabled"],
        "clips.enhancements.commentary.transition.enabled",
    )

    _choice(
        transition["type"],
        "clips.enhancements.commentary.transition.type",
        {"cut", "fade_through_black"},
    )

    _integer(
        transition["duration_ms"],
        "clips.enhancements.commentary.transition.duration_ms",
        0,
        3000,
    )

    visual = settings["visual_analysis"]

    _boolean(
        visual["enabled"],
        "clips.enhancements.visual_analysis.enabled",
    )

    _integer(
        visual["max_frames"],
        "clips.enhancements.visual_analysis.max_frames",
        1,
        120,
    )

    annotations_enabled = settings["annotations"]["enabled"]

    _boolean(
        annotations_enabled,
        "clips.enhancements.annotations.enabled",
    )

    if annotations_enabled and not visual["enabled"]:
        raise EnhancementSettingsError(
            "Visual annotations require visual_analysis.enabled to be true."
        )


def normalize_enhancement_settings(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Return validated, complete enhancement settings for one processing job.

    Missing settings receive defaults. The supplied configuration is never
    mutated. Unknown settings and invalid values fail before video processing.
    """
    if not isinstance(config, Mapping):
        raise EnhancementSettingsError(
            "The application configuration must be an object."
        )

    clips = config.get("clips", {})

    if not isinstance(clips, Mapping):
        raise EnhancementSettingsError(
            "The clips configuration must be an object."
        )

    supplied = clips.get("enhancements", {})

    if not isinstance(supplied, Mapping):
        raise EnhancementSettingsError(
            "clips.enhancements must be an object."
        )

    settings = _merge_settings(
        DEFAULT_ENHANCEMENT_SETTINGS,
        supplied,
    )

    _validate(settings)

    return settings


def commentary_is_eligible(
    settings: Mapping[str, Any],
    clip_duration_seconds: float,
) -> bool:
    """Determine whether commentary is enabled and the clip is long enough."""
    if not isinstance(settings, Mapping):
        raise EnhancementSettingsError(
            "Normalized enhancement settings are required."
        )

    commentary = settings.get("commentary")

    if not isinstance(commentary, Mapping):
        raise EnhancementSettingsError(
            "Commentary settings are missing."
        )

    if commentary.get("enabled") is not True:
        return False

    _number(
        clip_duration_seconds,
        "clip_duration_seconds",
        0,
        float("inf"),
    )

    return (
        clip_duration_seconds
        >= commentary["min_clip_duration_seconds"]
    )
