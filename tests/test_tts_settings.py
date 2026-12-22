import pytest

from core.enhancements import (
    EnhancementSettingsError,
    normalize_enhancement_settings,
)


def _normalize(commentary_enabled=False, tts_enabled=False, voice_id=None):
    return normalize_enhancement_settings(
        {
            "clips": {
                "enhancements": {
                    "commentary": {
                        "enabled": commentary_enabled,
                        "tts": {
                            "enabled": tts_enabled,
                            "voice_id": voice_id,
                        },
                    }
                }
            }
        }
    )


def test_tts_defaults_are_disabled():
    settings = normalize_enhancement_settings({})

    assert settings["commentary"]["tts"] == {
        "enabled": False,
        "voice_id": None,
    }


def test_tts_enabled_with_commentary_enabled():
    settings = _normalize(
        commentary_enabled=True,
        tts_enabled=True,
        voice_id="en_US-lessac-medium",
    )

    assert settings["commentary"]["tts"]["enabled"] is True
    assert settings["commentary"]["tts"]["voice_id"] == "en_US-lessac-medium"


def test_tts_accepts_optional_speaker_id():
    settings = _normalize(
        commentary_enabled=True,
        tts_enabled=True,
        voice_id="en_US-lessac-medium#0",
    )

    assert settings["commentary"]["tts"]["voice_id"] == "en_US-lessac-medium#0"


def test_tts_accepts_null_voice_id():
    settings = _normalize(
        commentary_enabled=True,
        tts_enabled=True,
        voice_id=None,
    )

    assert settings["commentary"]["tts"]["voice_id"] is None


def test_tts_must_be_boolean():
    with pytest.raises(EnhancementSettingsError):
        normalize_enhancement_settings(
            {
                "clips": {
                    "enhancements": {
                        "commentary": {
                            "tts": {
                                "enabled": "true",
                            }
                        }
                    }
                }
            }
        )


def test_tts_requires_commentary_enabled():
    with pytest.raises(
        EnhancementSettingsError,
        match="requires commentary.enabled",
    ):
        _normalize(
            commentary_enabled=False,
            tts_enabled=True,
        )


@pytest.mark.parametrize(
    "voice_id",
    [
        "",
        "   ",
        "../voice",
        "en_US-lessac-medium#abc",
        "en_US-lessac-medium#-1",
        "x" * 129,
    ],
)
def test_invalid_voice_ids_are_rejected(voice_id):
    with pytest.raises(EnhancementSettingsError):
        _normalize(
            commentary_enabled=True,
            tts_enabled=True,
            voice_id=voice_id,
        )