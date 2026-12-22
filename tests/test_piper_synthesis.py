
import wave
from pathlib import Path

import pytest

from multilingual import dub
from multilingual import voices


def _write_test_wav(path: Path, duration: float = 0.5) -> None:
    """Create a small valid PCM WAV for tests."""
    sample_rate = 22050
    frames = int(sample_rate * duration)

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frames)


def _patch_default_voice(monkeypatch):
    monkeypatch.setattr(dub, "available", lambda: True)
    monkeypatch.setattr(dub, "supported", lambda language: True)

    monkeypatch.setattr(
        voices,
        "resolve",
        lambda voice_id, language: ("en_US-lessac-medium", None),
    )

    monkeypatch.setattr(
        dub,
        "ensure_voice",
        lambda language, voices_dir, voice_id=None: "en_US-lessac-medium",
    )


def test_synthesize_wav_creates_valid_audio_and_returns_duration(
    monkeypatch, tmp_path
):
    _patch_default_voice(monkeypatch)

    calls = []

    def fake_speak(text, voice, voices_dir, out, rate=1.0, speaker=None):
        calls.append((text, voice, rate, speaker))
        _write_test_wav(out, 0.75)
        return True

    monkeypatch.setattr(dub, "_speak", fake_speak)

    output = tmp_path / "speech.wav"

    path, duration, voice, speaker = dub.synthesize_wav(
        text="Hello from Clips Studio.",
        language="en-US",
        out_path=output,
        voices_dir=tmp_path / "voices",
    )

    assert path == output
    assert output.is_file()
    assert duration == pytest.approx(0.75, abs=0.001)
    assert voice == "en_US-lessac-medium"
    assert speaker is None
    assert calls == [
        ("Hello from Clips Studio.", "en_US-lessac-medium", 1.0, None)
    ]

    with wave.open(str(output), "rb") as wav:
        assert wav.getnframes() > 0
        assert wav.getframerate() == 22050


def test_synthesize_wav_uses_custom_voice_and_speaker(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(dub, "available", lambda: True)
    monkeypatch.setattr(dub, "supported", lambda language: True)

    monkeypatch.setattr(
        voices,
        "resolve",
        lambda voice_id, language: ("fr_FR-upmc-medium", 1),
    )

    ensure_calls = []

    def fake_ensure(language, voices_dir, voice_id=None):
        ensure_calls.append((language, voice_id))
        return "fr_FR-upmc-medium"

    monkeypatch.setattr(dub, "ensure_voice", fake_ensure)

    spoken = []

    def fake_speak(text, voice, voices_dir, out, rate=1.0, speaker=None):
        spoken.append((text, voice, speaker))
        _write_test_wav(out, 0.5)
        return True

    monkeypatch.setattr(dub, "_speak", fake_speak)

    output = tmp_path / "french.wav"

    path, duration, voice, speaker = dub.synthesize_wav(
        text="Bonjour.",
        language="fr-FR",
        out_path=output,
        voices_dir=tmp_path / "voices",
        voice_id="fr_FR-upmc-medium#1",
    )

    assert path == output
    assert duration == pytest.approx(0.5, abs=0.001)
    assert voice == "fr_FR-upmc-medium"
    assert speaker == 1
    assert ensure_calls == [("fr", "fr_FR-upmc-medium#1")]
    assert spoken == [("Bonjour.", "fr_FR-upmc-medium", 1)]


def test_synthesize_wav_uses_default_language_voice(
    monkeypatch, tmp_path
):
    _patch_default_voice(monkeypatch)

    calls = []

    def fake_resolve(voice_id, language):
        calls.append((voice_id, language))
        return "en_US-lessac-medium", None

    monkeypatch.setattr(voices, "resolve", fake_resolve)

    monkeypatch.setattr(
        dub,
        "_speak",
        lambda text, voice, voices_dir, out, **kwargs: (
            _write_test_wav(out, 0.5) or True
        ),
    )

    dub.synthesize_wav(
        text="Default voice test.",
        language="en",
        out_path=tmp_path / "default.wav",
        voices_dir=tmp_path / "voices",
    )

    assert calls == [(None, "en")]


def test_synthesize_wav_fails_when_piper_is_unavailable(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(dub, "available", lambda: False)

    with pytest.raises(RuntimeError, match="Piper TTS is unavailable"):
        dub.synthesize_wav(
            text="Hello.",
            language="en",
            out_path=tmp_path / "speech.wav",
            voices_dir=tmp_path / "voices",
        )


def test_synthesize_wav_rejects_unsupported_language(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(dub, "available", lambda: True)
    monkeypatch.setattr(dub, "supported", lambda language: False)

    with pytest.raises(RuntimeError, match="no configured voice"):
        dub.synthesize_wav(
            text="Hello.",
            language="xx",
            out_path=tmp_path / "speech.wav",
            voices_dir=tmp_path / "voices",
        )


def test_failed_synthesis_preserves_existing_output(
    monkeypatch, tmp_path
):
    _patch_default_voice(monkeypatch)

    output = tmp_path / "speech.wav"
    original = b"existing audio must remain untouched"
    output.write_bytes(original)

    monkeypatch.setattr(
        dub,
        "_speak",
        lambda *args, **kwargs: False,
    )

    with pytest.raises(RuntimeError, match="failed to synthesize"):
        dub.synthesize_wav(
            text="Hello.",
            language="en",
            out_path=output,
            voices_dir=tmp_path / "voices",
        )

    assert output.read_bytes() == original
    assert not list(tmp_path.glob(".speech.*.tmp.wav"))


def test_invalid_wav_is_rejected_and_not_installed(
    monkeypatch, tmp_path
):
    _patch_default_voice(monkeypatch)

    def fake_speak(text, voice, voices_dir, out, **kwargs):
        Path(out).write_bytes(b"not a valid WAV file")
        return True

    monkeypatch.setattr(dub, "_speak", fake_speak)

    output = tmp_path / "speech.wav"

    with pytest.raises((wave.Error, EOFError)):
        dub.synthesize_wav(
            text="Hello.",
            language="en",
            out_path=output,
            voices_dir=tmp_path / "voices",
        )

    assert not output.exists()
    assert not list(tmp_path.glob(".speech.*.tmp.wav"))
