
import hashlib
import wave
from pathlib import Path

import pytest

from analysis import commentary_audio as audio
from multilingual import dub
from multilingual import voices


def _write_wav(path: Path, text: str = "test", duration: float = 0.5) -> None:
    """Create a valid WAV whose contents depend on the supplied text."""
    sample_rate = 22050
    frames = int(sample_rate * duration)
    sample = hashlib.sha256(text.encode("utf-8")).digest()[:2]

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(sample * frames)


def _mock_piper(monkeypatch):
    """Replace Piper synthesis with deterministic local WAV generation."""
    calls = []

    monkeypatch.setattr(
        dub,
        "synthesize_wav",
        lambda **kwargs: _fake_synthesis(kwargs, calls),
    )

    return calls


def _fake_synthesis(kwargs, calls):
    text = kwargs["text"]
    language = kwargs["language"]
    voice_id = kwargs["voice_id"]
    output = Path(kwargs["out_path"])

    voice_name, speaker = voices.resolve(voice_id, language)

    calls.append({
        "text": text,
        "language": language,
        "voice_id": voice_id,
        "voice_name": voice_name,
    })

    _write_wav(output, f"{text}|{voice_id}")
    return output, 0.5, voice_name, speaker


def _generate(tmp_path, narration="A test narration.", voice_id=None):
    return audio.generate_commentary_audio(
        narration=narration,
        language="en-US",
        audio_path=tmp_path / "10000_35000.wav",
        voices_dir=tmp_path / "voices",
        voice_id=voice_id,
    )


def test_commentary_audio_is_generated_and_validated(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)

    result = _generate(tmp_path)

    assert result.path.is_file()
    assert result.duration_seconds == pytest.approx(0.5)
    assert result.sample_rate == 22050
    assert result.cached is False
    assert result.voice_id == "en_US-lessac-medium"
    assert len(calls) == 1

    with wave.open(str(result.path), "rb") as wav:
        assert wav.getnframes() > 0
        assert wav.getframerate() == 22050

    assert result.path.with_suffix(".tts.json").is_file()


def test_identical_narration_and_voice_reuse_cached_audio(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)

    first = _generate(tmp_path)
    second = _generate(tmp_path)

    assert first.cached is False
    assert second.cached is True
    assert second.path == first.path
    assert second.duration_seconds == first.duration_seconds
    assert len(calls) == 1


def test_changed_narration_invalidates_audio_cache(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)

    first = _generate(tmp_path, "First narration.")
    second = _generate(tmp_path, "A completely different narration.")

    assert first.cached is False
    assert second.cached is False
    assert len(calls) == 2
    assert first.path == second.path
    assert calls[0]["text"] != calls[1]["text"]


def test_changed_voice_invalidates_audio_cache(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)

    first = _generate(tmp_path, voice_id=None)
    second = _generate(
        tmp_path,
        voice_id="en_US-amy-medium",
    )

    assert first.cached is False
    assert second.cached is False
    assert len(calls) == 2
    assert first.voice_id == "en_US-lessac-medium"
    assert second.voice_id == "en_US-amy-medium"


def test_corrupted_wav_is_regenerated(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)

    first = _generate(tmp_path)
    first.path.write_bytes(b"corrupted audio")

    second = _generate(tmp_path)

    assert second.cached is False
    assert len(calls) == 2

    with wave.open(str(second.path), "rb") as wav:
        assert wav.getnframes() > 0


def test_missing_wav_invalidates_cache(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)

    first = _generate(tmp_path)
    first.path.unlink()

    second = _generate(tmp_path)

    assert second.cached is False
    assert second.path.is_file()
    assert len(calls) == 2


def test_unsupported_language_fails_without_synthesis(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)
    monkeypatch.setattr(dub, "supported", lambda language: False)

    with pytest.raises(audio.CommentaryAudioError, match="does not support"):
        audio.generate_commentary_audio(
            narration="A test narration.",
            language="xx",
            audio_path=tmp_path / "speech.wav",
            voices_dir=tmp_path / "voices",
        )

    assert calls == []


def test_synthesis_failure_is_reported_and_not_cached(monkeypatch, tmp_path):
    def fail_synthesis(**kwargs):
        raise RuntimeError("simulated Piper failure")

    monkeypatch.setattr(dub, "synthesize_wav", fail_synthesis)

    output = tmp_path / "speech.wav"

    with pytest.raises(audio.CommentaryAudioError, match="simulated Piper failure"):
        audio.generate_commentary_audio(
            narration="A test narration.",
            language="en",
            audio_path=output,
            voices_dir=tmp_path / "voices",
        )

    assert not output.exists()
    assert not output.with_suffix(".tts.json").exists()


def test_corrupt_wav_with_old_metadata_is_not_reused(monkeypatch, tmp_path):
    calls = _mock_piper(monkeypatch)

    first = _generate(tmp_path)
    metadata_path = first.path.with_suffix(".tts.json")

    metadata_path.write_text(
        '{"cache_schema": 1, "fingerprint": "incorrect"}',
        encoding="utf-8",
    )

    second = _generate(tmp_path)

    assert second.cached is False
    assert len(calls) == 2
