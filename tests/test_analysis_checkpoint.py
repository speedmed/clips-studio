import json

import pytest

from analysis.analysis_checkpoint import (
    build_analysis_fingerprint,
    load_analysis_checkpoint,
    save_analysis_checkpoint,
)
from core.models import ClipCandidate, Rejection, Segment


class FakeLLM:
    name = "test-model"


def _source(tmp_path):
    path = tmp_path / "source.mp4"

    if not path.exists():
        path.write_bytes(b"source-video-content")

    return path


def _fingerprint(
    tmp_path,
    *,
    source_path=None,
    text="A test transcript.",
    threshold=50,
    api_key="test-secret-one",
    model_name="test-model",
    max_tokens=100,
):
    source_path = source_path or _source(tmp_path)

    segments = [
        Segment(
            start=1.0,
            end=4.0,
            text=text,
            words=[{"start": 1.0, "end": 1.5, "word": "test"}],
        )
    ]

    config = {
        "clips": {
            "threshold": threshold,
        },
        "llm": {
            "provider": "test",
            "model": model_name,
            "api_key": api_key,
            "max_tokens": max_tokens,
        },
    }

    llm = FakeLLM()
    llm.name = model_name

    return build_analysis_fingerprint(
        video_id="video-123",
        range_key=None,
        source_path=source_path,
        source_offset=0.0,
        duration=120.0,
        segments=segments,
        content_language="en",
        config=config,
        llm=llm,
        video_title="Test video",
        creator_context={"summary": "Gaming creator"},
        creator_preferences={"weight_bias": {"audio": 0.2}},
    )


def _candidate():
    return ClipCandidate(
        start=10.0,
        end=25.0,
        score=87,
        hook="An important moment",
        reason="Strong reaction",
        source="transcript",
        engagement=90,
        trending=False,
        subscores={
            "text": 85,
            "audio": 90,
        },
    )


def test_fingerprint_is_stable_for_identical_inputs(tmp_path):
    first = _fingerprint(tmp_path)
    second = _fingerprint(tmp_path)

    assert first == second


def test_fingerprint_changes_when_transcript_changes(tmp_path):
    first = _fingerprint(tmp_path, text="Original transcript.")
    second = _fingerprint(tmp_path, text="Changed transcript.")

    assert first != second


def test_fingerprint_changes_when_analysis_config_changes(tmp_path):
    first = _fingerprint(tmp_path, threshold=50)
    second = _fingerprint(tmp_path, threshold=60)

    assert first != second


def test_fingerprint_changes_when_source_changes(tmp_path):
    source = _source(tmp_path)
    first = _fingerprint(tmp_path, source_path=source)

    source.write_bytes(b"changed-source-video-content")
    second = _fingerprint(tmp_path, source_path=source)

    assert first != second


def test_fingerprint_changes_when_llm_model_changes(tmp_path):
    first = _fingerprint(tmp_path, model_name="model-a")
    second = _fingerprint(tmp_path, model_name="model-b")

    assert first != second


def test_fingerprint_does_not_depend_on_api_key_value(tmp_path):
    first = _fingerprint(tmp_path, api_key="secret-one")
    second = _fingerprint(tmp_path, api_key="secret-two")

    assert first == second


def test_checkpoint_round_trip(tmp_path):
    path = tmp_path / "checkpoint.json"
    fingerprint = "fingerprint-123"

    candidate = _candidate()
    kept = ClipCandidate(
        start=30.0,
        end=45.0,
        score=92,
        hook="Winning moment",
    )

    rejection = Rejection(
        candidate=candidate,
        reason="timestamp_overlap",
        kept=kept,
    )

    saved = save_analysis_checkpoint(
        path,
        fingerprint=fingerprint,
        candidates=[kept],
        rejections=[rejection],
        intent_report={"requested_topic": "gameplay"},
    )

    assert saved is True

    restored = load_analysis_checkpoint(
        path,
        expected_fingerprint=fingerprint,
    )

    assert restored is not None
    assert len(restored.candidates) == 1
    assert len(restored.rejections) == 1

    assert restored.candidates[0].start == 30.0
    assert restored.candidates[0].score == 92
    assert restored.candidates[0].hook == "Winning moment"

    assert restored.rejections[0].reason == "timestamp_overlap"
    assert restored.rejections[0].candidate.start == 10.0
    assert restored.rejections[0].kept.start == 30.0

    assert restored.intent_report == {
        "requested_topic": "gameplay",
    }


def test_checkpoint_rejects_a_different_fingerprint(tmp_path):
    path = tmp_path / "checkpoint.json"

    assert save_analysis_checkpoint(
        path,
        fingerprint="original",
        candidates=[_candidate()],
        rejections=[],
        intent_report=None,
    )

    restored = load_analysis_checkpoint(
        path,
        expected_fingerprint="changed",
    )

    assert restored is None


def test_checkpoint_rejects_corrupt_json(tmp_path):
    path = tmp_path / "checkpoint.json"
    path.write_text("{invalid json", encoding="utf-8")

    assert load_analysis_checkpoint(
        path,
        expected_fingerprint="fingerprint",
    ) is None


def test_checkpoint_rejects_unsupported_schema(tmp_path):
    path = tmp_path / "checkpoint.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 999,
                "fingerprint": "fingerprint",
                "candidates": [],
                "rejections": [],
                "intent_report": None,
            }
        ),
        encoding="utf-8",
    )

    assert load_analysis_checkpoint(
        path,
        expected_fingerprint="fingerprint",
    ) is None


def test_checkpoint_rejects_invalid_candidate_data(tmp_path):
    path = tmp_path / "checkpoint.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "fingerprint": "fingerprint",
                "candidates": [
                    {
                        "start": 10,
                        "end": 5,
                        "score": 90,
                    }
                ],
                "rejections": [],
                "intent_report": None,
            }
        ),
        encoding="utf-8",
    )

    assert load_analysis_checkpoint(
        path,
        expected_fingerprint="fingerprint",
    ) is None


def test_checkpoint_does_not_store_configuration_or_credentials(tmp_path):
    path = tmp_path / "checkpoint.json"

    assert save_analysis_checkpoint(
        path,
        fingerprint="hashed-fingerprint",
        candidates=[_candidate()],
        rejections=[],
        intent_report=None,
    )

    saved_text = path.read_text(encoding="utf-8")

    assert "api_key" not in saved_text
    assert "test-secret-one" not in saved_text
    assert "hashed-fingerprint" in saved_text


def test_fingerprint_changes_when_video_title_changes(tmp_path):
    source = _source(tmp_path)

    first = build_analysis_fingerprint(
        video_id="video-123",
        range_key=None,
        source_path=source,
        source_offset=0.0,
        duration=120.0,
        segments=[Segment(1.0, 4.0, "A test transcript.")],
        content_language="en",
        config={"clips": {"threshold": 50}},
        llm=FakeLLM(),
        video_title="First title",
    )

    second = build_analysis_fingerprint(
        video_id="video-123",
        range_key=None,
        source_path=source,
        source_offset=0.0,
        duration=120.0,
        segments=[Segment(1.0, 4.0, "A test transcript.")],
        content_language="en",
        config={"clips": {"threshold": 50}},
        llm=FakeLLM(),
        video_title="Changed title",
    )

    assert first != second


def test_fingerprint_changes_when_max_tokens_changes(tmp_path):
    first = _fingerprint(tmp_path, max_tokens=100)
    second = _fingerprint(tmp_path, max_tokens=200)

    assert first != second