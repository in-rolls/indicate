"""Tests for pratfall crash-reporting integration in indicate."""

from __future__ import annotations

import io

import pytest

from indicate import UnknownLanguageError, UnsupportedPairError, api
from indicate._reporting import reporter


def test_user_errors_do_not_emit_crash_report(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.StringIO()
    monkeypatch.setattr(reporter, "_stream", buf)
    reporter.last_report = None

    with pytest.raises(TypeError):
        api.transliterate(None)  # type: ignore[arg-type]
    assert buf.getvalue() == ""
    assert reporter.last_report is None

    with pytest.raises(UnknownLanguageError):
        api.transliterate("hello", source="klingon", target="english")
    assert buf.getvalue() == ""
    assert reporter.last_report is None

    with pytest.raises(UnsupportedPairError):
        api.transliterate("12345")
    assert buf.getvalue() == ""
    assert reporter.last_report is None


def test_internal_error_emits_privacy_safe_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.StringIO()
    monkeypatch.setattr(reporter, "_stream", buf)
    reporter.last_report = None

    # Return an invalid backend so the crash originates inside indicate/engine.py
    # (verifying only_internal_frames=True triggers on internal frames).
    monkeypatch.setattr(api, "build", lambda *_args, **_kwargs: [None])

    private_name = "राजशेखर PRIVATE_VOTER_999"
    with pytest.raises(AttributeError):
        api.transliterate_batch(
            [private_name, "नमस्ते"],
            source="hindi",
            target="english",
            engine="lookup",
        )

    output = buf.getvalue()
    assert "https://github.com/in-rolls/indicate/issues/new?" in output
    assert reporter.last_report is not None

    report = reporter.last_report
    md = report.to_markdown()
    url = report.issue_url()

    assert "in-rolls/indicate" in report.repo
    assert "AttributeError" in md
    assert "hindi" in md
    assert "batch_size" in md
    assert private_name not in md
    assert "PRIVATE_VOTER_999" not in md
    assert "PRIVATE_VOTER_999" not in url
    assert "राजशेखर" not in md
    assert "राजशेखर" not in url
