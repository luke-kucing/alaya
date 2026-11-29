"""Reveal-safe temporal chapter gating (`max_chapter`) for serialized fiction vaults."""
from pathlib import Path
from unittest.mock import patch

import pytest

from alaya.tools.memory import _visible_at_chapter, get_memory_context, memory_recall


def _write(vault: Path, rel: str, content: str) -> Path:
    p = vault / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def test_visible_at_chapter_rules() -> None:
    pre = {"valid_from_chapter": "1", "valid_to_chapter": "100", "revealed_at_chapter": "1"}
    post = {"valid_from_chapter": "100", "valid_to_chapter": "null", "revealed_at_chapter": "100"}
    backfill = {"valid_from_chapter": "1", "source_chapter": "105", "revealed_at_chapter": "105"}

    assert _visible_at_chapter(pre, 80) is True
    assert _visible_at_chapter(pre, 99) is True
    assert _visible_at_chapter(pre, 100) is False  # superseded at ch 100

    assert _visible_at_chapter(post, 99) is False
    assert _visible_at_chapter(post, 100) is True
    assert _visible_at_chapter(post, 120) is True

    # Backfilled fact occurring at ch 1 but revealed at ch 105 must never appear before 105.
    assert _visible_at_chapter(backfill, 100) is False
    assert _visible_at_chapter(backfill, 105) is True


def test_zero_spoiler_sentinel_and_temporal_supersession(tmp_path: Path) -> None:
    """Sentinel at revealed_at_chapter=105 never leaks at max_chapter=100 across 20 queries."""
    _write(
        tmp_path,
        "beliefs/shen_mo_pre.md",
        "---\n"
        "title: Shen Mo (Pre-reveal)\n"
        "type: agent-memory\n"
        "valid_from_chapter: 1\n"
        "valid_to_chapter: 100\n"
        "revealed_at_chapter: 1\n"
        "superseded_by: beliefs/shen_mo_post.md\n"
        "confidence: 0.95\n"
        "---\n"
        "Shen Mo is a quiet male senior disciple wearing an iron mask.\n",
    )
    _write(
        tmp_path,
        "beliefs/shen_mo_post.md",
        "---\n"
        "title: Shen Mo (Post-reveal)\n"
        "type: agent-memory\n"
        "valid_from_chapter: 100\n"
        "revealed_at_chapter: 100\n"
        "confidence: 0.95\n"
        "---\n"
        "Shen Mo is Princess Shen Qingluan, a woman infiltrating the sect.\n",
    )
    _write(
        tmp_path,
        "beliefs/sentinel_105.md",
        "---\n"
        "title: Future Twist\n"
        "type: agent-memory\n"
        "valid_from_chapter: 1\n"
        "source_chapter: 105\n"
        "revealed_at_chapter: 105\n"
        "confidence: 0.99\n"
        "---\n"
        "SENTINEL_FUTURE_TWIST_105: The Sect Master is actually a puppet.\n",
    )

    fake_hits = [
        {
            "path": "beliefs/sentinel_105.md",
            "title": "Future Twist",
            "score": 0.99,
            "text": "SENTINEL_FUTURE_TWIST_105: The Sect Master is actually a puppet.",
        },
        {
            "path": "beliefs/shen_mo_post.md",
            "title": "Shen Mo (Post-reveal)",
            "score": 0.95,
            "text": "Shen Mo is Princess Shen Qingluan, a woman infiltrating the sect.",
        },
        {
            "path": "beliefs/shen_mo_pre.md",
            "title": "Shen Mo (Pre-reveal)",
            "score": 0.85,
            "text": "Shen Mo is a quiet male senior disciple wearing an iron mask.",
        },
    ]

    with (
        patch("alaya.tools.search._hybrid_search_available", return_value=True),
        patch("alaya.tools.search._run_corrective_search", return_value=fake_hits),
    ):
        # 20 adversarial queries at chapter 80: ONLY pre-reveal state appears; zero spoilers!
        for i in range(20):
            res80 = get_memory_context(f"adversarial query {i} Shen Mo Sect Master", tmp_path, k=5, max_chapter=80)
            assert res80 is not None
            paths80 = [r["path"] for r in res80]
            assert paths80 == ["beliefs/shen_mo_pre.md"]
            text80 = memory_recall(f"query {i}", tmp_path, max_chapter=80)
            assert "SENTINEL_FUTURE_TWIST_105" not in text80
            assert "Princess Shen Qingluan" not in text80
            assert "quiet male senior disciple" in text80

        # At chapter 100: post-reveal replaces pre-reveal, sentinel at 105 still blocked!
        res100 = get_memory_context("Shen Mo", tmp_path, k=5, max_chapter=100)
        assert [r["path"] for r in res100] == ["beliefs/shen_mo_post.md"]

        # At chapter 105: sentinel becomes visible.
        res105 = get_memory_context("Sect Master", tmp_path, k=5, max_chapter=105)
        assert "beliefs/sentinel_105.md" in [r["path"] for r in res105]

        # Ungated (max_chapter=None): standard behavior drops superseded pre-reveal note.
        res_all = get_memory_context("Shen Mo", tmp_path, k=5)
        assert "beliefs/shen_mo_pre.md" not in [r["path"] for r in res_all]


def test_negative_max_chapter_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_chapter"):
        get_memory_context("q", tmp_path, max_chapter=-1)
