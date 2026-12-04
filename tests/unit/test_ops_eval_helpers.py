"""Pure helpers of the ops eval (tests/eval/ops/run.py); no server is started here."""
from tests.eval.ops.run import fmt, markdown, median_of, percentile, rss_mb


def test_percentile_interpolates_and_handles_edges():
    assert percentile([5.0], 95) == 5.0
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([4, 1, 3, 2], 100) == 4
    assert percentile(list(range(101)), 95) == 95


def test_rss_unit_conversion_per_platform():
    assert rss_mb(512 * 1024 * 1024, "Darwin") == 512  # bytes
    assert rss_mb(512 * 1024, "Linux") == 512  # kilobytes


def test_median_of_skips_none():
    assert median_of([{"a": 1, "b": None}, {"a": 3, "b": None}, {"a": 2, "b": 4}]) == {"a": 2, "b": 4}
    assert median_of([{"a": None}]) == {"a": None}


def test_fmt_none():
    assert fmt(None) == "n/a"
    assert fmt(1.234, 1) == "1.2"


def test_markdown_summary_row_and_cold_line():
    row = {"notes": 100, "index_s": 5.0, "notes_per_s": 20.0, "index_rss_mb": 1000.0, "connect_s": 0.5,
           "first_recall_s": 0.8, "recall_p50_ms": 24.0, "recall_p95_ms": 26.0, "edit_to_searchable_s": None}
    meta = {"repeats": 3, "embedder": "m", "machine": {"cpu": "X", "cores": 4, "ram_gb": 16, "os": "Linux 6"},
            "cold": {"notes": 100, "connect_s": 0.5, "first_recall_s": 20.0}}
    out = markdown([row], meta)
    assert "| 100 | 5.0 | 20.0 | 1000 | 0.50 | 0.80 | 24 | 26 | n/a |" in out
    assert "Machine: X, 4 cores, 16 GB RAM" in out
    assert "Cold model cache (100 notes)" in out
