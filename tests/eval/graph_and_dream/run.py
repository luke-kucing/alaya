"""Benchmark Phase 3 (bi-temporal graph PPR), Phase 4 consolidation mechanics, and outdated facts.

- Graph PPR and the consolidation smoke test exercise the real local ONNX embedder, LanceDB
  store, SQLite graph store, ``memory_recall`` and ``memory_commit_consolidation`` on small
  handwritten vaults. The consolidation part hand-feeds gold supersessions, so it checks the
  commit mechanics, not whether alaya finds outdated facts.
- The outdated-facts suite (#333) generates a seeded fact-update vault (``facts.py``) and
  ingests it three ways: ``explicit`` (v2 written with ``memory_checkpoint(supersedes=[v1])``),
  ``dream`` (raw notes, then ``memory_dream`` with a real LLM; skipped without a key) and
  ``raw`` (no supersession). Gold never reaches ingest except the explicit mode's
  ``supersedes`` target, which an agent knowingly updating a fact would name itself.

    uv run python -m tests.eval.graph_and_dream.run --facts 100 --fact-modes explicit,dream,raw

The dream mode uses ``ALAYA_LLM_URL`` / ``ALAYA_LLM_MODEL`` / ``ALAYA_LLM_API_KEY``; with only
``OPENAI_API_KEY`` set it defaults to ``gpt-4o-mini`` at ``https://api.openai.com/v1``.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

from alaya.index.embedder import clear_query_cache
from alaya.index.reindex import reindex_all
from alaya.index.store import get_store, reset_store
from alaya.tokens import count_tokens
from alaya.tools import memory
from alaya.tools.consolidate import (
    _collect_unconsolidated,
    memory_commit_consolidation,
    memory_consolidation_queue,
    memory_dream,
)
from alaya.tools.memory import memory_checkpoint, memory_recall
from tests.eval.graph_and_dream import facts as fact_gen

RESULTS = Path(__file__).parent.parent / "results"
FACT_MODES = ("explicit", "dream", "raw")


def _write_notes(vault: Path, notes: dict[str, str]) -> None:
    for rel, content in notes.items():
        dest = vault / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)


def _build_graph_vault_notes() -> dict[str, str]:
    """Engineering + story vault with 2-hop entity/project/decision chains, decoys, and chapter gates."""
    pad = (
        "Operational runbooks cover weekly on-call handoffs, staging verification checklists, "
        "alert escalation tiers, capacity review cadences, and postmortem follow-up tracking "
        "across distributed engineering squads. "
    ) * 3
    notes = {
        # Chain 1: Priya -> Horizon -> spec-401 (no mention of Priya or Horizon in spec-401!)
        "people/priya.md": (
            "---\ntitle: Priya Nair\ndate: 2026-01-10\n"
            "relations:\n"
            "  - relation: leads\n"
            "    target: projects/horizon\n"
            "    valid_from: 2025-06-01\n"
            "---\n# Priya Nair\n\n"
            f"Staff engineer who directs [[Horizon]] and mentors the infrastructure squad. {pad}\n"
        ),
        "projects/horizon.md": (
            "---\ntitle: Horizon\ndate: 2026-01-12\n"
            "relations:\n"
            "  - relation: uses_backend\n"
            "    target: decisions/adr-401\n"
            "    valid_from: 2025-07-01\n"
            "---\n# Horizon\n\n"
            f"Core coordination platform. Underlying persistence spec is [[ADR 401]]. {pad}\n"
        ),
        "decisions/adr-401.md": (
            "---\ntitle: ADR 401\ndate: 2025-07-01\n---\n# ADR 401\n\n"
            "Selected a 5-node TiKV Raft cluster with RocksDB engines for strongly consistent state. "
            f"{pad}\n"
        ),
        # Chain 2: Kenji -> Solstice -> adr-402
        "people/kenji.md": (
            "---\ntitle: Kenji Sato\ndate: 2026-01-15\n"
            "relations:\n"
            "  - relation: leads\n"
            "    target: projects/solstice\n"
            "    valid_from: 2025-02-01\n"
            "---\n# Kenji Sato\n\n"
            f"Engineering lead responsible for [[Solstice]] observability. {pad}\n"
        ),
        "projects/solstice.md": (
            "---\ntitle: Solstice\ndate: 2026-01-18\n"
            "relations:\n"
            "  - relation: uses_backend\n"
            "    target: decisions/adr-402\n"
            "    valid_from: 2025-03-01\n"
            "---\n# Solstice\n\n"
            f"High-throughput telemetry pipeline documented in [[ADR 402]]. {pad}\n"
        ),
        "decisions/adr-402.md": (
            "---\ntitle: ADR 402\ndate: 2025-03-01\n---\n# ADR 402\n\n"
            "Switched event aggregation to ClickHouse MergeTree tables partitioned by day. "
            f"{pad}\n"
        ),
        # Chain 3: Amara -> Meridian -> adr-403
        "people/amara.md": (
            "---\ntitle: Amara Okafor\ndate: 2026-02-01\n"
            "relations:\n"
            "  - relation: leads\n"
            "    target: projects/meridian\n"
            "    valid_from: 2025-08-01\n"
            "---\n# Amara Okafor\n\n"
            f"Principal architect overseeing [[Meridian]] edge delivery. {pad}\n"
        ),
        "projects/meridian.md": (
            "---\ntitle: Meridian\ndate: 2026-02-03\n"
            "relations:\n"
            "  - relation: uses_backend\n"
            "    target: decisions/adr-403\n"
            "    valid_from: 2025-08-15\n"
            "---\n# Meridian\n\n"
            f"Global edge fan-out mesh specified in [[ADR 403]]. {pad}\n"
        ),
        "decisions/adr-403.md": (
            "---\ntitle: ADR 403\ndate: 2025-08-15\n---\n# ADR 403\n\n"
            "Selected NATS JetStream leaf nodes for sub-10ms durable pub/sub messaging. "
            f"{pad}\n"
        ),
        # Chain 4: Diego -> Catalyst -> adr-404
        "people/diego.md": (
            "---\ntitle: Diego Morales\ndate: 2026-02-10\n"
            "relations:\n"
            "  - relation: leads\n"
            "    target: projects/catalyst\n"
            "    valid_from: 2025-09-01\n"
            "---\n# Diego Morales\n\n"
            f"Data lead running the [[Catalyst]] offline feature store. {pad}\n"
        ),
        "projects/catalyst.md": (
            "---\ntitle: Catalyst\ndate: 2026-02-12\n"
            "relations:\n"
            "  - relation: uses_backend\n"
            "    target: decisions/adr-404\n"
            "    valid_from: 2025-09-10\n"
            "---\n# Catalyst\n\n"
            f"Local analytical pipeline documented in [[ADR 404]]. {pad}\n"
        ),
        "decisions/adr-404.md": (
            "---\ntitle: ADR 404\ndate: 2025-09-10\n---\n# ADR 404\n\n"
            "Queries run directly in-process via DuckDB over Zstd-compressed Parquet files. "
            f"{pad}\n"
        ),
        # Reveal-safe chapter gating (spoiler must never leak via graph at max_chapter=2)
        "story/maya-profile.md": (
            "---\ntitle: Maya Lin\ndate: 2026-01-01\nchapter: 1\n"
            "relations:\n"
            "  - relation: uncovers\n"
            "    target: story/chapter5-reveal\n"
            "    valid_from_chapter: 5\n"
            "---\n# Maya Lin\n\n"
            f"Archivist at the northern citadel; her investigation leads to [[Chapter 5 Reveal]]. {pad}\n"
        ),
        "story/chapter5-reveal.md": (
            "---\ntitle: Chapter 5 Reveal\ndate: 2026-01-05\nrevealed_at_chapter: 5\n---\n"
            "# Chapter 5 Reveal\n\n"
            f"In Chapter 5 Maya proves the hidden traitor is General Vance. {pad}\n"
        ),
    }
    # Competing technical decoys (same domain vocabulary, unconnected to the queried people!)
    decoys = [
        ("decisions/adr-101.md", "ADR 101", "PostgreSQL primary storage engine handles billing ledger writes."),
        ("decisions/adr-102.md", "ADR 102", "Cassandra distributed storage engine backs legacy session logs."),
        ("decisions/adr-103.md", "ADR 103", "BigQuery analytics database runs marketing attribution dashboards."),
        ("decisions/adr-104.md", "ADR 104", "Snowflake OLAP database stores quarterly finance rollups."),
        ("decisions/adr-105.md", "ADR 105", "Apache Kafka message broker streams clickstream events."),
        ("decisions/adr-106.md", "ADR 106", "RabbitMQ messaging layer routes email notification jobs."),
        ("decisions/adr-107.md", "ADR 107", "SQLite embedded query engine caches mobile client settings."),
        ("decisions/adr-108.md", "ADR 108", "Polars in-process engine executes ad-hoc notebook transforms."),
        ("notes/office-wifi.md", "Office WiFi", "Guest SSID rotates monthly across all floors."),
        ("notes/onboarding.md", "Onboarding", "New hires request YubiKeys and laptops from IT."),
    ]
    for path, title, line in decoys:
        notes[path] = f"---\ntitle: {title}\ndate: 2026-01-04\n---\n# {title}\n\n{line} {pad}\n"
    return notes


def _graph_queries() -> list[dict[str, Any]]:
    return [
        {
            "query": "What storage engine backs the system directed by Priya Nair?",
            "gold": "TiKV Raft cluster",
            "max_chapter": None,
            "forbidden": None,
        },
        {
            "query": "Which database handles event aggregation for Kenji Sato's team?",
            "gold": "ClickHouse MergeTree",
            "max_chapter": None,
            "forbidden": None,
        },
        {
            "query": "What messaging layer powers the platform overseen by Amara Okafor?",
            "gold": "NATS JetStream",
            "max_chapter": None,
            "forbidden": None,
        },
        {
            "query": "Which in-process engine executes queries for Diego Morales?",
            "gold": "DuckDB",
            "max_chapter": None,
            "forbidden": None,
        },
        {
            "query": "What is known about Maya Lin's citadel investigation?",
            "gold": "Archivist at the northern citadel",
            "max_chapter": 2,
            "forbidden": "General Vance",
        },
        {
            "query": "Who is the traitor uncovered in Maya Lin's investigation?",
            "gold": "General Vance",
            "max_chapter": 5,
            "forbidden": None,
        },
    ]


def run_graph_ppr_eval(budget_tokens: int = 500) -> dict[str, Any]:
    """Compare memory_recall with graph_expand off, on, and left to the multi-hop query gate (None)."""
    results_summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="alaya-graph-eval-") as tmp:
        vault = Path(tmp)
        _write_notes(vault, _build_graph_vault_notes())
        store = get_store(vault)
        reindex_all(vault, store)
        store.ensure_fts_index()

        queries = _graph_queries()
        for mode, expand in [("baseline_hybrid", False), ("graph_ppr", True), ("auto", None)]:
            hits = 0
            leaks = 0
            gated_total = 0
            tokens: list[int] = []
            latencies: list[float] = []
            details = []
            for q in queries:
                clear_query_cache()
                t0 = time.perf_counter()
                out = memory_recall(
                    q["query"],
                    vault,
                    budget_tokens=budget_tokens,
                    max_chapter=q["max_chapter"],
                    graph_expand=expand,
                )
                ms = (time.perf_counter() - t0) * 1000
                hit = q["gold"].lower() in out.lower()
                leaked = bool(q["forbidden"] and q["forbidden"].lower() in out.lower())
                if q["forbidden"]:
                    gated_total += 1
                    leaks += int(leaked)
                hits += int(hit)
                tok = count_tokens(out)
                tokens.append(tok)
                latencies.append(ms)
                details.append({
                    "query": q["query"],
                    "hit": hit,
                    "leaked": leaked,
                    "tokens": tok,
                    "ms": round(ms, 1),
                })
            results_summary[mode] = {
                "n": len(queries),
                "evidence_hit": round(hits / len(queries), 3),
                "spoiler_leak_rate": round(leaks / gated_total, 3) if gated_total else 0.0,
                "avg_tokens": round(sum(tokens) / len(tokens)),
                "median_ms": round(statistics.median(latencies), 1),
                "details": details,
            }
        reset_store()
    return results_summary


def _build_episodic_vault_notes() -> dict[str, str]:
    """Raw episodic logs with implicit preferences and superseded technical decisions."""
    filler = (
        "We also reviewed sprint tickets, triaged three UI alignment bugs on mobile Safari, "
        "discussed quarterly hiring timelines with recruiting, checked calendar invites for "
        "next Tuesday's demo day, and confirmed everyone has access to the staging VPN. "
    ) * 4
    return {
        "daily/2026-01-12.md": (
            "---\ntitle: Daily 2026-01-12\ndate: 2026-01-12\n---\n# Daily 2026-01-12\n\n"
            f"{filler}\n\n"
            "Stopped by the corner cafe before standup. Mentioned again that sweet vanilla lattes "
            "give me a headache — I only enjoy an unsweetened single-origin Ethiopian pour-over.\n"
        ),
        "daily/2026-01-19.md": (
            "---\ntitle: Daily 2026-01-19\ndate: 2026-01-19\n---\n# Daily 2026-01-19\n\n"
            f"{filler}\n\n"
            "Booked the Boston red-eye. Reminder for next time: bulkhead seats have no under-seat "
            "bag space; always pick a quiet window seat in rows 20-28.\n"
        ),
        "daily/2026-02-02.md": (
            "---\ntitle: Daily 2026-02-02\ndate: 2026-02-02\n---\n# Daily 2026-02-02\n\n"
            f"{filler}\n\n"
            "During PR review I noted that giant docstrings on two-line helpers add noise — keep "
            "helpers terse and enforce strict pyright typing instead.\n"
        ),
        "daily/2026-02-14.md": (
            "---\ntitle: Daily 2026-02-14\ndate: 2026-02-14\n---\n# Daily 2026-02-14\n\n"
            f"{filler}\n\n"
            "Team dinner debrief: had to send back the shrimp dumplings because of my shellfish "
            "allergy, and skipped the cilantro garnish — loved the hand-pulled Sichuan noodles.\n"
        ),
        # Superseded decision 1: Auth0 -> Keycloak
        "decisions/2025-auth.md": (
            "---\ntitle: Identity Provider 2025\ndate: 2025-04-01\n---\n# Identity Provider\n\n"
            "We authenticate all users through Auth0 SaaS tenants.\n"
        ),
        "daily/2026-03-10.md": (
            "---\ntitle: Daily 2026-03-10\ndate: 2026-03-10\n---\n# Daily 2026-03-10\n\n"
            f"{filler}\n\n"
            "Completed the identity migration off Auth0 to self-hosted Keycloak on Kubernetes.\n"
        ),
        # Superseded decision 2: CircleCI -> GitHub Actions
        "decisions/2025-ci.md": (
            "---\ntitle: CI Pipeline 2025\ndate: 2025-05-01\n---\n# CI Pipeline\n\n"
            "All pull request test suites execute on CircleCI runners.\n"
        ),
        "daily/2026-05-02.md": (
            "---\ntitle: Daily 2026-05-02\ndate: 2026-05-02\n---\n# Daily 2026-05-02\n\n"
            f"{filler}\n\n"
            "Decommissioned CircleCI completely; all CI test suites now run on GitHub Actions.\n"
        ),
        # Noise daily logs
        "daily/2026-03-01.md": f"---\ntitle: Daily 2026-03-01\ndate: 2026-03-01\n---\n{filler}\n",
        "daily/2026-03-05.md": f"---\ntitle: Daily 2026-03-05\ndate: 2026-03-05\n---\n{filler}\n",
        "daily/2026-04-01.md": f"---\ntitle: Daily 2026-04-01\ndate: 2026-04-01\n---\n{filler}\n",
    }


def _dream_queries() -> list[dict[str, Any]]:
    return [
        {
            "query": "What morning beverage preference should I keep in mind for the user?",
            "gold": "Ethiopian pour-over",
            "stale": None,
        },
        {
            "query": "What airline seating preference should I follow when booking flights?",
            "gold": "window seat",
            "stale": None,
        },
        {
            "query": "What code review style and typing rules does the user prefer?",
            "gold": "strict pyright",
            "stale": None,
        },
        {
            "query": "What food allergies or dietary restrictions matter for restaurant bookings?",
            "gold": "shellfish",
            "stale": None,
        },
        {
            "query": "Which identity provider authenticates our users today?",
            "gold": "Keycloak",
            "stale": "Auth0 SaaS",
        },
        {
            "query": "Which CI runner currently executes our pull request tests?",
            "gold": "GitHub Actions",
            "stale": "CircleCI runners",
        },
    ]


def _dream_payload() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    preferences = [
        {
            "title": "Coffee & Morning Beverage Preference",
            "statement": "User prefers unsweetened single-origin Ethiopian pour-over coffee and avoids sweet syrups/lattes.",
            "sources": ["daily/2026-01-12.md"],
        },
        {
            "title": "Airline Flight Seating Preference",
            "statement": "Always book a quiet window seat in rows 20-28 on red-eye flights; avoid bulkhead seats.",
            "sources": ["daily/2026-01-19.md"],
        },
        {
            "title": "Code Review & Typing Preference",
            "statement": "Prefer terse helpers without verbose docstrings and enforce strict pyright typing.",
            "sources": ["daily/2026-02-02.md"],
        },
        {
            "title": "Dietary Restrictions & Food Preferences",
            "statement": "Shellfish allergy, avoids cilantro, enjoys spicy Sichuan noodles.",
            "sources": ["daily/2026-02-14.md"],
        },
    ]
    facts = [
        {
            "title": "Current Identity Provider",
            "statement": "Authentication runs on self-hosted Keycloak on Kubernetes (replaced Auth0 in March 2026).",
            "sources": ["daily/2026-03-10.md"],
        },
        {
            "title": "Current CI Runner",
            "statement": "All pull request test suites execute on GitHub Actions (replaced CircleCI in May 2026).",
            "sources": ["daily/2026-05-02.md"],
        },
    ]
    supersessions = [
        {
            "old": "decisions/2025-auth.md",
            "new": "memory/facts/current-identity-provider.md",
            "reason": "Migrated from Auth0 SaaS to self-hosted Keycloak in 2026-03.",
        },
        {
            "old": "decisions/2025-ci.md",
            "new": "memory/facts/current-ci-runner.md",
            "reason": "Decommissioned CircleCI and moved to GitHub Actions in 2026-05.",
        },
    ]
    return facts, preferences, supersessions


def run_dream_consolidation_eval(budget_tokens: int = 1000) -> dict[str, Any]:
    """Compare raw episodic retrieval vs post-dreaming consolidated retrieval."""
    summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="alaya-dream-eval-") as tmp:
        vault = Path(tmp)
        _write_notes(vault, _build_episodic_vault_notes())
        store = get_store(vault)
        reindex_all(vault, store)
        store.ensure_fts_index()

        queries = _dream_queries()

        def _evaluate(label: str, *, budget: int, margin: float | None = None) -> dict[str, Any]:
            hits = 0
            stale_leaks = 0
            stale_total = 0
            tokens: list[int] = []
            latencies: list[float] = []
            for q in queries:
                clear_query_cache()
                t0 = time.perf_counter()
                out = memory_recall(
                    q["query"],
                    vault,
                    budget_tokens=budget,
                    relevance_margin=margin,
                )
                ms = (time.perf_counter() - t0) * 1000
                hits += int(q["gold"].lower() in out.lower())
                if q["stale"]:
                    stale_total += 1
                    stale_leaks += int(q["stale"].lower() in out.lower())
                tokens.append(count_tokens(out))
                latencies.append(ms)
            return {
                "label": label,
                "n": len(queries),
                "budget": budget,
                "evidence_hit": round(hits / len(queries), 3),
                "stale_leak_rate": round(stale_leaks / stale_total, 3) if stale_total else 0.0,
                "avg_tokens": round(sum(tokens) / len(tokens)),
                "median_ms": round(statistics.median(latencies), 1),
            }

        summary["before_dream"] = _evaluate("raw_episodic", budget=budget_tokens)

        # Run sleep-time consolidation queue + commit
        queue_payload = json.loads(memory_consolidation_queue(vault, limit=20))
        facts, preferences, supersessions = _dream_payload()
        source_paths = sorted(_build_episodic_vault_notes().keys())
        memory_commit_consolidation(
            vault,
            source_paths=source_paths,
            facts=facts,
            preferences=preferences,
            supersessions=supersessions,
        )
        # Ensure new cards and supersession flags are freshly indexed
        reindex_all(vault, store)
        store.ensure_fts_index()

        summary["after_dream"] = _evaluate("post_dream_1k", budget=budget_tokens)
        summary["after_dream_trimmed"] = _evaluate(
            "post_dream_trimmed", budget=budget_tokens, margin=0.25,
        )
        summary["queued_notes_count"] = int(queue_payload.get("returned_count", 0))
        reset_store()
    return summary


# --- Outdated facts (#333) ----------------------------------------------------

def score_context(text: str, current: str, stale: str | None) -> dict[str, bool]:
    """``current_hit``: v2 is in *text*; ``stale``: v1 is in it and v2 is absent or comes later; ``both``."""
    t = text.lower()
    i = t.find(current.lower())
    j = t.find(stale.lower()) if stale else -1
    return {"current_hit": i >= 0, "stale": j >= 0 and (i < 0 or j < i), "both": i >= 0 and j >= 0}


def summarize_facts(rows: list[dict]) -> list[dict]:
    """Rates per (mode, budget): stale and both over changing entities only, ``constant_hit`` over constants."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["mode"], r["budget"])].append(r)

    def rate(rs: list[dict], key: str) -> float:
        return round(sum(r[key] for r in rs) / len(rs), 3) if rs else 0.0

    out = []
    for (mode, budget), rs in groups.items():
        chg = [r for r in rs if r["changes"]]
        const = [r for r in rs if not r["changes"]]
        out.append({"mode": mode, "budget": budget, "n": len(chg), "current_hit": rate(chg, "current_hit"),
                    "stale_rate": rate(chg, "stale"), "both_rate": rate(chg, "both"),
                    "constant_hit": rate(const, "current_hit"),
                    "avg_tokens": round(sum(r["tokens"] for r in rs) / len(rs))})
    return out


def supersession_scores(applied: list[dict], gold_old: set[str]) -> dict[str, Any]:
    """Precision and recall of applied supersessions, judged by the ``old`` note against the gold v1 notes.

    Stems are compared so a ``[[wikilink]]`` and a path to the same note match (generated stems are unique).
    """
    def stem(ref: str) -> str:
        return Path(str(ref).strip().strip("[]").split("|")[0]).stem

    gold = {stem(p) for p in gold_old}
    olds = [stem(a.get("old", "")) for a in applied]
    correct = sum(o in gold for o in olds)
    return {"applied": len(olds), "correct": correct,
            "precision": round(correct / len(olds), 3) if olds else 0.0,
            "recall": round(len(set(olds) & gold) / len(gold), 3) if gold else 0.0}


class _CountingLLM:
    """Pass-through LLM counting calls and tokens (alaya tokenizer); ``complete()`` drops the API's usage."""

    def __init__(self, inner):
        self.inner, self.model, self.max_context_tokens = inner, inner.model, inner.max_context_tokens
        self.calls = self.prompt_tokens = self.output_tokens = 0

    def complete(self, prompt: str, *, system: str | None = None, **kw) -> str:
        self.calls += 1
        self.prompt_tokens += count_tokens((system or "") + prompt)
        out = self.inner.complete(prompt, system=system, **kw)
        self.output_tokens += count_tokens(out)
        return out


def _dream_llm():
    """``EVAL_DREAM_LLM`` (a ``claude:``/``agy:`` CLI spec), else the configured LLM; with only
    ``OPENAI_API_KEY`` set, gpt-4o-mini on the OpenAI API. None if none of these."""
    from alaya.index.llm import get_llm_backend

    if spec := os.environ.get("EVAL_DREAM_LLM"):
        from tests.eval.answer import CliLLM

        return CliLLM(spec)

    if not os.environ.get("ALAYA_LLM_URL") and os.environ.get("OPENAI_API_KEY"):
        os.environ["ALAYA_LLM_URL"] = "https://api.openai.com/v1"
        os.environ.setdefault("ALAYA_LLM_MODEL", "gpt-4o-mini")
        os.environ.setdefault("ALAYA_LLM_API_KEY", os.environ["OPENAI_API_KEY"])
    return get_llm_backend()


def _run_dream(vault: Path, llm, batch: int, max_calls: int) -> dict[str, Any]:
    """Call ``memory_dream`` until the queue is empty; it sees raw notes only, never gold."""
    counter = _CountingLLM(llm)
    applied: list[dict] = []
    skipped: list[Any] = []
    errors: list[str] = []
    cards = 0
    for _ in range(max_calls):
        try:
            out = json.loads(memory_dream(vault, max_notes=batch, llm=counter))
        except Exception as e:  # noqa: BLE001 — a failed batch is never stamped, so it would be picked again
            errors.append(f"{type(e).__name__}: {e}"[:200])
            break
        if out.get("status") != "completed":
            break
        applied += out.get("supersessions_applied") or []
        skipped += out.get("supersessions_skipped") or []
        cards += len(out.get("facts_written") or []) + len(out.get("preferences_written") or [])
    return {"model": llm.model, "batch": batch, "llm_calls": counter.calls,
            "prompt_tokens": counter.prompt_tokens, "output_tokens": counter.output_tokens,
            "cards_written": cards, "guard_skipped": len(skipped), "errors": errors,
            # an error stops the loop, leaving the rest raw: the row then drifts toward the raw baseline
            "left_unconsolidated": len(_collect_unconsolidated(vault, limit=1_000_000)),
            "applied_pairs": applied}


def _recall_by_budget(query: str, vault: Path, budgets: list[int]) -> dict[int, str]:
    """``memory_recall`` output per budget; budgets only change packing, so search once."""
    real, memo = memory.get_memory_context, {}

    def once(*a, **kw):
        if "hits" not in memo:
            memo["hits"] = real(*a, **kw)
        return memo["hits"]

    clear_query_cache()
    with patch.object(memory, "get_memory_context", once):
        return {b: memory_recall(query, vault, budget_tokens=b) for b in budgets}


def run_fact_update_eval(n_entities: int = 100, seed: int = 0, modes: tuple[str, ...] = FACT_MODES,
                         budgets: tuple[int, ...] = (500, 1000, 2000), dream_batch: int = 25) -> dict[str, Any]:
    """Ingest the generated fact-update vault per mode, then score ``memory_recall`` for every entity."""
    fs = fact_gen.generate(n_entities, seed)
    entities = fs["entities"]
    changing = [e for e in entities if e["changes"]]
    rows: list[dict] = []
    info: dict[str, Any] = {"entities": len(changing), "constants": len(entities) - len(changing),
                            "notes": len(fs["notes"]), "seed": seed, "budgets": list(budgets)}
    for mode in modes:
        llm = None
        if mode == "dream":
            llm = _dream_llm()
            if llm is None:
                info["dream"] = {"not_run": "no LLM configured; set OPENAI_API_KEY or ALAYA_LLM_URL to run it"}
                continue
        with tempfile.TemporaryDirectory(prefix=f"alaya-facts-{mode}-") as tmp:
            vault = Path(tmp)
            t0 = time.monotonic()
            if mode == "explicit":
                fact_gen.write(vault, fs["notes"], skip={e["v2_path"] for e in changing})
                for e in changing:  # an agent that knows it is updating names the note it replaces
                    memory_checkpoint(e["id"], "fact-eval", e["v2_sentence"], vault, supersedes=[e["v1_path"]])
            else:
                fact_gen.write(vault, fs["notes"])
            if mode == "dream":
                store = get_store(vault)  # dream retrieves supersession candidates from the index (#345)
                reindex_all(vault, store)
                store.ensure_fts_index()
                stats = _run_dream(vault, llm, dream_batch, max_calls=len(fs["notes"]) // dream_batch + 5)
                stats.update(supersession_scores(stats.pop("applied_pairs"), {e["v1_path"] for e in changing}))
                info["dream"] = stats
            store = get_store(vault)
            reindex_all(vault, store)
            store.ensure_fts_index()
            info[f"{mode}_ingest_seconds"] = round(time.monotonic() - t0, 1)
            for e in entities:
                for b, out in _recall_by_budget(e["query"], vault, list(budgets)).items():
                    rows.append({"mode": mode, "budget": b, "id": e["id"], "kind": e["kind"],
                                 "changes": e["changes"], **score_context(out, e["v2"], e["v1"]),
                                 "tokens": count_tokens(out)})
            reset_store()
    return {"info": info, "summary": summarize_facts(rows), "rows": rows}


def format_facts_markdown(res: dict[str, Any]) -> str:
    info = res["info"]
    lines = [
        f"## Outdated facts (#333) — {info['entities']} changing + {info['constants']} constant entities, "
        f"{info['notes']} notes, seed {info['seed']}",
        "",
        "| Mode | Budget | n | `current_hit` | `stale_rate` | `both_rate` | `constant_hit` | Avg tokens |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res["summary"]:
        lines.append(f"| `{r['mode']}` | {r['budget']} | {r['n']} | **{r['current_hit']:.3f}** | "
                     f"{r['stale_rate']:.3f} | {r['both_rate']:.3f} | {r['constant_hit']:.3f} | {r['avg_tokens']} |")
    d = info.get("dream")
    if d and "not_run" in d:
        lines += ["", f"`dream` not run: {d['not_run']}."]
    elif d:
        lines += ["", f"`dream` ({d['model']}, {d['batch']} notes per call): {d['llm_calls']} LLM calls, "
                      f"{d['prompt_tokens']} prompt + {d['output_tokens']} output tokens, {d['cards_written']} cards; "
                      f"supersessions applied {d['applied']} (correct {d['correct']}), precision "
                      f"{d['precision']:.3f}, recall {d['recall']:.3f}; {d['guard_skipped']} skipped as never "
                      f"offered; {d['left_unconsolidated']} notes left unconsolidated"
                      + (f"; errors: {'; '.join(d['errors'])}" if d["errors"] else "") + "."]
    return "\n".join(lines) + "\n"


def format_markdown(graph_res: dict[str, Any], dream_res: dict[str, Any]) -> str:
    lines = [
        "# Phase 3 (Bi-Temporal Graph PPR) & Phase 4 (Dreaming) Eval",
        "",
        "## Phase 3 — Multi-Hop & Reveal-Safe Graph PPR (`budget_tokens=500`)",
        "",
        "| Mode | `evidence_hit` | `spoiler_leak_rate` | Avg Tokens | Median ms |",
        "|---|---|---|---|---|",
    ]
    for mode in ("baseline_hybrid", "graph_ppr", "auto"):
        r = graph_res[mode]
        lines.append(
            f"| `{mode}` | **{r['evidence_hit']:.3f}** | {r['spoiler_leak_rate']:.3f} | "
            f"{r['avg_tokens']} | {r['median_ms']} ms |"
        )
    lines += [
        "",
        "## Phase 4 — Consolidation commit mechanics (`budget_tokens=1000`)",
        "",
        "Smoke test, not a metric: gold supersessions are hand-fed to `memory_commit_consolidation`, so this",
        "checks the commit mechanics, not whether alaya finds outdated facts (see the outdated-facts section).",
        "",
        "| Stage | `evidence_hit` | `stale_leak_rate` | Avg Tokens | Median ms |",
        "|---|---|---|---|---|",
    ]
    for key in ("before_dream", "after_dream", "after_dream_trimmed"):
        r = dream_res[key]
        lines.append(
            f"| `{r['label']}` | **{r['evidence_hit']:.3f}** | {r['stale_leak_rate']:.3f} | "
            f"{r['avg_tokens']} | {r['median_ms']} ms |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run graph PPR, consolidation smoke test and outdated-facts evals.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    parser.add_argument("--facts", type=int, default=100, help="changing entities in the outdated-facts suite (0 = skip)")
    parser.add_argument("--fact-modes", default=",".join(FACT_MODES))
    parser.add_argument("--budgets", default="500,1000,2000", help="outdated-facts token budgets")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dream-batch", type=int, default=25, help="notes per memory_dream call (tool default 25)")
    args = parser.parse_args(argv)
    modes = tuple(args.fact_modes.split(","))
    if bad := set(modes) - set(FACT_MODES):
        parser.error(f"unknown fact mode {', '.join(sorted(bad))}; choose from {', '.join(FACT_MODES)}")

    graph_res = run_graph_ppr_eval()
    dream_res = run_dream_consolidation_eval()
    facts_res = None
    if args.facts:
        facts_res = run_fact_update_eval(args.facts, args.seed, modes,
                                         tuple(int(b) for b in args.budgets.split(",")), args.dream_batch)
    if args.json:
        print(json.dumps({"graph_ppr": graph_res, "dream_consolidation": dream_res,
                          "outdated_facts": facts_res and {k: facts_res[k] for k in ("info", "summary")}}, indent=2))
    else:
        print(format_markdown(graph_res, dream_res))
        if facts_res:
            print(format_facts_markdown(facts_res))
    if facts_res:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=False).stdout.strip() or "nogit"
        stem = RESULTS / f"facts-{date.today().isoformat()}-{sha}-{args.facts}"
        RESULTS.mkdir(parents=True, exist_ok=True)
        Path(f"{stem}.json").write_text(json.dumps(facts_res, indent=1, default=str))
        Path(f"{stem}.md").write_text(format_facts_markdown(facts_res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
