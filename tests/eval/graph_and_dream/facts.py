"""Seeded fact-update vault for the outdated-facts eval (#333).

``generate(n_entities, seed)`` returns notes and entities. Each *changing* entity has a v1 fact
in an earlier dated note and a v2 fact in a later one (a lunch-spot preference, a vendor decision,
a mailing address, a dependency version or a service owner). *Constant* entities state one value
that never changes, and *distractor* notes mention a changing entity without stating any value.

Gold (which note replaces which) lives only in the returned entity dicts: paths are
``notes/<date>-<n>.md`` with a shuffled counter, titles are ``Log <date> <n>``, and nothing in a
note says v1 or v2, so ingest cannot read the answer off the vault. Every value is a distinct
string that is not a substring of any other value, so finding it in recall output is unambiguous.
Same arguments, same notes and entities.
"""
from __future__ import annotations

import os
import random
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

from tests.eval.vault.generate import _BIRDS, _CITIES, _FILLER, _FIRST, _GREEK, _LAST, _MINERALS, _SERVICE_KINDS

KINDS = ("preference", "vendor", "address", "version", "owner")

_CUISINES = ["Basque", "Sichuan", "Oaxacan", "Levantine", "Keralan", "Georgian", "Hokkaido", "Sardinian", "Yucatecan",
             "Peruvian", "Ethiopian", "Bavarian", "Hunanese", "Moroccan", "Cantonese"]
_PLACES = ["Kitchen", "Canteen", "Noodle Bar", "Taqueria"]
_VENDOR_SUFFIXES = ["works", "cloud", "stack", "grid", "forge", "hub", "nest", "line"]
_STREETS = ["Linden", "Juniper", "Harbor", "Willow", "Granite", "Larkspur", "Copper", "Hawthorn", "Meadow", "Falcon"]
_STREET_KINDS = ["Street", "Avenue", "Lane", "Road"]
_LIBS = ["Postgres", "Redis", "Envoy", "Kafka", "Nginx", "Elasticsearch", "RabbitMQ", "Node.js"]

# (v1 sentence, v2 sentence, query) per kind; v2 never names the old value.
_TEMPLATES = {
    "preference": ("{s} says their favourite lunch spot is {v}.",
                   "{s} has a new favourite lunch spot and now always goes to {v}.",
                   "Where does {s} like to go for lunch these days?"),
    "vendor": ("The {s} project picked {v} as its hosting vendor.",
               "The {s} project moved its hosting to {v} after the contract review.",
               "Which hosting vendor does the {s} project use now?"),
    "address": ("{s}'s mailing address is {v}.",
                "{s} moved house; post for them should now go to {v}.",
                "What is {s}'s current mailing address?"),
    "version": ("{s} runs on {v}.",
                "{s} was upgraded over the weekend and runs on {v}.",
                "Which {lib} version does {s} run at the moment?"),
    "owner": ("{s} is owned by {v}.",
              "Ownership of {s} was handed over to {v}.",
              "Who owns {s} now?"),
}
_DISTRACTOR = "{s} came up in the weekly sync, but nothing about it was decided."
_START = date(2025, 1, 6)


class _Values:
    """Draws values that are unique and never a substring of one another."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.seen: list[str] = []

    def draw(self, make) -> str:
        while True:
            v = make(self.rng)
            low = v.lower()
            if not any(low in s or s in low for s in self.seen):
                self.seen.append(low)
                return v


def _value(kind: str, values: _Values, names: list[str], lib: str) -> str:
    if kind == "preference":
        return values.draw(lambda r: f"{r.choice(_FIRST)}'s {r.choice(_CUISINES)} {r.choice(_PLACES)}")
    if kind == "vendor":
        return values.draw(lambda r: f"{r.choice(_MINERALS)}{r.choice(_VENDOR_SUFFIXES)}")
    if kind == "address":
        return values.draw(lambda r: f"{r.randrange(10, 9990)} {r.choice(_STREETS)} {r.choice(_STREET_KINDS)}, "
                                     f"{r.choice(_CITIES)}")
    if kind == "version":
        return values.draw(lambda r: f"{lib} {r.randrange(1, 20)}.{r.randrange(0, 40)}.{r.randrange(0, 30)}")
    return values.draw(lambda r: names.pop())  # owner: a person who appears nowhere else


def _note(day: date, n: int, rng: random.Random, sentence: str) -> str:
    a, b = rng.sample(_FILLER, 2)
    return f"---\ntitle: Log {day.isoformat()} {n}\ndate: {day.isoformat()}\n---\n# Log {day.isoformat()} {n}\n\n" \
           f"{a} {sentence} {b}\n"


def generate(n_entities: int = 200, seed: int = 0) -> dict:
    """Notes ``{rel: (date, content)}`` and entities (``changes`` False for constants)."""
    if n_entities < 5:
        raise ValueError("n_entities must be at least 5")
    rng = random.Random(seed)
    n_const, n_distract = max(1, n_entities // 4), max(1, n_entities // 2)
    total = n_entities + n_const
    # Disjoint name pools: subjects and owner values never appear in another entity's notes.
    names = [f"{a} {b}" for a, b in rng.sample(list(product(_FIRST, _LAST)), total * 2)]
    services = [f"{a} {b}" for a, b in rng.sample(list(product(_BIRDS, _SERVICE_KINDS)), total)]
    projects = [f"{a} {b}" for a, b in rng.sample(list(product(_BIRDS, _GREEK)), total)]
    values = _Values(rng)

    entities = []
    for i in range(total):
        kind = KINDS[i % len(KINDS)]
        subject = {"vendor": projects, "version": services, "owner": services}.get(kind, names).pop()
        lib = rng.choice(_LIBS)
        v1_tpl, v2_tpl, q_tpl = _TEMPLATES[kind]
        changes = i < n_entities
        v1 = _value(kind, values, names, lib)
        v2 = _value(kind, values, names, lib) if changes else None
        d1 = _START + timedelta(days=rng.randrange(0, 330))
        entities.append({
            "id": f"{'chg' if changes else 'const'}-{i}", "kind": kind, "subject": subject, "changes": changes,
            "query": q_tpl.format(s=subject, lib=lib),
            # constants keep their only value in v2, so "current" is always v2
            "v1": v1 if changes else None, "v2": v2 if changes else v1,
            "d1": d1 if changes else None, "d2": d1 + timedelta(days=rng.randrange(14, 240)) if changes else d1,
            "v1_sentence": v1_tpl.format(s=subject, v=v1) if changes else None,
            "v2_sentence": v2_tpl.format(s=subject, v=v2) if changes else v1_tpl.format(s=subject, v=v1),
        })

    # (date, sentence, owner, slot) for every note, then numbered in shuffled order so paths carry no pairing.
    specs = []
    for e in entities:
        if e["changes"]:
            specs.append((e["d1"], e["v1_sentence"], e, "v1_path"))
        specs.append((e["d2"], e["v2_sentence"], e, "v2_path"))
    changing = [e for e in entities if e["changes"]]
    for _ in range(n_distract):
        e = rng.choice(changing)
        specs.append((_START + timedelta(days=rng.randrange(0, 570)), _DISTRACTOR.format(s=e["subject"]), None, None))
    rng.shuffle(specs)

    notes = {}
    for n, (day, sentence, e, slot) in enumerate(specs):
        rel = f"notes/{day.isoformat()}-{n:04d}.md"
        notes[rel] = (day, _note(day, n, rng, sentence))
        if e is not None:
            e[slot] = rel
    for e in entities:
        e.setdefault("v1_path", None)
    return {"notes": notes, "entities": entities}


def write(vault: Path, notes: dict, skip: set[str] = frozenset()) -> None:
    """Write *notes* except *skip*; each file's mtime is its note date (newest-first queues see real order)."""
    for rel, (day, content) in notes.items():
        if rel in skip:
            continue
        dest = vault / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
        ts = datetime(day.year, day.month, day.day, 12, tzinfo=UTC).timestamp()
        os.utime(dest, (ts, ts))
