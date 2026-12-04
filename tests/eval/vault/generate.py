"""Seeded synthetic note vault with gold answers taken from the generator's own facts (#334).

``generate(dest, n_notes, seed, link_mode)`` writes a zk or Obsidian vault of people,
services, projects, decisions, incidents, meetings and daily notes, and returns queries:

- ``hops=0``: the query names the gold note (a service, person or project);
- ``hops=1`` / ``hops=2``: the query names only an *anchor* (an incident, meeting or
  decision code); the gold note is 1 or 2 wikilinks away and shares no distinctive term
  with the query, so lexical or semantic match alone cannot find it.

Each query is ``{"id", "query", "hops", "anchor", "gold": [rel path]}``. Same arguments,
same bytes on disk and same queries.

zk mode: ``.zk/config.toml``, slug filenames, ``title:`` frontmatter, title links.
Obsidian mode: ``.obsidian/``, title-as-filename without ``title:``, filename links in
mixed spellings (bare, lowercase, folder-qualified, ``[[X#Heading|alias]]``), every
project overview named ``Overview.md`` (stem collisions resolved by folder), archived
people sharing a stem with the live note (shortest path wins), YAML block and flow tags.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from itertools import product
from pathlib import Path

from alaya.vault import slugify

LINK_MODES = ("zk", "obsidian")
QUERIES_PER_HOP = 50

_FIRST = ["Amara", "Bastian", "Celeste", "Dmitri", "Elif", "Farid", "Greta", "Hiroshi", "Ingrid", "Jonas",
          "Kalani", "Lorenzo", "Mireille", "Nikolai", "Oona", "Priya", "Quentin", "Rasmus", "Saoirse", "Tobias",
          "Ulla", "Valentin", "Wanjiru", "Xavier", "Yusuf", "Zofia", "Anouk", "Bjorn", "Catalina", "Desmond",
          "Esperanza", "Fintan", "Giulia", "Hamza", "Isolde", "Jarrah", "Kenji", "Leonie", "Matteo", "Nadia"]
_LAST = ["Abernathy", "Bergstrom", "Castellanos", "Delacroix", "Eriksen", "Fairweather", "Grimaldi", "Haverford",
         "Ibarra", "Jankowski", "Kowalczyk", "Lindqvist", "Montgomery", "Nakashima", "Okonkwo", "Pemberton",
         "Quintero", "Rosenthal", "Szymanski", "Thibodeaux", "Underhill", "Vasquez", "Whitlock", "Xenakis",
         "Yamamoto", "Zielinski", "Achterberg", "Blackwood", "Cavendish", "Drummond", "Esterhazy", "Fitzgerald",
         "Gallagher", "Holloway", "Iversen", "Jablonski", "Kirkpatrick", "Lockhart", "Moreau", "Northcott"]
_BIRDS = ["Kestrel", "Heron", "Osprey", "Plover", "Wren", "Bittern", "Curlew", "Dunlin", "Egret", "Fulmar",
          "Gannet", "Hoopoe", "Ibis", "Jacana", "Kittiwake", "Lapwing", "Merlin", "Nightjar", "Oriole", "Petrel",
          "Quail", "Redstart", "Shrike", "Tern", "Puffin", "Vireo", "Warbler", "Avocet", "Bunting", "Crake",
          "Dipper", "Eider", "Firecrest", "Godwit", "Harrier", "Jackdaw", "Kingfisher", "Linnet", "Martin", "Nuthatch"]
_SERVICE_KINDS = ["Gateway", "Ledger", "Relay", "Broker", "Scheduler", "Indexer", "Router", "Mailer", "Notifier",
                  "Collector", "Dispatcher", "Registry", "Exporter", "Planner", "Tracker"]
_MINERALS = ["Quartz", "Basalt", "Feldspar", "Garnet", "Obsidian", "Jasper", "Malachite", "Topaz", "Beryl", "Cobalt",
             "Dolomite", "Galena", "Gypsum", "Hematite", "Jade", "Kyanite", "Lazurite", "Mica", "Onyx", "Pyrite",
             "Rhodonite", "Sapphire", "Talc", "Zircon", "Agate", "Bauxite", "Calcite", "Fluorite", "Ilmenite",
             "Jet", "Lepidolite", "Magnetite", "Nephrite", "Olivine", "Peridot", "Rutile", "Sodalite", "Tourmaline",
             "Variscite", "Wulfenite"]
_GREEK = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu",
          "Nu", "Xi", "Omicron", "Pi", "Rho", "Sigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega"]
_REGIONS = ["eu-west", "us-east", "ap-south", "sa-east", "us-west", "eu-north"]
_CITIES = ["Lisbon", "Nairobi", "Osaka", "Toronto", "Melbourne", "Krakow", "Bogota", "Dublin", "Austin", "Seoul"]
_ROLES = ["staff engineer", "engineering manager", "site reliability engineer", "product manager",
          "backend engineer", "data engineer", "security engineer", "platform engineer"]
_SYMPTOMS = ["latency spike", "error burst", "partial outage", "queue backlog", "memory leak",
             "certificate expiry", "disk saturation", "failed deploy"]
_CHOICES = ["move to weekly releases", "adopt contract tests", "freeze the public API", "drop the legacy importer",
            "switch to managed Postgres", "add a canary stage", "split the monorepo build", "retire the batch job"]
_FILLER = [
    "Action items were captured and owners agreed to follow up before the next sync.",
    "The team reviewed the dashboard and agreed the alert thresholds still look reasonable.",
    "Staging verification passed after the second attempt once the fixtures were refreshed.",
    "Capacity looks fine for the quarter but the growth curve deserves another look in a month.",
    "Documentation was updated and linked from the runbook so on-call can find it quickly.",
    "There was a short discussion about test flakiness and whether to quarantine the slow suite.",
    "Rollout will be gradual, starting with internal traffic and widening after a clean day.",
    "Nobody objected to the plan, though a few questions about migration order stayed open.",
    "Metrics from the last two weeks show steady throughput with a small bump on Mondays.",
    "We should revisit the retry policy because timeouts still cascade under heavy load.",
    "The postmortem template was filled in and shared with the wider engineering group.",
    "Dependencies were bumped and the changelog notes nothing that affects this area.",
    "A follow-up ticket tracks the cleanup of stale feature flags left from the spring.",
    "Pairing sessions helped new joiners get familiar with the deploy pipeline.",
    "The budget review is still pending, so hiring for the backfill is paused for now.",
    "Logging volume dropped after the noisy debug statements were removed last sprint.",
    "Security asked for a short threat model before the external launch goes ahead.",
    "Load tests ran overnight and the error rate stayed under the agreed objective.",
    "The roadmap slide was trimmed to three themes so the review stays focused.",
    "Support tickets mentioning slowness have dropped since the cache warmup change.",
    "Everyone agreed to keep the weekly demo short and focused on user-visible changes.",
    "The vendor contract renews in the autumn and procurement wants usage numbers first.",
    "A design doc is in progress and will circulate for comments early next week.",
    "Config drift between regions was spotted and a reconciliation job was scheduled.",
]


def generate(dest: Path, n_notes: int, seed: int, link_mode: str) -> list[dict]:
    """Write about *n_notes* notes into *dest* (zk or obsidian *link_mode*) and return the queries."""
    if link_mode not in LINK_MODES:
        raise ValueError(f"link_mode must be one of {LINK_MODES}")
    if n_notes < 60:
        raise ValueError("n_notes must be at least 60")
    rng = random.Random(seed)
    v = _Vault(Path(dest), link_mode == "obsidian", rng)

    n_people, n_services, n_projects = n_notes // 10, n_notes // 20, n_notes // 20
    n_decisions, n_incidents, n_meetings = n_notes // 10, n_notes * 3 // 20, n_notes // 5
    n_archived = max(1, n_people // 20)
    n_daily = n_notes - (n_people + n_archived + n_services + n_projects + n_decisions + n_incidents + n_meetings)

    # Names are sampled without replacement from disjoint pools, so every name is unique by construction.
    # shortcut: pools cap n_notes at about 16k (rng.sample raises); widen the pools if a bigger vault is needed.
    people = [f"{a} {b}" for a, b in rng.sample(list(product(_FIRST, _LAST)), n_people)]
    services = [f"{a} {b}" for a, b in rng.sample(list(product(_BIRDS, _SERVICE_KINDS)), n_services)]
    projects = [f"{a} {b}" for a, b in rng.sample(list(product(_MINERALS, _GREEK)), n_projects)]

    person = [v.path("people", name) for name in people]
    archived = [v.path("archive/people", name if v.obsidian else f"{name} (archived)") for name in people[:n_archived]]
    service = [v.path("services", name) for name in services]
    project = [v.path(f"projects/{name if v.obsidian else slugify(name)}", "Overview", title=f"{name} overview")
               for name in projects]
    decision = [v.path("decisions", f"Decision DEC-{20000 + i}") for i in range(n_decisions)]
    incident = [v.path("incidents", f"Incident INC-{10000 + i}") for i in range(n_incidents)]
    meeting = [v.path("meetings", f"Meeting MTG-{60000 + i}") for i in range(n_meetings)]
    start = date(2025, 1, 6)
    daily = [v.path("daily", (start + timedelta(days=i)).isoformat()) for i in range(n_daily)]

    owner = [rng.randrange(n_people) for _ in services]
    lead = [rng.randrange(n_people) for _ in projects]
    built_on = [rng.randrange(n_services) for _ in projects]
    dec_project = [rng.randrange(n_projects) for _ in decision]
    inc_service = [rng.randrange(n_services) for _ in incident]
    mtg_project = [rng.randrange(n_projects) for _ in meeting]

    def others(exclude: int, k: int) -> list[int]:
        """*k* distinct people other than *exclude*, so no anchor links straight to a 2-hop gold person."""
        picked: list[int] = []
        while len(picked) < k:
            p = rng.randrange(n_people)
            if p != exclude and p not in picked:
                picked.append(p)
        return picked

    for i, name in enumerate(people):
        owns = [s for s, o in enumerate(owner) if o == i]
        leads = [p for p, ld in enumerate(lead) if ld == i]
        body = [f"{name} is a {rng.choice(_ROLES)} based in {rng.choice(_CITIES)}. Badge number: B-{30000 + i}.",
                "", "## Responsibilities", ""]
        if owns:
            body.append("Owns " + ", ".join(v.link(service[s]) for s in owns) + ".")
        if leads:
            body.append("Leads " + ", ".join(v.link(project[p]) for p in leads) + ".")
        v.write(person[i], ["person", "team"], body)
    for i, name in enumerate(people[:n_archived]):
        v.write(archived[i], ["person", "archived"], [f"Archived contractor profile for {name}. No longer active."])
    for i, name in enumerate(services):
        cluster = f"{rng.choice(_REGIONS)}-{40000 + i}"
        v.write(service[i], ["service"], [f"{name} runs on cluster {cluster}.", "", "## Ownership", "",
                                          f"Owner: {v.link(person[owner[i]])}."])
    for i in range(n_projects):
        v.write(project[i], ["project"], [f"Budget code: BC-{50000 + i}.", f"Lead: {v.link(person[lead[i]])}.",
                                          f"Built on {v.link(service[built_on[i]])}."])
    for i in range(n_decisions):
        p = dec_project[i]
        by = ", ".join(v.link(person[x]) for x in others(lead[p], 2))
        v.write(decision[i], ["decision"], [f"Decision DEC-{20000 + i} for {v.link(project[p])}: "
                                            f"{rng.choice(_CHOICES)}.", f"Decided by {by}."])
    for i in range(n_incidents):
        s = inc_service[i]
        responders = ", ".join(v.link(person[x]) for x in others(owner[s], 2))
        svc = v.link(service[s], heading="Ownership", alias="the impacted service") if rng.random() < 0.3 \
            else v.link(service[s])
        v.write(incident[i], ["incident", "oncall"], [f"Incident INC-{10000 + i}: {rng.choice(_SYMPTOMS)} on {svc}.",
                                                      f"Responders: {responders}."])
    for i in range(n_meetings):
        attendees = ", ".join(v.link(person[x]) for x in others(-1, 3))
        v.write(meeting[i], ["meeting"], [f"Meeting MTG-{60000 + i}: review of {v.link(project[mtg_project[i]])}.",
                                          f"Attendees: {attendees}."])
    day_events: list[list[str]] = [[] for _ in daily]
    for rel in decision + incident + meeting:
        day_events[rng.randrange(n_daily)].append(rel)
    for i, rel in enumerate(daily):
        body = [f"- {v.link(e)}" for e in day_events[i]] + [f"- Caught up with {v.link(person[rng.randrange(n_people)])}."]
        v.write(rel, ["daily"], body, filler=2)

    candidates: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    for i, name in enumerate(services):
        candidates[0].append(_q(0, f"Which cluster does {name} run on?", service[i], service[i]))
    for i, name in enumerate(people):
        candidates[0].append(_q(0, f"What is the badge number of {name}?", person[i], person[i]))
    for i, name in enumerate(projects):
        candidates[0].append(_q(0, f"What is the budget code for {name}?", project[i], project[i]))
    for i, s in enumerate(inc_service):
        code = f"INC-{10000 + i}"
        candidates[1].append(_q(1, f"Which cluster runs the service that incident {code} hit?", incident[i], service[s]))
        candidates[2].append(_q(2, f"What is the badge number of the person who owns the service that incident "
                                   f"{code} hit?", incident[i], person[owner[s]]))
    for i, p in enumerate(mtg_project):
        candidates[1].append(_q(1, f"What is the budget code of the project reviewed in meeting MTG-{60000 + i}?",
                                meeting[i], project[p]))
    for i, p in enumerate(dec_project):
        candidates[2].append(_q(2, f"What is the badge number of the lead of the project that decision "
                                   f"DEC-{20000 + i} applies to?", decision[i], person[lead[p]]))
    queries = []
    for hops, qs in candidates.items():
        for j, q in enumerate(rng.sample(qs, min(QUERIES_PER_HOP, len(qs)))):
            queries.append({"id": f"h{hops}-{j:03d}", **q})
    return queries


def _q(hops: int, query: str, anchor: str, gold: str) -> dict:
    return {"query": query, "hops": hops, "anchor": anchor, "gold": [gold]}


class _Vault:
    def __init__(self, root: Path, obsidian: bool, rng: random.Random) -> None:
        self.root, self.obsidian, self.rng = root, obsidian, rng
        self.titles: dict[str, str] = {}
        marker = root / (".obsidian" if obsidian else ".zk")
        marker.mkdir(parents=True, exist_ok=True)
        if obsidian:
            (marker / "app.json").write_text("{}\n")
        else:
            (marker / "config.toml").write_text('[note]\nfilename = "{{slug title}}"\n')

    def path(self, folder: str, stem: str, title: str | None = None) -> str:
        """Rel path for a note; Obsidian keeps the title as filename, zk slugifies it."""
        rel = f"{folder}/{stem if self.obsidian else slugify(stem)}.md"
        self.titles[rel] = title or stem
        return rel

    def link(self, rel: str, heading: str | None = None, alias: str | None = None) -> str:
        if not self.obsidian:
            target = self.titles[rel]
        else:
            no_ext = rel[:-3]
            stem = no_ext.rsplit("/", 1)[-1]
            if stem == "Overview":  # colliding stem: full path, or the shorter folder suffix Obsidian also accepts
                target = no_ext if self.rng.random() < 0.75 else no_ext.split("/", 1)[1]
            else:
                target = self.rng.choice([stem, stem.lower(), no_ext])
        return f"[[{target}{'#' + heading if heading else ''}{'|' + alias if alias else ''}]]"

    def write(self, rel: str, tags: list[str], body: list[str], filler: int = 5) -> None:
        title = self.titles[rel]
        if self.obsidian:
            tag_yaml = (f"tags: [{', '.join(tags)}]" if self.rng.random() < 0.5
                        else "tags:\n" + "\n".join(f"  - {t}" for t in tags))
            fm = ["---", tag_yaml, "---"]
        else:
            fm = ["---", f"title: {title}", f"tags: [{', '.join(tags)}]", "---"]
        text = "\n".join([*fm, "", f"# {title}", "", *body, "", " ".join(self.rng.sample(_FILLER, filler)), ""])
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
