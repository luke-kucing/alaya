"""Unit tests for vault_graph tool."""
import json

import pytest
from pathlib import Path


from alaya.backend.protocol import LinkResolution
from alaya.tools.graph import vault_graph


def _make_vault(tmp_path: Path) -> Path:
    root = tmp_path / "graph_vault"
    root.mkdir()
    (root / "notes").mkdir()

    # hub: linked to by two others
    (root / "notes" / "hub.md").write_text(
        "---\ntitle: Hub\ndate: 2026-01-01\n---\nCentral note.\n"
    )
    (root / "notes" / "a.md").write_text(
        "---\ntitle: A\ndate: 2026-01-01\n---\nSee [[Hub]].\n"
    )
    (root / "notes" / "b.md").write_text(
        "---\ntitle: B\ndate: 2026-01-01\n---\nAlso [[Hub]] and [[A]].\n"
    )
    # orphan: no links in or out
    (root / "notes" / "orphan.md").write_text(
        "---\ntitle: Orphan\ndate: 2026-01-01\n---\nStands alone.\n"
    )
    return root


class TestVaultGraph:
    def test_returns_valid_json(self, tmp_path: Path) -> None:
        vault = _make_vault(tmp_path)
        result = vault_graph(vault)
        data = json.loads(result)
        assert "node_count" in data
        assert "edge_count" in data
        assert "orphan_count" in data

    def test_counts_nodes_and_edges(self, tmp_path: Path) -> None:
        vault = _make_vault(tmp_path)
        data = json.loads(vault_graph(vault))
        assert data["node_count"] == 4
        assert data["edge_count"] == 3  # Hub, Hub, A

    def test_detects_orphan(self, tmp_path: Path) -> None:
        vault = _make_vault(tmp_path)
        data = json.loads(vault_graph(vault))
        assert data["orphan_count"] == 1
        assert any("orphan" in p for p in data["orphans"])

    def test_detects_hub(self, tmp_path: Path) -> None:
        vault = _make_vault(tmp_path)
        data = json.loads(vault_graph(vault))
        assert data["hubs"][0]["title"] == "Hub"
        assert data["hubs"][0]["inlinks"] == 2

    def test_handles_wikilink_alias(self, tmp_path: Path) -> None:
        vault = tmp_path / "alias_vault"
        vault.mkdir()
        (vault / "target.md").write_text("---\ntitle: Target\ndate: 2026-01-01\n---\n")
        (vault / "source.md").write_text("---\ntitle: Source\ndate: 2026-01-01\n---\n[[Target|display text]]\n")
        data = json.loads(vault_graph(vault))
        assert data["edge_count"] == 1

    def test_empty_vault(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        data = json.loads(vault_graph(empty))
        assert data["node_count"] == 0
        assert data["orphan_count"] == 0

    def test_max_nodes_truncates(self, tmp_path: Path) -> None:
        vault = _make_vault(tmp_path)
        data = json.loads(vault_graph(vault, max_nodes=2))
        assert data["node_count"] <= 2
        assert data["truncated"] is True

    def test_directory_filter(self, tmp_path: Path) -> None:
        vault = _make_vault(tmp_path)
        data = json.loads(vault_graph(vault, directory="notes"))
        assert data["node_count"] == 4  # all are in notes/


class TestGraphAddRelationsMalformed:
    def test_keeps_existing_relations_when_title_has_colon(self, tmp_path: Path) -> None:
        """#276: a malformed title must not drop existing block-list relations."""
        from alaya.tools.graph import graph_add_relations
        from alaya.vault import parse_frontmatter

        (tmp_path / ".obsidian").mkdir()
        note = tmp_path / "rel.md"
        note.write_text(
            "---\ntitle: Meeting: Q3 plan\nrelations:\n"
            "  - {src: Alice, relation: manages, dst: Bob}\n---\n\nBody.\n"
        )
        graph_add_relations("rel.md", [{"src": "Bob", "relation": "manages", "dst": "Carol"}], tmp_path)
        updated = note.read_text()
        assert "title: Meeting: Q3 plan" in updated
        rels = parse_frontmatter(updated)[0]["relations"]
        assert {"src": "Alice", "relation": "manages", "dst": "Bob"} in rels
        assert {"src": "Bob", "relation": "manages", "dst": "Carol"} in rels


DEEP = "areas/deep/x/Plan.md"


def _plan_vault(tmp_path: Path, link: str) -> Path:
    root = tmp_path / "plan_vault"
    for rel in ("projects/Plan.md", DEEP):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("Plan body.\n")
    (root / "src.md").write_text(f"See {link}.\n")
    (root / ".obsidian").mkdir()
    return root


def _fs_graph(vault: Path, use_cache: bool) -> dict:
    from alaya.cache import VaultMetadataCache

    cache = VaultMetadataCache(vault) if use_cache else None
    return json.loads(vault_graph(vault, link_resolution=LinkResolution.FILENAME, cache=cache))


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("link", [
    "[[areas/deep/x/Plan]]", "[[Areas/Deep/X/plan]]", "[[areas/deep/x/Plan#Sec|alias]]",
])
def test_filename_mode_folder_link_hits_deep_file_only(tmp_path: Path, link: str, use_cache: bool) -> None:
    data = _fs_graph(_plan_vault(tmp_path, link), use_cache)
    assert [(h["path"], h["inlinks"]) for h in data["hubs"]] == [(DEEP, 1)]


@pytest.mark.parametrize("use_cache", [False, True])
def test_filename_mode_lowercase_stem_resolves(tmp_path: Path, use_cache: bool) -> None:
    data = _fs_graph(_plan_vault(tmp_path, "[[plan]]"), use_cache)
    assert [h["path"] for h in data["hubs"]] == ["projects/Plan.md"]  # shortest path wins
