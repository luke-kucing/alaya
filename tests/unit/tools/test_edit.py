"""Unit tests for edit tools: replace_section, extract_section."""
from pathlib import Path

import pytest

from alaya.index.chunking import ChunkConfig, SectionChunker
from alaya.tools.edit import replace_section, extract_section
from alaya.tools.write import append_to_note
from alaya.vault import heading_lines


class TestReplaceSection:
    def test_replaces_section_content(self, vault: Path) -> None:
        replace_section(
            "projects/second-brain.md",
            section="Notes",
            new_content="Updated notes content.",
            vault=vault,
        )
        content = (vault / "projects/second-brain.md").read_text()
        assert "Updated notes content." in content

    def test_original_section_removed(self, vault: Path) -> None:
        replace_section(
            "projects/second-brain.md",
            section="Notes",
            new_content="New content.",
            vault=vault,
        )
        content = (vault / "projects/second-brain.md").read_text()
        # original notes content gone
        assert "FastMCP, zk CLI, LanceDB" not in content

    def test_other_sections_preserved(self, vault: Path) -> None:
        replace_section(
            "projects/second-brain.md",
            section="Notes",
            new_content="New content.",
            vault=vault,
        )
        content = (vault / "projects/second-brain.md").read_text()
        assert "## Goal" in content
        assert "## Tasks" in content
        assert "## Links" in content

    def test_section_header_preserved(self, vault: Path) -> None:
        replace_section(
            "projects/second-brain.md",
            section="Notes",
            new_content="New content.",
            vault=vault,
        )
        content = (vault / "projects/second-brain.md").read_text()
        assert "## Notes" in content

    def test_missing_section_raises(self, vault: Path) -> None:
        with pytest.raises(ValueError, match="SECTION_NOT_FOUND"):
            replace_section(
                "projects/second-brain.md",
                section="Nonexistent Section",
                new_content="content",
                vault=vault,
            )

    def test_missing_note_raises(self, vault: Path) -> None:
        with pytest.raises(FileNotFoundError):
            replace_section("projects/ghost.md", section="Goal", new_content="x", vault=vault)

    def test_path_traversal_rejected(self, vault: Path) -> None:
        with pytest.raises(ValueError):
            replace_section("../../etc/passwd", section="x", new_content="y", vault=vault)


class TestExtractSection:
    def test_creates_new_note(self, vault: Path) -> None:
        new_path = extract_section(
            source="projects/second-brain.md",
            section="Notes",
            new_title="second-brain-notes",
            new_directory="resources",
            vault=vault,
        )
        assert (vault / new_path).exists()

    def test_section_content_in_new_note(self, vault: Path) -> None:
        new_path = extract_section(
            source="projects/second-brain.md",
            section="Notes",
            new_title="second-brain-notes",
            new_directory="resources",
            vault=vault,
        )
        content = (vault / new_path).read_text()
        assert "FastMCP, zk CLI, LanceDB" in content

    def test_wikilink_left_in_original(self, vault: Path) -> None:
        extract_section(
            source="projects/second-brain.md",
            section="Notes",
            new_title="second-brain-notes",
            new_directory="resources",
            vault=vault,
        )
        content = (vault / "projects/second-brain.md").read_text()
        assert "[[second-brain-notes]]" in content

    def test_original_section_body_removed(self, vault: Path) -> None:
        extract_section(
            source="projects/second-brain.md",
            section="Notes",
            new_title="second-brain-notes",
            new_directory="resources",
            vault=vault,
        )
        content = (vault / "projects/second-brain.md").read_text()
        assert "FastMCP, zk CLI, LanceDB" not in content

    def test_missing_section_raises(self, vault: Path) -> None:
        with pytest.raises(ValueError, match="SECTION_NOT_FOUND"):
            extract_section(
                source="projects/second-brain.md",
                section="Nonexistent",
                new_title="x",
                new_directory="resources",
                vault=vault,
            )


class TestFencedHeadings:
    """#280: `## ` inside a code fence is not a heading."""

    @staticmethod
    def _note(vault: Path, body: str) -> Path:
        p = vault / "ideas" / "fenced.md"
        p.parent.mkdir(exist_ok=True)
        p.write_text("---\ntitle: Fenced\n---\n" + body)
        return p

    @pytest.mark.parametrize(
        ("opener", "closer"),
        [("```", "```"), ("~~~", "~~~"), ("````", "`````"), ("  ```md", "```")],
    )
    def test_all_callers_ignore_fenced_heading(self, vault: Path, opener: str, closer: str) -> None:
        p = self._note(vault, f"## Real\n{opener}\n## Not a heading\n{closer}\n")
        chunks = SectionChunker().chunk("ideas/fenced.md", p.read_text(), ChunkConfig())
        assert len(chunks) == 1 and "## Not a heading" in chunks[0].text
        with pytest.raises(ValueError, match="SECTION_NOT_FOUND"):
            replace_section("ideas/fenced.md", "Not a heading", "x", vault)
        with pytest.raises(ValueError, match="Section not found"):
            append_to_note("ideas/fenced.md", "x", vault, section_header="Not a heading")
        append_to_note("ideas/fenced.md", "added", vault, section_header="Real")
        assert p.read_text().endswith(f"{closer}\n\nadded\n")

    def test_unclosed_fence_swallows_rest(self, vault: Path) -> None:
        body = "## Real\n~~~\n## Code\n## More code\n"
        assert [t for _, t in heading_lines(body.splitlines())] == ["Real"]
        self._note(vault, body)
        with pytest.raises(ValueError, match="SECTION_NOT_FOUND"):
            extract_section("ideas/fenced.md", "Code", "Code", "ideas", vault)

    def test_shorter_or_mixed_closer_does_not_close(self) -> None:
        lines = ["````", "```", "~~~~", "## in", "````", "## out"]
        assert heading_lines(lines) == [(5, "out")]

    def test_section_after_closed_fence_found(self, vault: Path) -> None:
        self._note(vault, "## A\n```\n## x\n```\n## B\nbee\n")
        new = extract_section("ideas/fenced.md", "B", "Bee", "ideas", vault)
        assert "bee" in (vault / new).read_text()
        assert "## x" in (vault / "ideas/fenced.md").read_text()
