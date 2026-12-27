"""Tests for vault.py shared utilities: parse_note, render_frontmatter."""
import pytest

from alaya.vault import parse_note, render_frontmatter, set_frontmatter_field


class TestParseNote:
    def test_basic_frontmatter(self):
        content = "---\ntitle: My Note\ndate: 2026-01-01\n---\nBody text."
        note = parse_note(content)
        assert note.title == "My Note"
        assert note.date == "2026-01-01"
        assert note.body == "Body text."

    def test_tags_in_frontmatter(self):
        content = "---\ntitle: T\ntags: project python\n---\nBody."
        note = parse_note(content)
        assert note.tags == ["project", "python"]

    def test_inline_hashtags_when_no_frontmatter_tags(self):
        content = "---\ntitle: T\n---\n#project #python\nBody."
        note = parse_note(content)
        assert note.tags == ["project", "python"]

    def test_frontmatter_tags_take_precedence(self):
        content = "---\ntitle: T\ntags: alpha\n---\n#beta\nBody."
        note = parse_note(content)
        assert note.tags == ["alpha"]

    def test_no_frontmatter(self):
        content = "Just body text."
        note = parse_note(content)
        assert note.title == ""
        assert note.date == ""
        assert note.tags == []
        assert note.body == "Just body text."

    def test_extra_fields(self):
        content = "---\ntitle: T\narchived_reason: stale\n---\nBody."
        note = parse_note(content)
        assert note.extra["archived_reason"] == "stale"

    def test_value_with_colon(self):
        content = "---\ntitle: My Note: A Subtitle\n---\nBody."
        note = parse_note(content)
        assert note.title == "My Note: A Subtitle"

    def test_empty_value(self):
        content = "---\ntitle:\ndate: 2026-01-01\n---\nBody."
        note = parse_note(content)
        assert note.title == ""
        assert note.date == "2026-01-01"

    def test_body_stripped_of_leading_newlines(self):
        content = "---\ntitle: T\n---\n\n\nBody."
        note = parse_note(content)
        assert note.body.startswith("Body.")

    def test_unclosed_frontmatter_treated_as_body(self):
        content = "---\ntitle: T\nBody."
        note = parse_note(content)
        assert note.title == ""
        assert "---" in note.body


class TestParseInlineTagsBounds:
    def test_long_line_returns_empty(self):
        from alaya.vault import _parse_inline_tags, _MAX_TAG_LINE_LEN
        long_line = ("#tag " * (_MAX_TAG_LINE_LEN // 5 + 10)).strip()
        assert len(long_line) > _MAX_TAG_LINE_LEN
        assert _parse_inline_tags(long_line) == []

    def test_tag_count_capped_at_max(self):
        from alaya.vault import _parse_inline_tags, _MAX_TAGS
        # build a line with exactly MAX_TAGS + 5 short tags, under 500 chars
        tags = " ".join(f"#t{i}" for i in range(_MAX_TAGS + 5))
        result = _parse_inline_tags(tags)
        assert len(result) == _MAX_TAGS

    def test_normal_tags_still_parsed(self):
        from alaya.vault import _parse_inline_tags
        assert _parse_inline_tags("#python #fastmcp #notes") == ["python", "fastmcp", "notes"]

    def test_line_with_non_tag_content_returns_empty(self):
        from alaya.vault import _parse_inline_tags
        assert _parse_inline_tags("This is a sentence, not tags.") == []


class TestRenderFrontmatter:
    def test_basic(self):
        meta = {"title": "My Note", "date": "2026-01-01"}
        result = render_frontmatter(meta)
        assert result == "---\ntitle: My Note\ndate: 2026-01-01\n---\n"

    def test_empty_value(self):
        meta = {"title": "T", "archived_reason": ""}
        result = render_frontmatter(meta)
        assert "archived_reason:\n" in result

    def test_value_with_colon(self):
        meta = {"title": "My Note: Sub"}
        result = render_frontmatter(meta)
        assert 'title: "My Note: Sub"\n' in result


TRICKY_TITLES = ["foo: bar", "#hashtag start", 'say "hi"', "back\\slash: x", "it's [odd]", "plain"]


class TestTitleRoundTrip:
    """#151: titles with YAML specials are quoted on write and unquoted on read."""

    @pytest.mark.parametrize("title", TRICKY_TITLES)
    def test_create_note_round_trips(self, tmp_path, title):
        import yaml
        from alaya.tools.write import create_note

        rel = create_note(title, "ideas", [], "body", tmp_path)
        content = (tmp_path / rel).read_text()
        assert parse_note(content).title == title
        fm = content.split("---")[1]
        assert yaml.safe_load(fm)["title"] == title  # what zk/Obsidian see

    @pytest.mark.parametrize("title", TRICKY_TITLES)
    def test_rename_note_round_trips(self, tmp_path, title):
        from alaya.tools.structure import rename_note
        from alaya.tools.write import create_note

        rel = create_note("start", "ideas", [], "body", tmp_path)
        new_rel = rename_note(rel, title, tmp_path)
        assert parse_note((tmp_path / new_rel).read_text()).title == title

    def test_single_quoted_title_unquoted(self):
        assert parse_note("---\ntitle: 'it''s'\n---\n").title == "it's"


class TestSetFrontmatterFieldInPlace:
    SRC = "---\ntitle: Old\ndate: 2026-01-01\ntags:\n  - a\n---\nbody"

    def test_replaces_title_on_first_line(self):
        out = set_frontmatter_field(self.SRC, "title", "New")
        assert out == '---\ntitle: "New"\ndate: 2026-01-01\ntags:\n  - a\n---\nbody'

    def test_replaces_block_list_in_place(self):
        out = set_frontmatter_field(self.SRC, "tags", ["x", "y"])
        assert out == '---\ntitle: Old\ndate: 2026-01-01\ntags: ["x", "y"]\n---\nbody'

    def test_missing_key_appended_at_end(self):
        out = set_frontmatter_field(self.SRC, "status", "done")
        assert out == '---\ntitle: Old\ndate: 2026-01-01\ntags:\n  - a\nstatus: "done"\n---\nbody'


class TestParseFrontmatterMalformed:
    """#276: one malformed line must not turn block lists into empty strings."""

    def test_colon_in_title_keeps_block_lists(self):
        from alaya.vault import parse_frontmatter

        content = (
            "---\ntitle: Meeting: Q3 plan\ntags:\n  - work\n  - q3\n"
            "relations:\n  - {src: Alice, relation: manages, dst: Bob}\n---\nBody."
        )
        meta, body = parse_frontmatter(content)
        assert meta["title"] == "Meeting: Q3 plan"
        assert meta["tags"] == ["work", "q3"]
        assert meta["relations"] == [{"src": "Alice", "relation": "manages", "dst": "Bob"}]
        assert body == "Body."

    def test_unrepairable_yaml_still_collects_block_lists(self):
        import yaml

        from alaya.vault import parse_frontmatter

        fm = (
            'title: Meeting: Q3 plan\nbad:\n\tnested: x\ntags:\n  - work\n  - "q3"\nstatus: open\n'
            ' date: 2026-01-01\nrelations: [{"src": "A", "relation": "r", "dst": "B"}]\n'
        )
        with pytest.raises(yaml.YAMLError):  # the tab indent defeats the quoting repair
            yaml.safe_load(fm.replace("Meeting: Q3 plan", '"Meeting: Q3 plan"'))
        meta, _ = parse_frontmatter(f"---\n{fm}---\nBody.")
        assert meta["title"] == "Meeting: Q3 plan"
        assert meta["tags"] == ["work", "q3"]
        assert meta["status"] == "open"
        assert meta["date"] == "2026-01-01"  # stray indented key still read, as before
        assert meta["relations"] == [{"src": "A", "relation": "r", "dst": "B"}]

    def test_line_without_key_is_dropped(self):
        from alaya.vault import parse_frontmatter

        assert parse_frontmatter("---\n: bad yaml [\ntitle: T\n---\nBody.")[0] == {"title": "T"}


class TestSetFrontmatterFieldLineEndings:
    """#401: CRLF notes keep CRLF; a BOM stays in front of the opening fence."""

    def test_crlf_field_appended_with_crlf(self):
        src = "---\r\ntitle: Meeting: Q3 plan\r\ntags: [a]\r\n---\r\nbody\r\n"
        out = set_frontmatter_field(src, "status", "done")
        assert out == '---\r\ntitle: Meeting: Q3 plan\r\ntags: [a]\r\nstatus: "done"\r\n---\r\nbody\r\n'

    def test_crlf_field_replaced_in_place(self):
        out = set_frontmatter_field("---\r\nstatus: open\r\n---\r\nbody\r\n", "status", "done")
        assert out == '---\r\nstatus: "done"\r\n---\r\nbody\r\n'

    def test_crlf_without_frontmatter(self):
        out = set_frontmatter_field("body line\r\nmore\r\n", "status", "done")
        assert out == '---\r\nstatus: "done"\r\n---\r\n\r\nbody line\r\nmore\r\n'

    def test_crlf_empty_block(self):
        assert set_frontmatter_field("---\r\n---\r\nbody", "k", 1) == "---\r\nk: 1\r\n---\r\nbody"

    def test_bom_kept_and_frontmatter_found(self):
        out = set_frontmatter_field("\ufeff---\ntitle: T\n---\nbody", "status", "done")
        assert out == '\ufeff---\ntitle: T\nstatus: "done"\n---\nbody'

    def test_no_trailing_newline_after_close(self):
        assert set_frontmatter_field("---\ntitle: x\n---", "s", "d") == '---\ntitle: x\ns: "d"\n---'


class TestWikilinksOutsideCode:
    """#402: links in code spans and escaped links are text, not links."""

    def test_fenced_inline_and_escaped_skipped(self):
        from alaya.vault import extract_wikilinks
        text = (
            "real [[A]]\n```\n[[InFence]]\n```\n~~~md\n[[InTilde]]\n~~~\n"
            "inline `[[InCode]]` and ``a ` [[InDouble]]`` and \\[[Escaped]]\n"
        )
        assert extract_wikilinks(text) == ["A"]

    def test_escaped_backslash_keeps_link(self):
        from alaya.vault import extract_wikilinks
        assert extract_wikilinks("C:\\\\[[Real]]") == ["Real"]

    def test_unclosed_backtick_is_literal(self):
        from alaya.vault import extract_wikilinks
        assert extract_wikilinks("a ` stray [[Kept]]") == ["Kept"]

    def test_backtick_span_does_not_cross_paragraphs(self):
        from alaya.vault import extract_wikilinks
        assert extract_wikilinks("a ` one\n\n[[Kept]] two `") == ["Kept"]

    def test_unclosed_fence_runs_to_eof(self):
        from alaya.vault import extract_wikilinks
        assert extract_wikilinks("[[A]]\n```\n[[Hidden]]\n") == ["A"]

    def test_table_escaped_pipe_alias(self):
        from alaya.vault import extract_wikilinks, wikilink_prefix_pattern
        assert extract_wikilinks("| [[Target\\|alias]] | [[Other#H\\|b]] |") == ["Target", "Other"]
        assert wikilink_prefix_pattern("Target").search("| [[Target\\|alias]] |")

    def test_mask_code_keeps_offsets(self):
        from alaya.vault import mask_code
        text = "x `[[a]]`\n```\n[[b]]\n```\n\\[[c]]"
        masked = mask_code(text)
        assert len(masked) == len(text) and masked.count("\n") == text.count("\n")
        assert "[[" not in masked

    def test_sub_skips_code(self):
        from alaya.vault import sub_wikilinks, wikilink_prefix_pattern
        text = "[[Old]] and `[[Old]]`\n```\n[[Old|x]]\n```\n[[Old#H]]"
        out, n = sub_wikilinks(wikilink_prefix_pattern("Old"), lambda _m: "[[New", text)
        assert n == 2
        assert out == "[[New]] and `[[Old]]`\n```\n[[Old|x]]\n```\n[[New#H]]"
