"""AGENTS.md section 3 checklist, black-box, on both the zk and Obsidian fixtures."""
import re

import pytest

from tests.conformance.conftest import CRLF, MALFORMED, MALFORMED_FM, NO_FM_RULE, confirmed, is_error

pytestmark = pytest.mark.parity


def raw(srv, rel: str) -> bytes:
    return (srv.vault / rel).read_bytes()


# --- 1. malformed hand-written frontmatter, no-frontmatter notes with mid-body '---' ---------

def test_malformed_frontmatter_survives_append(srv):
    assert not is_error(out := srv.call("append_to_note", path="conf/malformed-append.md", text="zqappended")), out
    text = raw(srv, "conf/malformed-append.md").decode()
    assert text.startswith(MALFORMED_FM), "frontmatter block changed"
    assert MALFORMED[len(MALFORMED_FM):].rstrip("\n") in text and "zqappended" in text


def test_malformed_frontmatter_survives_tag_update(srv):
    out = srv.call("update_tags", path="conf/malformed-tags.md", add=["zqnewtag"], remove=[])
    assert not is_error(out), out
    text = raw(srv, "conf/malformed-tags.md").decode()
    for line in MALFORMED_FM.splitlines():
        assert line in text.splitlines(), f"frontmatter line lost or rewritten: {line!r}"
    assert "zqnewtag" in text


def test_malformed_frontmatter_survives_replace_section(srv):
    out = confirmed(srv, "replace_section", path="conf/malformed-replace.md", section="Notes", new_content="zqreplaced")
    assert not is_error(out), out
    text = raw(srv, "conf/malformed-replace.md").decode()
    assert text.startswith(MALFORMED_FM) and "zqreplaced" in text and "Nothing yet." not in text
    assert "## Agenda\nDiscuss the plan." in text


def test_malformed_frontmatter_is_readable(srv):
    out = srv.call("get_note", path="conf/malformed-read.md")
    assert not is_error(out), out
    assert "Discuss the plan." in out


def test_no_frontmatter_note_with_mid_body_rule_reads_whole_body(srv):
    out = srv.call("get_note", path="conf/rule-read.md")
    assert not is_error(out), out
    assert "Intro paragraph before the rule." in out and "After the rule zqrulemarker" in out


def test_no_frontmatter_note_with_mid_body_rule_survives_append(srv):
    assert not is_error(srv.call("append_to_note", path="conf/rule-append.md", text="zqappended"))
    text = raw(srv, "conf/rule-append.md").decode()
    assert text.startswith(NO_FM_RULE.rstrip("\n")) and "zqappended" in text


def test_no_frontmatter_note_with_mid_body_rule_survives_tag_update(srv):
    assert not is_error(srv.call("update_tags", path="conf/rule-tags.md", add=["zqruletag"], remove=[]))
    text = raw(srv, "conf/rule-tags.md").decode()
    assert NO_FM_RULE.rstrip("\n") in text, "body around the --- rule was changed"
    assert "zqruletag" in text


# --- CRLF line endings are kept on edit ----------------------------------------------------------

def _crlf_only(data: bytes) -> bool:
    return data.count(b"\n") == data.count(b"\r\n")


def test_crlf_kept_on_append(srv):
    assert not is_error(srv.call("append_to_note", path="conf/crlf-append.md", text="added line"))
    data = raw(srv, "conf/crlf-append.md")
    assert data.startswith(CRLF.rstrip("\r\n").encode()) and b"added line" in data
    assert _crlf_only(data), "bare LF line endings written into a CRLF note"


def test_crlf_kept_on_replace_section(srv):
    out = confirmed(srv, "replace_section", path="conf/crlf-replace.md", section="Log", new_content="new one\nnew two")
    assert not is_error(out), out
    data = raw(srv, "conf/crlf-replace.md")
    assert b"new one" in data and b"keep me" in data and b"first line" not in data
    assert _crlf_only(data), "bare LF line endings written into a CRLF note"


# --- 2. Obsidian syntax: tags, link forms, stem collisions ---------------------------------------

def test_block_and_flow_yaml_tags(srv):
    out = srv.call("list_notes", tag="zqshared")
    assert "conf/tags-block.md" in out and "conf/tags-flow.md" in out
    tags = srv.call("get_tags")
    assert "zqblock" in tags and "zqflow" in tags


def test_heading_and_alias_links_are_backlinks(srv):
    out = srv.call("get_backlinks", path="conf/target.md")
    assert "conf/link-heading.md" in out, "[[target#Heading]] not seen as a link"
    assert "conf/link-alias.md" in out, "[[target|alias]] not seen as a link"


def test_folder_heading_alias_link(srv):
    assert "conf/link-folder.md" in srv.call("get_backlinks", path="conf/sub/deep-target.md")
    assert "conf/sub/deep-target.md" in srv.call("get_links", path="conf/link-folder.md")


def test_stem_collision_resolves_explicit_path(srv):
    assert "conf/link-dup.md" in srv.call("get_backlinks", path="conf/coll/deeper/dup.md")
    assert "conf/link-dup.md" not in srv.call("get_backlinks", path="conf/coll/dup.md")


# --- 3. hostile and boundary inputs --------------------------------------------------------------

@pytest.mark.parametrize("path", [".git/config", "conf/plain.txt", "../outside.md", "/etc/passwd",
                                  "conf/../../outside.md"])
def test_hostile_paths_are_refused(srv, path):
    assert is_error(srv.call("get_note", path=path))
    assert is_error(srv.call("append_to_note", path=path, text="pwned"))


def test_hostile_path_writes_change_nothing(srv):
    before = raw(srv, ".git/config")
    srv.call("append_to_note", path=".git/config", text="pwned")
    srv.call("update_tags", path=".git/config", add=["x"], remove=[])
    assert raw(srv, ".git/config") == before
    assert not (srv.vault.parent / "outside.md").exists()


def test_dot_slash_spelling_is_the_same_note(srv):
    dotted = srv.call("get_note", path="./conf/sub/dot-path.md")
    assert not is_error(dotted) and "Reached by a ./ spelling." in dotted
    assert not is_error(srv.call("append_to_note", path="./conf/sub/dot-path.md", text="zqdotappend"))
    assert b"zqdotappend" in raw(srv, "conf/sub/dot-path.md")
    assert sorted(p.name for p in (srv.vault / "conf" / "sub").glob("*.md")) == ["deep-target.md", "dot-path.md"]


def _created_path(out: str) -> str:
    m = re.search(r"[\w./ -]+\.md", out)
    assert m, out
    return m.group(0)


def test_punctuation_only_title(srv):
    before = set(srv.vault.rglob("*.md"))
    out = srv.call("create_note", title="???", directory="conf/hostile", tags=[])
    if is_error(out):
        assert set(srv.vault.rglob("*.md")) == before
    else:  # a server may also accept it under a fallback name
        new = set(srv.vault.rglob("*.md")) - before
        assert len(new) == 1 and all(p.is_relative_to(srv.vault / "conf") for p in new)


def test_300_char_title_gets_a_capped_filename(srv):
    title = "long title " * 28  # ~300 chars
    out = srv.call("create_note", title=title[:300], directory="conf/hostile", tags=[])
    assert not is_error(out), out
    rel = _created_path(out)
    assert (srv.vault / rel).is_file()
    assert len((srv.vault / rel).stem) <= 80


@pytest.mark.parametrize("title", ["Meeting: Q4 plan", "line one\nline two", "key: value\nother: x"])
def test_titles_with_colon_or_newline_round_trip(srv, title):
    out = srv.call("create_note", title=title, directory="conf/hostile", tags=[], body="zqhostilebody")
    if is_error(out):  # rejecting a newline title is fine; corrupting the note is not
        assert "\n" in title, out
        return
    rel = _created_path(out)
    note = srv.call("get_note", path=rel)
    assert not is_error(note) and "zqhostilebody" in note
    text = (srv.vault / rel).read_text()
    fm = text.split("---", 2)[1] if text.startswith("---") else ""
    assert "other: x" not in fm.splitlines(), "newline in a title injected a frontmatter key"


@pytest.mark.parametrize("tag", ["a:b", "two\nlines", "x: y"])
def test_tag_values_with_colon_or_newline_do_not_corrupt_frontmatter(srv, tag):
    rel = "conf/tag-hostile.md"
    before = raw(srv, rel)
    out = srv.call("update_tags", path=rel, add=[tag], remove=[])
    if is_error(out):
        assert raw(srv, rel) == before
    else:
        lines = raw(srv, rel).decode().splitlines()
        assert "title: tag-hostile" in lines and "lines" not in lines and "x: y" not in lines
        assert "Hostile tag body." in srv.call("get_note", path=rel)
        srv.call("update_tags", path=rel, add=[], remove=[tag])
