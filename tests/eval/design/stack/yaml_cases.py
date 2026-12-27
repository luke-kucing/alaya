"""Frontmatter cases + oracle outputs for the Rust YAML/Markdown bench (#399, not a CI eval).

Each case is a hand-written note (the AGENTS.md checklist plus real Obsidian/zk shapes). The oracle is today's
``alaya.vault.set_frontmatter_field`` (replace ``title``, add ``status``) and ``parse_frontmatter`` (what a reader
must recover). Writes ``$WORK/stack/yaml_cases.json`` for ``rust/src/bin/yaml.rs``.

    python -m tests.eval.design.stack.yaml_cases
"""
from __future__ import annotations

import json

from alaya.vault import parse_frontmatter, set_frontmatter_field
from tests.eval.design.common import WORK

CASES = {
    "plain": "---\ntitle: My Note\ndate: 2026-01-01\ntags: [a, b]\n---\nBody.\n",
    "malformed_colon": "---\ntitle: Meeting: Q3 plan\ndate: 2026-01-01\ntags: [work]\n---\nNotes.\n",
    "malformed_colon_only_key": "---\ntitle: Meeting: Q3 plan\n---\nNotes.\n",
    "block_tags": "---\ntitle: T\ntags:\n  - project\n  - python\n---\nBody\n",
    "flow_tags_nested": "---\ntitle: T\nrelations:\n  - {target: \"[[B]]\", type: supports}\naliases: [x, \"y: z\"]\n---\nb\n",
    "comments": "---\n# hand note\ntitle: T # trailing\ndate: 2026-01-01\n---\nb\n",
    "crlf": "---\r\ntitle: T\r\ndate: 2026-01-01\r\n---\r\nBody\r\n",
    "duplicate_keys": "---\ntitle: A\ntitle: B\ndate: 2026-01-01\n---\nb\n",
    "no_trailing_newline": "---\ntitle: T\n---",
    "block_scalar": "---\ntitle: T\nsummary: |\n  line one\n  line two: with colon\ndate: 2026-01-01\n---\nb\n",
    "unicode_quotes": "---\ntitle: \"Café: “quoted” 🚀\"\nsource: 'it''s'\n---\nb\n",
    "tab_after_colon": "---\ntitle:\tTabbed\ndate: 2026-01-01\n---\nb\n",
    "empty_frontmatter": "---\n---\nBody\n",
    "unclosed": "---\ntitle: T\nBody without a closing fence\n",
    "no_frontmatter_hr": "# Heading\n\ntext\n\n---\n\nmore text: with colon\n",
    "obsidian_props": "---\naliases:\n  - Alt\ncssclasses: wide\npublish: true\ncreated: 2026-01-01T10:00\n---\n[[Target#Heading|alias]]\n",
    "value_newline_inject": "---\ntitle: T\n---\nb\n",
    "long_title": "---\ntitle: " + "x" * 300 + "\n---\nb\n",
    "indented_key": "---\ntitle: T\n  stray: indented\ndate: 2026-01-01\n---\nb\n",
}
EDITS = {"value_newline_inject": "evil\ntags: [pwn]"}


def main() -> int:
    out = []
    for name, src in CASES.items():
        meta, body = parse_frontmatter(src)
        out.append({"name": name, "src": src, "meta": json.loads(json.dumps(meta, default=str)), "body": body,
                    "set_title": set_frontmatter_field(src, "title", EDITS.get(name, "New")),
                    "add_status": set_frontmatter_field(src, "status", "done")})
    (WORK / "stack").mkdir(parents=True, exist_ok=True)
    (WORK / "stack" / "yaml_cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"{len(out)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
