//! Markdown parser candidates (#399): headings (sections) and wikilinks in zk and Obsidian forms, code-aware.
//! Reports what each parser extracts from one adversarial note, then parse speed on a ~6 KB note.
//!
//!     cargo run --release --bin md
use std::time::Instant;

const NOTE: &str = "---\ntitle: Meeting: Q3 plan\n---\n# Top\n\nSee [[Note]], [[Note#Heading]], [[Note|alias]] and \
[[folder/Target#Sec|alias]].\nEmbed: ![[diagram.png]]. Escaped: \\[[not a link]].\n\n## Section two\n\n```python\n\
x = \"[[in code block]]\"\n# not a heading\n```\n\nInline `[[in inline code]]` here.\n\n---\n\nAfter a rule [[Final]].\n\
\n### Third ###\n\nSetext heading\n--------------\n";

fn regex_links(s: &str) -> Vec<String> {
    // alaya.vault.WIKILINK_RE: \[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]
    let mut out = vec![];
    let b = s.as_bytes();
    let mut i = 0;
    while let Some(p) = s[i..].find("[[") {
        let st = i + p + 2;
        if let Some(e) = s[st..].find("]]") {
            let inner = &s[st..st + e];
            let tgt = inner.split(['|', '#']).next().unwrap_or("");
            if !tgt.is_empty() && !inner.contains(']') {
                out.push(tgt.trim().to_owned());
            }
            i = st + e + 2;
        } else {
            break;
        }
        let _ = b;
    }
    out
}

fn pulldown(s: &str) -> (Vec<String>, Vec<(u8, String)>) {
    use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};
    let opts = Options::ENABLE_WIKILINKS | Options::ENABLE_YAML_STYLE_METADATA_BLOCKS | Options::ENABLE_HEADING_ATTRIBUTES;
    let (mut links, mut heads) = (vec![], vec![]);
    let mut cur: Option<(u8, String)> = None;
    for ev in Parser::new_ext(s, opts) {
        match ev {
            Event::Start(Tag::Link { link_type: pulldown_cmark::LinkType::WikiLink { .. }, dest_url, .. }) => links.push(dest_url.to_string()),
            Event::Start(Tag::Image { link_type: pulldown_cmark::LinkType::WikiLink { .. }, dest_url, .. }) => links.push(format!("!{dest_url}")),
            Event::Start(Tag::Heading { level, .. }) => cur = Some((level as u8 + 1 - HeadingLevel::H1 as u8, String::new())),
            Event::Text(t) if cur.is_some() => cur.as_mut().unwrap().1.push_str(&t),
            Event::End(TagEnd::Heading(_)) => heads.push(cur.take().unwrap()),
            _ => {}
        }
    }
    (links, heads)
}

fn comrak_parse(s: &str) -> (Vec<String>, Vec<(u8, String)>) {
    use comrak::nodes::NodeValue;
    let arena = comrak::Arena::new();
    let mut o = comrak::Options::default();
    o.extension.wikilinks_title_after_pipe = true;
    o.extension.front_matter_delimiter = Some("---".into());
    let root = comrak::parse_document(&arena, s, &o);
    let (mut links, mut heads) = (vec![], vec![]);
    for n in root.descendants() {
        match &n.data.borrow().value {
            NodeValue::WikiLink(w) => links.push(w.url.clone()),
            NodeValue::Heading(h) => {
                let text: String = n.descendants().filter_map(|c| match &c.data.borrow().value {
                    NodeValue::Text(t) => Some(t.to_string()),
                    _ => None,
                }).collect();
                heads.push((h.level, text));
            }
            _ => {}
        }
    }
    (links, heads)
}

fn markdown_rs(s: &str) -> (Vec<String>, Vec<(u8, String)>) {
    let mut o = markdown::ParseOptions::gfm();
    o.constructs.frontmatter = true;
    let ast = markdown::to_mdast(s, &o).unwrap();
    let mut heads = vec![];
    fn walk(n: &markdown::mdast::Node, heads: &mut Vec<(u8, String)>) {
        if let markdown::mdast::Node::Heading(h) = n {
            heads.push((h.depth, n.to_string()));
        }
        for c in n.children().into_iter().flatten() {
            walk(c, heads);
        }
    }
    walk(&ast, &mut heads);
    (vec!["(no wikilink construct)".into()], heads)
}

fn main() {
    println!("| parser | wikilinks extracted | headings (level, text) |\n|---|---|---|");
    println!("| alaya WIKILINK_RE (today) | {:?} | (line scanner, fence-aware) |", regex_links(NOTE));
    for (name, f) in [("pulldown-cmark 0.13", pulldown as fn(&str) -> _), ("comrak 1.4", comrak_parse), ("markdown-rs 1.0", markdown_rs)] {
        let (l, h) = f(NOTE);
        println!("| {name} | {l:?} | {h:?} |");
    }
    let big: String = std::iter::repeat(NOTE).take(8).collect::<Vec<_>>().join("\n");
    println!("\n| parser | µs per {:.1} KB note |\n|---|---|", big.len() as f64 / 1024.0);
    for (name, f) in [("regex scan", (|s: &str| (regex_links(s), vec![])) as fn(&str) -> (Vec<String>, Vec<(u8, String)>)),
                      ("pulldown-cmark", pulldown), ("comrak", comrak_parse), ("markdown-rs", markdown_rs)] {
        let reps = 2000;
        let t = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(f(&big));
        }
        println!("| {name} | {:.1} |", t.elapsed().as_secs_f64() * 1e6 / reps as f64);
    }
}
