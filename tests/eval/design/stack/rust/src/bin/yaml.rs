//! YAML frontmatter candidates for the port (#399): does each crate parse hand-written (often malformed)
//! frontmatter, what does it recover, can it edit one field without touching other bytes, and how fast is it.
//! Oracle: today's Python `set_frontmatter_field` / `parse_frontmatter` (`yaml_cases.py`).
//!
//!     cargo run --release --bin yaml  # reads $ALAYA_DESIGN_WORK/stack/yaml_cases.json
use serde::Deserialize;
use std::time::Instant;

#[derive(Deserialize)]
struct Case {
    name: String,
    src: String,
    meta: serde_json::Value,
    set_title: String,
    add_status: String,
}

/// The frontmatter block (between the fences), as Python `parse_frontmatter` slices it.
fn block(src: &str) -> Option<&str> {
    if !src.starts_with("---") {
        return None;
    }
    let end = src[3..].find("\n---")? + 3;
    Some(&src[3..end])
}

/// Byte-preserving line splicer: a port of `alaya.vault.set_frontmatter_field`, plus CRLF preservation.
/// `value_json` is already JSON-encoded (valid YAML flow), so `:` and `\n` cannot inject keys.
fn set_field(content: &str, key: &str, value_json: &str, keep_crlf: bool) -> String {
    let open_len = {
        let b = content.as_bytes();
        if !content.starts_with("---") {
            0
        } else {
            let mut i = 3;
            while i < b.len() && (b[i] == b' ' || b[i] == b'\t') {
                i += 1;
            }
            if content[i..].starts_with("\r\n") { i + 2 } else if content[i..].starts_with('\n') { i + 1 } else { 0 }
        }
    };
    let crlf = keep_crlf && content[..open_len].ends_with("\r\n");
    let nl = if crlf { "\r\n" } else { "\n" };
    let line = format!("{key}: {value_json}{nl}");
    if open_len == 0 {
        return format!("---\n{line}---\n\n{content}");
    }
    // closing fence: "\r?\n---[ \t]*" followed by "\r?\n" or end, searched from open_len - 1
    let start = open_len - 1;
    let close = (start..content.len()).filter(|&i| content.is_char_boundary(i)).find(|&i| {
        let rest = &content[i..];
        let after = if rest.starts_with("\r\n---") { 5 } else if rest.starts_with("\n---") { 4 } else { return false };
        let tail = rest[after..].trim_start_matches([' ', '\t']);
        tail.is_empty() || tail.starts_with('\n') || tail.starts_with("\r\n")
    });
    let Some(close) = close else { return format!("---\n{line}---\n\n{content}") };
    let fence = if crlf { &content[..open_len] } else { "---\n" };
    if close < open_len {
        return format!("{fence}{line}{}", &content[open_len..]);
    }
    let close_nl = if content[close..].starts_with("\r\n") { close + 1 } else { close };
    let fm = &content[open_len..close_nl + 1];
    let after = &content[close_nl + 1..];
    let (mut out, mut skipping, mut placed) = (String::from(fence), false, false);
    for existing in fm.split_inclusive('\n') {
        if existing.starts_with(&format!("{key}:")) {
            skipping = true;
            if !placed {
                out.push_str(&line);
                placed = true;
            }
            continue;
        }
        if skipping && (existing.starts_with(' ') || existing.starts_with('\t') || existing.starts_with('-')) {
            continue;
        }
        skipping = false;
        out.push_str(existing);
    }
    if !placed {
        out.push_str(&line);
    }
    out + after
}

fn without_key_lines(s: &str, keys: &[&str]) -> String {
    s.split_inclusive('\n').filter(|l| !keys.iter().any(|k| l.starts_with(&format!("{k}:")))).collect()
}

type Parser = (&'static str, fn(&str) -> Result<String, String>);

fn title_of_json(v: serde_json::Value) -> String {
    v.get("title").map(|t| t.as_str().map(str::to_owned).unwrap_or(t.to_string())).unwrap_or_default()
}

fn parsers() -> Vec<Parser> {
    vec![
        ("saphyr 0.5", |s| {
            use saphyr::{LoadableYamlNode, Yaml};
            let d = Yaml::load_from_str(s).map_err(|e| e.to_string())?;
            Ok(d.first().and_then(|y| y.as_mapping_get("title")).and_then(|t| t.as_str()).unwrap_or("").to_owned())
        }),
        ("yaml-rust2 0.13", |s| {
            let d = yaml_rust2::YamlLoader::load_from_str(s).map_err(|e| e.to_string())?;
            Ok(d.first().map(|y| y["title"].as_str().unwrap_or("").to_owned()).unwrap_or_default())
        }),
        ("serde_yaml_ng 0.10", |s| {
            let v: serde_json::Value = serde_yaml_ng::from_str(s).map_err(|e| e.to_string())?;
            Ok(title_of_json(v))
        }),
        ("serde_norway 0.9", |s| {
            let v: serde_json::Value = serde_norway::from_str(s).map_err(|e| e.to_string())?;
            Ok(title_of_json(v))
        }),
        ("yaml_serde 0.10", |s| {
            let v: serde_json::Value = yaml_serde::from_str(s).map_err(|e| e.to_string())?;
            Ok(title_of_json(v))
        }),
        ("serde-saphyr 3.2", |s| {
            let v: serde_json::Value = serde_saphyr::from_str(s).map_err(|e| e.to_string())?;
            Ok(title_of_json(v))
        }),
        ("yaml-edit 0.3 (strict)", |s| {
            use std::str::FromStr;
            let f = yaml_edit::YamlFile::from_str(s).map_err(|e| e.to_string())?;
            let t = f.document().and_then(|d| d.get("title")).map(|t| t.to_string()).unwrap_or_default();
            Ok(t.trim().to_owned())
        }),
        ("yaml-edit 0.3 (relaxed)", |s| {
            let (f, errs) = yaml_edit::YamlFile::from_str_relaxed(s);
            let t = f.document().and_then(|d| d.get("title")).map(|t| t.to_string()).unwrap_or_default();
            if errs.is_empty() { Ok(t.trim().to_owned()) } else { Ok(format!("{} [{} errors]", t.trim(), errs.len())) }
        }),
    ]
}

fn main() {
    let work = std::env::var("ALAYA_DESIGN_WORK").unwrap_or("/tmp/alaya-design".into());
    let cases: Vec<Case> =
        serde_json::from_str(&std::fs::read_to_string(format!("{work}/stack/yaml_cases.json")).unwrap()).unwrap();

    println!("## Parse: does the crate read the block, and is `title` what today's reader recovers?\n");
    print!("| case |");
    for (n, _) in parsers() {
        print!(" {n} |");
    }
    println!("\n|---|{}", "---|".repeat(parsers().len()));
    let mut ok_count = vec![0; parsers().len()];
    let mut title_ok = vec![0; parsers().len()];
    for c in &cases {
        let Some(b) = block(&c.src) else { continue };
        print!("| {} |", c.name);
        let want = c.meta.get("title").and_then(|t| t.as_str()).unwrap_or("");
        for (i, (_, p)) in parsers().iter().enumerate() {
            match p(b) {
                Ok(t) => {
                    ok_count[i] += 1;
                    let good = t.trim_matches('"') == want;
                    title_ok[i] += good as usize;
                    print!(" {} |", if good { "ok".to_owned() } else { format!("ok, title={:?}", t.chars().take(24).collect::<String>()) });
                }
                Err(e) => print!(" **err** ({}) |", e.chars().take(40).collect::<String>().replace('|', "/").replace('\n', " ")),
            }
        }
        println!();
    }
    print!("| **parsed / title matches** |");
    for i in 0..ok_count.len() {
        print!(" {} / {} |", ok_count[i], title_ok[i]);
    }
    println!();

    println!("\n## Edit one field: line splicer (Rust port) vs the Python oracle, and yaml-edit's lossless tree\n");
    println!("| case | splicer == oracle (set title / add status) | splicer, CRLF kept | yaml-edit round-trip exact | yaml-edit set title: other bytes intact |");
    println!("|---|---|---|---|---|");
    let (mut sp_ok, mut ye_rt, mut ye_ed, mut n_fm) = (0, 0, 0, 0);
    for c in &cases {
        let a = set_field(&c.src, "title", &serde_json::to_string(if c.name == "value_newline_inject" { "evil\ntags: [pwn]" } else { "New" }).unwrap(), false);
        let b = set_field(&c.src, "status", "\"done\"", false);
        let same = a == c.set_title && b == c.add_status;
        sp_ok += same as usize;
        let crlf = set_field(&c.src, "title", "\"New\"", true);
        let crlf_note = if c.src.contains("\r\n") { format!("{:?}", crlf.chars().take(30).collect::<String>()) } else { "–".into() };
        let (rt, ed) = match block(&c.src) {
            Some(b) => {
                n_fm += 1;
                let (f, _errs) = yaml_edit::YamlFile::from_str_relaxed(b);
                let rt = f.to_string() == b;
                let ed = match f.document() {
                    Some(d) => {
                        d.set("title", "New");
                        let after = f.to_string();
                        let ok = without_key_lines(&after, &["title"]) == without_key_lines(b, &["title"]) && after.contains("New");
                        if !ok || c.name.starts_with("malformed") {
                            eprintln!("yaml-edit {}: {:?} -> {:?}", c.name, b, after);
                        }
                        ok
                    }
                    None => false,
                };
                ye_rt += rt as usize;
                ye_ed += ed as usize;
                (rt.to_string(), ed.to_string())
            }
            None => ("no block".into(), "no block".into()),
        };
        println!("| {} | {} | {} | {} | {} |", c.name, same, crlf_note, rt, ed);
    }
    println!("| **total** | {sp_ok}/{} | | {ye_rt}/{n_fm} | {ye_ed}/{n_fm} |", cases.len());
    // adding a new key through yaml-edit: every original line must survive byte-for-byte
    println!("\n| case | yaml-edit set(\"status\") on the block: every original line intact, status reads back |\n|---|---|");
    let mut add_ok = 0;
    for c in &cases {
        let Some(b) = block(&c.src) else { continue };
        let (f, _) = yaml_edit::YamlFile::from_str_relaxed(b);
        let ok = match f.document() {
            Some(d) => {
                d.set("status", "done");
                let out = f.to_string();
                let kept = b.split_inclusive('\n').all(|l| out.contains(l.trim_end_matches('\n')));
                let pre = out.starts_with(b.trim_end_matches('\n'));
                let added = out.contains("status: done");
                if !(kept && added) {
                    eprintln!("yaml-edit add {}: {:?} -> {:?}", c.name, b, out);
                }
                format!("{} (original is a prefix: {pre})", kept && added)
            }
            None => "no document".into(),
        };
        add_ok += ok.starts_with("true") as usize;
        println!("| {} | {ok} |", c.name);
    }
    println!("| **total** | {add_ok} |");
    // hostile values through yaml-edit's setter: must stay one scalar (no key injection)
    for v in ["Meeting: Q3 plan", "evil\ntags: [pwn]", "# not a comment", "[[Note#H|alias]]", "- dash", "'quote"] {
        let (f, _) = yaml_edit::YamlFile::from_str_relaxed("title: T\ndate: 2026-01-01\n");
        f.document().unwrap().set("title", v);
        let out = f.to_string();
        use saphyr::{LoadableYamlNode, Yaml};
        let back = Yaml::load_from_str(&out).ok().and_then(|d| d.first().and_then(|y| y.as_mapping_get("title")).and_then(|t| t.as_str()).map(str::to_owned));
        println!("\nyaml-edit set title={v:?} -> {out:?}; reads back equal: {}", back.as_deref() == Some(v));
    }

    println!("\n## Speed: parse one typical frontmatter block (plain, block tags, obsidian props), µs\n");
    let mix: Vec<&str> = cases.iter().filter(|c| ["plain", "block_tags", "obsidian_props", "flow_tags_nested"].contains(&c.name.as_str()))
        .filter_map(|c| block(&c.src)).collect();
    println!("| crate | µs per block |\n|---|---|");
    for (n, p) in parsers() {
        let reps = 20_000;
        let t = Instant::now();
        for i in 0..reps {
            let _ = std::hint::black_box(p(mix[i % mix.len()]));
        }
        println!("| {n} | {:.2} |", t.elapsed().as_secs_f64() * 1e6 / reps as f64);
    }
    let t = Instant::now();
    for i in 0..200_000 {
        std::hint::black_box(set_field(&cases[i % cases.len()].src, "title", "\"New\"", true));
    }
    println!("| line splicer (edit, not parse) | {:.2} |", t.elapsed().as_secs_f64() * 1e6 / 200_000.0);
}
