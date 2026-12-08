//! Guard: CI never reads `rust-toolchain.toml`'s `components` list (#2637).
//!
//! `rust-toolchain.toml` lists `rust-analyzer`, `clippy` and `rustfmt`, so a fresh
//! checkout gets find-references in agent sessions. Honoured, that list makes a CI job
//! download components it never uses, and a job that leaves the channel to the file gets
//! whatever the file says, not what the job needs (`public-api` needs a dated nightly for
//! rustdoc JSON; the file says `stable`, #3238). CI is
//! immune only because every job that touches the Rust toolchain names its channel in
//! `RUSTUP_TOOLCHAIN` (workflow- or job-level), and an explicit `RUSTUP_TOOLCHAIN` makes
//! rustup ignore the file entirely, components included. Measured with rustup 1.29.1: a
//! toolchain file naming a component that does not exist runs `cargo --version` cleanly
//! with `RUSTUP_TOOLCHAIN=nightly` set, and triggers a download without it.
//!
//! So this test fails if a workflow job runs cargo / rustc / rustup, a script that does,
//! or an action that does (`rust-cache`, `audit-check`) without `RUSTUP_TOOLCHAIN` in
//! scope. A new action that shells out to cargo needs adding to `USES_MARKERS`.
//!
//! Set is not enough: every channel a workflow names, and the file's `channel`, must be
//! the same one, `ci.yml`'s workflow-level value (#3244 review rows 4 and r2-1), so no
//! workflow's numbers come from a toolchain the build does not use.

use serde_json::Value;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Does this step reach the Rust toolchain (and so, without an override, the file)?
fn step_uses_toolchain(step: &Value) -> bool {
    const RUN_MARKERS: [&str; 6] = [
        "cargo ",
        "rustc ",
        "rustup ",
        "tools/preflight.sh",
        "tools/update-public-api.sh",
        "tools/nightly-mutants.sh",
    ];
    // Actions that call cargo / rustc themselves: `audit-check` runs `cargo install
    // cargo-audit` and `cargo audit`, `rust-cache` runs `rustc -vV` for its key.
    const USES_MARKERS: [&str; 2] = ["Swatinem/rust-cache", "rustsec/audit-check"];
    let run = step["run"].as_str().unwrap_or("");
    let uses = step["uses"].as_str().unwrap_or("");
    RUN_MARKERS.iter().any(|m| run.contains(m)) || USES_MARKERS.iter().any(|m| uses.contains(m))
}

fn sets_toolchain(env: &Value) -> bool {
    env.get("RUSTUP_TOOLCHAIN").is_some()
}

/// Every `.github/workflows/*.yml`, parsed, with its file name.
fn workflows() -> Vec<(String, Value)> {
    let dir = root().join(".github/workflows/");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("read .github/workflows") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("yml") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(&path).expect("read workflow");
        let yml: Value = serde_saphyr::from_str(&text)
            .unwrap_or_else(|e| panic!("{name} does not parse as YAML: {e}"));
        out.push((name, yml));
    }
    out
}

#[test]
fn every_toolchain_job_overrides_rust_toolchain_toml() {
    let mut checked = Vec::new();
    let mut missing = Vec::new();
    for (name, yml) in workflows() {
        let workflow_level = sets_toolchain(&yml["env"]);
        let jobs =
            yml["jobs"].as_object().unwrap_or_else(|| panic!("{name} has no `jobs:` mapping"));
        for (job, body) in jobs {
            let steps = body["steps"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            if !steps.iter().any(step_uses_toolchain) {
                continue;
            }
            checked.push(format!("{name}:{job}"));
            if !workflow_level && !sets_toolchain(&body["env"]) {
                missing.push(format!("{name}:{job}"));
            }
        }
    }
    // Non-vacuous: the detector must actually see the cargo jobs (ci.yml alone has a
    // dozen). A marker list that matched nothing would pass the check below trivially.
    assert!(
        checked.iter().any(|j| j == "ci.yml:check") && checked.len() >= 10,
        "the toolchain-step detector found too few jobs to be trusted: {checked:?}"
    );
    assert!(
        missing.is_empty(),
        "these jobs reach the Rust toolchain without `RUSTUP_TOOLCHAIN`, so rustup would \
         honour rust-toolchain.toml: its channel instead of the job's, and its `components` \
         list, which the job never uses: {missing:?}"
    );
}

/// The literal channels a `run:` script names: `RUSTUP_TOOLCHAIN=<x>` (an export to
/// `$GITHUB_ENV`, an `export`, or an inline env; `<x>` bare or in one pair of quotes),
/// `cargo +<x>` and `rustup run <x>`. A computed value (`$toolchain`, `${…}`) is not a
/// literal and is skipped: it cannot be checked statically.
fn literal_channels_in_run(run: &str) -> Vec<String> {
    let mut out = Vec::new();
    for marker in ["RUSTUP_TOOLCHAIN=", "cargo +", "rustup run "] {
        for (at, _) in run.match_indices(marker) {
            let rest = &run[at + marker.len()..];
            // `'\x22'` is the double-quote char. Written bare, it would throw off the
            // string-literal scanner in `tests/slow_test_path_filter.rs` (it pairs every one).
            let rest = rest.strip_prefix(['\x22', '\'']).unwrap_or(rest);
            let value: String =
                rest.chars().take_while(|c| !c.is_whitespace() && !"\"'`;)".contains(*c)).collect();
            if !value.is_empty() && !value.starts_with('$') {
                out.push(value);
            }
        }
    }
    out
}

/// The one channel: `ci.yml`'s workflow-level `RUSTUP_TOOLCHAIN`. Every `RUSTUP_TOOLCHAIN`
/// at workflow, job or step level, every literal channel in a `run:` script, and
/// `rust-toolchain.toml`'s `channel` must equal it. `public-api`'s dated nightly is
/// exported as `RUSTUP_TOOLCHAIN=$toolchain`, a computed value read from
/// `tools/update-public-api.sh`, so it is skipped; that one site is what this check
/// cannot see.
#[test]
fn every_channel_declaration_names_ci_s_channel() {
    let all = workflows();
    let ci = &all.iter().find(|(n, _)| n == "ci.yml").expect("ci.yml exists").1;
    let channel = ci["env"]["RUSTUP_TOOLCHAIN"]
        .as_str()
        .expect("ci.yml sets a workflow-level RUSTUP_TOOLCHAIN");

    let mut seen = Vec::new();
    let mut wrong = Vec::new();
    let mut note = |site: String, value: &Value| {
        let v = value.as_str().unwrap_or("<not a string>").to_string();
        if v != channel {
            wrong.push(format!("{site} = {v}"));
        }
        seen.push(site);
    };
    for (name, yml) in &all {
        if let Some(v) = yml["env"].get("RUSTUP_TOOLCHAIN") {
            note(name.clone(), v);
        }
        for (job, body) in yml["jobs"].as_object().into_iter().flatten() {
            if let Some(v) = body["env"].get("RUSTUP_TOOLCHAIN") {
                note(format!("{name}:{job}"), v);
            }
            for (i, step) in body["steps"].as_array().into_iter().flatten().enumerate() {
                if let Some(v) = step["env"].get("RUSTUP_TOOLCHAIN") {
                    note(format!("{name}:{job}:step {i} env"), v);
                }
                for c in literal_channels_in_run(step["run"].as_str().unwrap_or("")) {
                    note(format!("{name}:{job}:step {i} run"), &Value::from(c));
                }
            }
        }
    }
    let toml = std::fs::read_to_string(root().join("rust-toolchain.toml"))
        .expect("read rust-toolchain.toml");
    let file_channel = toml
        .lines()
        .find_map(|l| l.trim_start().strip_prefix("channel"))
        // `'\x22'`: the double quote, spelled so; see `literal_channels_in_run`.
        .and_then(|rest| rest.split('\x22').nth(1))
        .expect("rust-toolchain.toml has a quoted `channel`");
    note("rust-toolchain.toml".into(), &Value::from(file_channel));

    // Non-vacuous: the sites that moved in #3238 are all seen.
    for site in ["slow-tests.yml", "golden-fits.yml", "peak-memory.yml", "rust-toolchain.toml"] {
        assert!(seen.iter().any(|s| s == site), "{site} was not checked: {seen:?}");
    }
    assert!(
        wrong.is_empty(),
        "these name a different channel from ci.yml's `{channel}`, so their numbers come \
         from a toolchain the build does not use: {wrong:?}"
    );
}

#[test]
fn literal_channels_in_run_reads_literals_and_skips_computed_values() {
    // The positive side: each spelling the channel check relies on is read.
    assert_eq!(
        literal_channels_in_run("echo \"RUSTUP_TOOLCHAIN=nightly\" >> \"$GITHUB_ENV\""),
        ["nightly"]
    );
    assert_eq!(literal_channels_in_run("RUSTUP_TOOLCHAIN=beta cargo test"), ["beta"]);
    assert_eq!(literal_channels_in_run("cargo +nightly-2026-05-29 doc"), ["nightly-2026-05-29"]);
    assert_eq!(
        literal_channels_in_run("export RUSTUP_TOOLCHAIN=\"nightly\"; cargo b"),
        ["nightly"]
    );
    assert_eq!(literal_channels_in_run("RUSTUP_TOOLCHAIN='beta' cargo build"), ["beta"]);
    assert_eq!(literal_channels_in_run("rustup run nightly cargo build"), ["nightly"]);
    // The negative side: `public-api`'s computed export, and scripts naming no channel.
    assert!(literal_channels_in_run("echo \"RUSTUP_TOOLCHAIN=$toolchain\" >> \"$GITHUB_ENV\"")
        .is_empty());
    assert!(literal_channels_in_run("echo \"RUSTUP_TOOLCHAIN=${t}\"").is_empty());
    assert!(literal_channels_in_run("RUSTUP_TOOLCHAIN=\"$toolchain\" cargo doc").is_empty());
    assert!(literal_channels_in_run("cargo test --workspace").is_empty());
}

#[test]
fn the_detector_sees_a_job_without_the_override() {
    // The negative side of the check above: a job that runs cargo and sets no
    // `RUSTUP_TOOLCHAIN` is detected, and the override is what clears it.
    let bare: Value = serde_saphyr::from_str("steps:\n  - run: cargo test\n").unwrap();
    let steps = bare["steps"].as_array().unwrap();
    assert!(steps.iter().any(step_uses_toolchain));
    assert!(!sets_toolchain(&bare["env"]));
    let pinned: Value = serde_saphyr::from_str("env:\n  RUSTUP_TOOLCHAIN: nightly\n").unwrap();
    assert!(sets_toolchain(&pinned["env"]));
    let audit: Value =
        serde_saphyr::from_str("steps:\n  - uses: rustsec/audit-check@v2.0.0\n").unwrap();
    assert!(audit["steps"].as_array().unwrap().iter().any(step_uses_toolchain));
    let quiet: Value = serde_saphyr::from_str("steps:\n  - run: quarto render docs\n").unwrap();
    assert!(!quiet["steps"].as_array().unwrap().iter().any(step_uses_toolchain));
}

#[test]
fn rust_toolchain_toml_installs_rust_analyzer() {
    let text = std::fs::read_to_string(root().join("rust-toolchain.toml"))
        .expect("read rust-toolchain.toml");
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("components"))
        .expect("rust-toolchain.toml has a `components` list");
    for c in ["rust-analyzer", "clippy", "rustfmt"] {
        assert!(line.contains(&format!("\"{c}\"")), "`components` lacks {c}: {line}");
    }
}
