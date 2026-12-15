//! Guard: a `release-*` branch gets the same PR gates as `main` (#3616).
//!
//! A fix for a release goes into `release-X.Y.Z` by PR. If a workflow's `branches:`
//! filter names `main` alone, that PR shows no check at all, and the
//! `release-protection` ruleset's required checks never report — or, worse, the ruleset
//! is missing and the PR merges ungated. Each workflow below must therefore trigger on
//! `release-*` for the same events it triggers on `main`. `docs.yml` builds there too,
//! but only `main` may deploy the public site.

use serde_json::Value;
use std::path::PathBuf;

const RELEASE: &str = "release-*";

fn workflow(name: &str) -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(".github/workflows/{name}"));
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    serde_saphyr::from_str(&text).unwrap_or_else(|e| panic!("{name} parses as YAML: {e}"))
}

fn branches<'a>(yml: &'a Value, file: &str, event: &str) -> Vec<&'a str> {
    yml["on"][event]["branches"]
        .as_array()
        .unwrap_or_else(|| panic!("{file}: `on.{event}.branches` is not a list"))
        .iter()
        .map(|b| b.as_str().expect("branch filter is a string"))
        .collect()
}

#[test]
fn every_main_gate_also_triggers_on_release_branches() {
    for (file, events) in [
        ("ci.yml", &["push", "pull_request"][..]),
        ("changelog.yml", &["pull_request"][..]),
        ("cli-platforms.yml", &["pull_request"][..]),
        ("docs.yml", &["push"][..]),
    ] {
        let yml = workflow(file);
        for event in events {
            let b = branches(&yml, file, event);
            assert!(b.contains(&"main"), "{file}: `on.{event}` lost `main`: {b:?}");
            assert!(b.contains(&RELEASE), "{file}: `on.{event}` lost `{RELEASE}`: {b:?} (#3616)");
        }
    }
}

/// The site is `main`'s. A release-branch push renders it but must not publish it,
/// and must not cancel a `main` deploy in flight through a shared concurrency group.
#[test]
fn docs_deploy_only_from_main() {
    let yml = workflow("docs.yml");
    let steps = yml["jobs"]["build-and-deploy"]["steps"].as_array().expect("docs.yml steps");
    let deploys: Vec<&Value> = steps
        .iter()
        .filter(|s| s["uses"].as_str().is_some_and(|u| u.starts_with("peaceiris/actions-gh-pages")))
        .collect();
    assert_eq!(deploys.len(), 1, "docs.yml: expected one deploy step");
    assert_eq!(
        deploys[0]["if"].as_str(),
        Some("github.ref == 'refs/heads/main'"),
        "docs.yml: the deploy step must be gated to `main` (#3616)"
    );
    // The render step stays ungated: it is what a release-branch push is for.
    let render = steps
        .iter()
        .find(|s| s["run"].as_str() == Some("quarto render docs"))
        .expect("docs.yml renders the site");
    assert!(render.get("if").is_none(), "docs.yml: the render step must run on every branch");
    let group = yml["concurrency"]["group"].as_str().expect("docs.yml concurrency group");
    assert!(
        group.contains("github.ref"),
        "docs.yml: concurrency group `{group}` is shared across branches"
    );
}
