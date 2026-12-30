//! Structural guard for #3565: every public `src/api` entry point that starts from a fit
//! integrates at the fit's ODE settings, through the one function that maps them.
//!
//! Since #2960 the tolerance a fit ran at depends on its data, so a run from the fit (its
//! uncertainty draws, its EBEs) must re-arm the fit's record, `FitResult::scoring_settings`.
//! Forgetting it fails silently: the run integrates at the model file's tolerance, which on
//! small-unit data is not the fit's (IPRED up to 48 % off in `tests/ode_abstol_data_scale.rs`).
//! The type system cannot see this, so this test does.
//!
//! In scope is every `pub fn` of ferx-core's and ferx-tools' production source whose parameters
//! name `FitResult`, `SuppliedEtas` or `AdaptiveInputs`. Each must be classified in
//! [`CLASSIFIED`]: it arms (its body calls `arm_fit_ode_settings(`), it reaches a function that
//! arms or that re-scores the fit (`with_scoring_record(`, the post-hoc steps' resolver, which
//! takes the record's ODE settings too) through a named chain of calls, or it integrates
//! nothing. A new entry point fails here until it is classified. If it integrates, the fix is a
//! call to `arm_fit_ode_settings`, not an `Inert` entry.

use std::path::{Path, PathBuf};

/// The one function that arms a fit's ODE settings (`src/api/ode_abstol.rs`).
const ARM: &str = "arm_fit_ode_settings(";

/// The post-hoc steps' resolver of a fit's record (`src/estimation/fit_inputs.rs`). A fit
/// with no record gets its `ode_abstol` from the data beside it (`FitInputs::with_fit_abstol`).
const RESCORE: &str = "with_scoring_record(";

/// The types whose presence in a signature puts a `pub fn` in scope.
const FIT_TYPES: [&str; 3] = ["FitResult", "SuppliedEtas", "AdaptiveInputs"];

enum Route {
    /// The body calls [`ARM`].
    Arms,
    /// The body calls the first function, whose body calls the next, …, and the last one's
    /// body calls [`ARM`] or [`RESCORE`].
    Via(&'static [&'static str]),
    /// Integrates nothing; the reason says why.
    Inert(&'static str),
}
use Route::*;

const CLASSIFIED: &[(&str, Route)] = &[
    ("simulate_at_etas_diag", Arms),
    ("predict_survival_at_etas_diag", Arms),
    ("simulate_with_uncertainty", Via(&["simulate_with_uncertainty_impl"])),
    ("simulate_with_uncertainty_diag", Via(&["simulate_with_uncertainty_impl"])),
    ("simulate_adaptive_with_inputs", Via(&["run_adaptive_population"])),
    ("simulate_adaptive_from_spec_with_inputs", Via(&["run_adaptive_population"])),
    (
        "simulate_adaptive_run",
        Via(&["simulate_adaptive_from_spec_with_inputs", "run_adaptive_population"]),
    ),
    ("with_uncertainty", Inert("an `AdaptiveInputs` builder: stores the fit")),
    ("with_etas", Inert("an `AdaptiveInputs` builder: stores the η")),
    ("from_fit", Inert("builds `SuppliedEtas`, which carry the fit's settings to the run")),
    ("run_covariance", Via(&["resolve_scoring_options"])),
    ("run_sir", Via(&["resolve_sir_options"])),
    ("fitted_params_from_result", Inert("reads the estimates")),
    ("draw_parameter_samples", Inert("draws θ, Ω, σ from the covariance or SIR resamples")),
    ("save_fit", Inert("writes a bundle")),
    ("save_fit_to_bytes", Inert("writes a bundle")),
    ("save_fit_from_bundle", Inert("writes a bundle")),
    ("bic", Inert("reads the OFV and parameter counts")),
    ("check_strictness", Inert("reads the estimates and their bounds")),
    ("estimate_near_boundary", Inert("reads the estimates and their bounds")),
    ("stalled_at_init", Inert("reads the estimates and the initial values")),
    ("max_abs_correlation", Inert("reads the covariance matrix")),
    ("natural_scale_covariance", Inert("reads the covariance matrix")),
    ("parameter_correlation", Inert("reads the covariance matrix")),
    ("gam_screen", Inert("regresses the EBEs on covariates")),
    ("flatten_estimates", Inert("reads the estimates")),
];

/// One function of the scanned source.
struct Fn {
    name: String,
    is_pub: bool,
    /// The parameter list: a function that returns a fit (`fit`, `run_model_*`) produces one,
    /// it does not start from one.
    params: String,
    body: String,
    at: String,
}

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a source directory must be readable") {
        let path = entry.expect("a readable directory entry").path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "tests" && n != "model_tests") {
                rust_sources(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs")
            && !path.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.ends_with("_tests"))
        {
            out.push(path);
        }
    }
}

/// The name and visibility of a function declared on `line`, if it declares one.
fn declared_fn(line: &str) -> Option<(String, bool)> {
    let mut t = line.trim_start();
    let is_pub = t.starts_with("pub ");
    if let Some(r) = t.strip_prefix("pub ") {
        t = r;
    } else if t.starts_with("pub(") {
        t = t.split_once(") ")?.1;
    }
    for qualifier in ["const ", "async ", "unsafe ", "extern \"C\" "] {
        t = t.strip_prefix(qualifier).unwrap_or(t);
    }
    let rest = t.strip_prefix("fn ")?;
    let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
    (!name.is_empty()).then_some((name, is_pub))
}

/// The text between a signature's parameter parentheses, after any generic parameters (whose
/// `Fn(..)` bounds hold parentheses of their own). A `->` inside a bound is not a closing `>`.
fn parameters(signature: &str) -> String {
    let Some(name_end) = signature.find("fn ").map(|k| k + 3) else { return String::new() };
    let mut angle = 0;
    let mut prev = ' ';
    let mut open = None;
    for (k, c) in signature[name_end..].char_indices() {
        match c {
            '<' => angle += 1,
            '>' if prev != '-' => angle -= 1,
            '(' if angle == 0 => {
                open = Some(name_end + k);
                break;
            }
            _ => {}
        }
        prev = c;
    }
    let Some(open) = open else { return String::new() };
    let mut depth = 0;
    for (k, c) in signature[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' if depth == 1 => return signature[open + 1..open + k].to_string(),
            ')' => depth -= 1,
            _ => {}
        }
    }
    String::new()
}

/// Whether the attributes directly above line `i` gate the item on `test`.
fn test_only(lines: &[&str], i: usize) -> bool {
    lines[..i]
        .iter()
        .rev()
        .map(|l| l.trim())
        .take_while(|l| l.starts_with("#[") || l.starts_with("///") || l.starts_with("//"))
        .any(|l| l.starts_with("#[cfg(test)]") || l.starts_with("#[cfg(any(test"))
}

/// The functions of one file. Rustfmt closes a function body with a `}` at the function's own
/// indentation, so the body runs to the first such line. Test-only items are skipped, and so is
/// the whole of a test-only module.
fn functions(src: &str, at: &str) -> Vec<Fn> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let indent = &line[..line.len() - line.trim_start().len()];
        let close = |from: usize| {
            (from..lines.len()).find(|&j| lines[j] == format!("{indent}}}")).unwrap_or(from)
        };
        if line.trim_start().starts_with("mod ") && line.ends_with('{') && test_only(&lines, i) {
            i = close(i + 1) + 1;
            continue;
        }
        let Some((name, is_pub)) = declared_fn(line) else {
            i += 1;
            continue;
        };
        if test_only(&lines, i) {
            i += 1;
            continue;
        }
        let end = if line.ends_with('}') && line.contains('{') { i } else { close(i + 1) };
        let text = lines[i..=end].join("\n");
        let (signature, body) = text.split_once('{').unwrap_or((&text, ""));
        let params = parameters(signature);
        out.push(Fn {
            name,
            is_pub,
            params,
            body: body.to_string(),
            at: format!("{at}:{}", i + 1),
        });
        i = end + 1;
    }
    out
}

/// Every function of the production source of ferx-core and ferx-tools.
fn api_functions() -> Vec<Fn> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_sources(&repo.join("src"), &mut files);
    rust_sources(&repo.join("crates").join("ferx-tools").join("src"), &mut files);
    files
        .iter()
        .flat_map(|p| {
            let src = std::fs::read_to_string(p).expect("a readable source file");
            functions(&src, &p.display().to_string())
        })
        .collect()
}

/// Whether `body` arms the fit's settings for its own extent: the guard bound to a name (a
/// `let _ =` drops it at once) and handed a record (`None` arms nothing). Read per statement,
/// comments dropped, so a `let` that rustfmt splits over two lines still counts.
fn arms(body: &str) -> bool {
    let code: Vec<&str> = body.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
    code.join(" ").split(';').any(|st| {
        let t = st.split_whitespace().collect::<Vec<_>>().join(" ");
        // A statement after a block (`if … { … }`) starts with that block's `}`.
        let t = t.trim_start_matches(|c: char| c == '}' || c == '{' || c == ' ');
        let named = t.strip_prefix("let _").is_some_and(|r| r.starts_with(char::is_alphanumeric));
        let argument = t.split_once(ARM).map(|(_, a)| a.trim_start());
        named && argument.is_some_and(|a| !a.starts_with("None"))
    })
}

/// What is wrong with `fns` against [`CLASSIFIED`]; empty when every path arms.
fn offenders(fns: &[Fn]) -> Vec<String> {
    let by_name = |name: &str| -> Vec<&Fn> { fns.iter().filter(|f| f.name == name).collect() };
    let mut out = Vec::new();
    let in_scope: Vec<&Fn> =
        fns.iter().filter(|f| f.is_pub && FIT_TYPES.iter().any(|t| f.params.contains(t))).collect();
    for f in &in_scope {
        let Some((_, path)) = CLASSIFIED.iter().find(|(n, _)| *n == f.name) else {
            out.push(format!(
                "{}: `{}` takes a fit and is not classified: if it integrates, call `{ARM}…)`",
                f.at, f.name
            ));
            continue;
        };
        let reached = match path {
            Arms => arms(&f.body),
            Via(chain) => {
                let mut caller = f.body.as_str();
                chain.iter().all(|next| {
                    let called = caller.contains(&format!("{next}("));
                    let defs = by_name(next);
                    match (called, defs.first(), defs.get(1)) {
                        (true, Some(def), None) => {
                            caller = &def.body;
                            true
                        }
                        _ => false,
                    }
                }) && (arms(caller) || caller.contains(RESCORE))
            }
            Inert(why) => !why.is_empty(),
        };
        if !reached {
            out.push(format!("{}: `{}` does not reach `{ARM}…)`", f.at, f.name));
        }
    }
    for (name, _) in CLASSIFIED {
        match in_scope.iter().filter(|f| f.name == *name).count() {
            0 => out.push(format!("`{name}` is classified but no longer in scope: drop its entry")),
            1 => {}
            n => out.push(format!("`{name}` names {n} entry points: one classification each")),
        }
    }
    out
}

#[test]
fn every_from_fit_entry_point_arms_the_fits_ode_settings() {
    let fns = api_functions();
    // Measured: 2566 functions in ferx-core's and ferx-tools' production source.
    assert!(fns.len() > 2_000, "only {} functions scanned: the scan broke", fns.len());
    let offenders = offenders(&fns);
    assert!(
        offenders.is_empty(),
        "#3565: these paths start from a fit and may not integrate at its ODE settings:\n  {}",
        offenders.join("\n  ")
    );
}

/// The negative: deleting any one call of [`ARM`] or [`RESCORE`] on a classified route reddens
/// the guard, naming an entry point that ran through it. One mutation per call site.
#[test]
fn deleting_any_arm_call_reddens_the_guard() {
    let fns = api_functions();
    let on_route = ["resolve_scoring_options", "resolve_sir_options"];
    let sites: Vec<(usize, &str)> = (0..fns.len())
        .filter_map(|i| {
            if fns[i].body.contains(ARM) && fns[i].name != "arm_fit_ode_settings" {
                Some((i, ARM))
            } else if on_route.contains(&fns[i].name.as_str()) && fns[i].body.contains(RESCORE) {
                Some((i, RESCORE))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        sites.len(),
        6,
        "the call sites moved: {:?}",
        sites.iter().map(|&(i, _)| &fns[i].at).collect::<Vec<_>>()
    );
    for &(site, call) in &sites {
        let mut mutated = api_functions();
        mutated[site].body = mutated[site].body.replace(call, "disarmed(");
        let found = offenders(&mutated);
        assert!(
            found.iter().any(|o| o.contains("does not reach")),
            "deleting the call in `{}` left the guard green",
            fns[site].name
        );
    }
}

/// The negative of the classification: a new public function taking a fit is refused until
/// classified, and an entry whose function is gone is refused as stale.
#[test]
fn an_unclassified_entry_point_and_a_stale_entry_redden_the_guard() {
    let src = "pub fn simulate_from_fit(fit: &FitResult) -> Vec<f64> {\n    integrate(fit)\n}\n";
    let mut fns = api_functions();
    fns.extend(functions(src, "synthetic.rs"));
    let found = offenders(&fns);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("`simulate_from_fit` takes a fit and is not classified"));

    let fns: Vec<Fn> = api_functions().into_iter().filter(|f| f.name != "from_fit").collect();
    let found = offenders(&fns);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("`from_fit` is classified but no longer in scope"));

    // A second `from_fit` elsewhere would inherit `Inert` by name: refused as ambiguous.
    let src = "pub fn from_fit(fit: &FitResult) -> Vec<f64> {\n    integrate(fit)\n}\n";
    let mut fns = api_functions();
    fns.extend(functions(src, "synthetic.rs"));
    let found = offenders(&fns);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("`from_fit` names 2 entry points"));
}

/// An arm that is not in force for the body does not count: a guard dropped at once, or no
/// record handed over. A named guard over a record does.
#[test]
fn only_an_arm_in_force_counts() {
    assert!(arms(
        "    let _ode = super::ode_abstol::arm_fit_ode_settings(etas.fit_ode_settings(), m, p);"
    ));
    assert!(!arms(
        "    let _ = super::ode_abstol::arm_fit_ode_settings(etas.fit_ode_settings(), m, p);"
    ));
    assert!(!arms("    let _ode = super::ode_abstol::arm_fit_ode_settings(None, m, p);"));
    assert!(!arms("    super::ode_abstol::arm_fit_ode_settings(etas.fit_ode_settings(), m, p);"));
    assert!(arms(
        "    // a comment;\n    let _ode =\n        super::ode_abstol::arm_fit_ode_settings(r, m, p);"
    ));
}

/// The scan's own failure mode: a `#[cfg(test)]` item in the middle of a file must not end the
/// production region, and a test-only function or module is not production.
#[test]
fn the_scan_skips_test_items_but_not_what_follows_them() {
    let src = "#[cfg(test)]\nfn helper() {\n}\n\n#[cfg(test)]\nmod tests {\n    pub fn inner(f: FitResult) {\n    }\n}\n\npub fn after(f: &FitResult) {\n    go()\n}\n";
    let names: Vec<String> = functions(src, "s.rs").into_iter().map(|f| f.name).collect();
    assert_eq!(names, ["after"]);

    // A function returning a fit produces one: only its parameters put it in scope.
    let src = "pub fn produce(x: (u8, u8)) -> Result<FitResult, E> {\n}\n";
    let f = &functions(src, "s.rs")[0];
    assert_eq!(f.params, "x: (u8, u8)");

    // Generic bounds hold parentheses, and `->`, of their own; qualifiers do not hide a fn.
    let src = "pub async fn g<C: Fn(u8) -> u8>(fit: &FitResult) -> u8 {\n}\n";
    let f = &functions(src, "s.rs")[0];
    assert!(f.is_pub && f.name == "g", "{}", f.name);
    assert_eq!(f.params, "fit: &FitResult");
}
