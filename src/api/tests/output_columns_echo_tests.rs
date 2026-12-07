//! Tier-1 tests for #3476: the `[output]` echo resolves a name by `derived_match`, never
//! by a `HashMap`'s iteration order. Before, it took the first `eq_ignore_ascii_case`
//! hit, so data columns `WT` and `wt` gave each row a random one of the two.

use super::echo_value;
use std::collections::HashMap;

/// Fresh maps: each `HashMap` gets its own `RandomState`, so 64 of them cover both
/// iteration orders of a two-key map with probability 1 − 2⁻⁶³.
const MAPS: usize = 64;

fn map(entries: &[(&str, f64)]) -> HashMap<String, f64> {
    entries.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

/// The echo lookup before #3476: the first key equal to `name` ignoring case, in the
/// covariates and then the individual parameters. Kept here only to prove the
/// fixtures straddle it.
fn first_hit(cov: &HashMap<String, f64>, indiv: &HashMap<String, f64>, name: &str) -> f64 {
    cov.iter()
        .chain(indiv.iter())
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map_or(f64::NAN, |(_, &v)| v)
}

#[test]
fn echo_value_exact_spelling_wins_on_every_iteration_order() {
    let empty = HashMap::new();
    for source in ["covariates", "individual parameters"] {
        let mut old = Vec::new();
        for _ in 0..MAPS {
            let (cov, indiv) = match source {
                "covariates" => (map(&[("WT", 1.0), ("wt", 2.0)]), empty.clone()),
                _ => (empty.clone(), map(&[("WT", 1.0), ("wt", 2.0)])),
            };
            old.push(first_hit(&cov, &indiv, "WT"));
            assert_eq!(echo_value(&cov, &indiv, "WT"), 1.0, "{source}: `WT` reads `WT`");
            assert_eq!(echo_value(&cov, &indiv, "wt"), 2.0, "{source}: `wt` reads `wt`");
        }
        // The straddle: the old lookup gave both values across these maps.
        assert!(
            old.contains(&1.0) && old.contains(&2.0),
            "{source}: the fixture must make the old first-hit lookup disagree with itself: {old:?}"
        );
    }
}

#[test]
fn echo_value_single_case_match_reads_through() {
    let empty = HashMap::new();
    // An all-upper read of a lower-case key: the single match.
    assert_eq!(echo_value(&map(&[("wt", 2.0)]), &empty, "WT"), 2.0);
    // A mixed-case read resolves only its exact key: `Wt` is not `WT`'s spelling.
    assert!(echo_value(&map(&[("WT", 1.0)]), &empty, "Wt").is_nan());
    // No key at all.
    assert!(echo_value(&map(&[("WT", 1.0)]), &empty, "NOPE").is_nan());
}

#[test]
fn echo_value_ambiguous_covariate_stops_before_individual_parameters() {
    let indiv = map(&[("WT", 5.0)]);
    for _ in 0..MAPS {
        let cov = map(&[("Wt", 1.0), ("wT", 2.0)]);
        let v = echo_value(&cov, &indiv, "WT");
        assert!(v.is_nan(), "ambiguous covariates read NaN, never the parameter: {v}");
    }
}

#[test]
fn echo_value_covariates_come_before_individual_parameters() {
    let cov = map(&[("cl", 7.0)]);
    let indiv = map(&[("CL", 3.0)]);
    assert_eq!(echo_value(&cov, &indiv, "CL"), 7.0);
    // Individual parameters are a source of their own: nothing in the covariates.
    assert_eq!(echo_value(&HashMap::new(), &indiv, "CL"), 3.0);
}
