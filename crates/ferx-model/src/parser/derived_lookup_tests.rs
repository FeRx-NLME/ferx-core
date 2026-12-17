use super::*;

// ── #3458: `[derived]` name lookup, the per-call map as the oracle ──────────

/// The `[derived]` variable map as `build_derived_vars` built it per evaluation at
/// `d5feef17c`, copied verbatim (only the name changed). It is the oracle for the
/// map-free lookup that replaced it (#3458): every read must give the same bits.
/// It seeds `__cmt_<i>` first, so it agrees with `derived_lookup` only where no source
/// is spelt `__cmt_<i>`: #3465 moved `compartments[i]` ahead of the named sources, and
/// `compartments_read_is_never_shadowed_by_a_cmt_spelt_name` pins that difference.
pub(super) fn reference_derived_vars(ctx: &DerivedContext<'_>) -> HashMap<String, f64> {
    let mut vars: HashMap<String, f64> = HashMap::new();

    for i in 0..=MAX_CMT_INDEX {
        vars.insert(format!("__cmt_{i}"), f64::NAN);
    }
    for (i, &v) in ctx.compartments.iter().enumerate() {
        vars.insert(format!("__cmt_{i}"), v); // overwrite sentinel with actual
    }

    let mut insert_ci = |k: &str, v: f64| {
        vars.insert(k.to_string(), v);
        let up = k.to_uppercase();
        if up != k {
            vars.insert(up, v);
        }
        let lo = k.to_lowercase();
        if lo != k {
            vars.insert(lo, v);
        }
    };

    for name in ctx.compartment_names.iter() {
        insert_ci(name, f64::NAN);
    }
    for (name, &v) in ctx.compartment_names.iter().zip(ctx.compartments.iter()) {
        insert_ci(name, v); // overwrite sentinel with actual value
    }

    for (k, &v) in ctx.indiv_params.iter() {
        insert_ci(k, v);
    }
    for (k, &v) in ctx.covariates.iter() {
        insert_ci(k, v);
    }
    for (k, &v) in ctx.prev_derived.iter() {
        insert_ci(k, v);
    }
    for &(name, val) in &[
        ("IPRED", ctx.ipred),
        ("PRED", ctx.pred),
        ("DV", ctx.dv),
        ("TIME", ctx.time),
        ("TAFD", ctx.tafd),
        ("TAD", ctx.tad),
        ("CMT", ctx.cmt),
        ("MACHEPS", f64::EPSILON),
    ] {
        vars.insert(name.to_string(), val);
        vars.insert(name.to_lowercase(), val);
    }
    vars
}

/// A `[derived]` expression evaluated the pre-#3458 way: the reference map and the
/// `HashMap` evaluator, under the row's model time.
pub(super) fn reference_derived_eval(expr: &Expression, ctx: &DerivedContext<'_>) -> f64 {
    let vars = reference_derived_vars(ctx);
    let _time_guard = ModelTimeGuard::enter(ctx.time);
    eval_expression(expr, ctx.theta, ctx.eta, &HashMap::new(), &vars, &[])
}

/// [`reference_derived_eval`] for a `[derived]` filter.
pub(super) fn reference_derived_filter(cond: &Condition, ctx: &DerivedContext<'_>) -> bool {
    let vars = reference_derived_vars(ctx);
    let _time_guard = ModelTimeGuard::enter(ctx.time);
    eval_condition(cond, ctx.theta, ctx.eta, &HashMap::new(), &vars, &[])
}

/// Every `[derived]` read the T1 grid evaluates on every context (#3458).
#[cfg(test)]
const DERIVED_LOOKUP_READS: &[&str] = &[
    "WT",
    "wt",
    "Wt",
    "Crcl",
    "CRCL",
    "crcl",
    "cRCL",
    "ke",
    "KE",
    "V",
    "v",
    "KE2",
    "ke2",
    "IPRED",
    "ipred",
    "Ipred",
    "TIME",
    "time",
    "TAD",
    "tafd",
    "CMT",
    "cmt",
    "MACHEPS",
    "macheps",
    "Macheps",
    "depot",
    "DEPOT",
    "central",
    "Central",
    "__cmt_0",
    "__cmt_1",
    "__cmt_5",
    "__cmt_255",
    "__cmt_256",
    "__cmt_03",
    "__cmt_",
    "__cmt_300",
    "__cmt_99999999999999999999999",
    "X",
    "x",
    "A",
    "a",
    "Ä",
    "ä",
    "absent",
];

/// `read` through the production `[derived]` closures and through the reference map,
/// asserted bit-identical (both `NaN` counts as equal); the filter `read > c` is
/// asserted equal at thresholds straddling the value. Returns the reference value.
#[cfg(test)]
fn derived_lookup_matches_reference(ctx: &DerivedContext<'_>, read: &str, cell: &str) -> f64 {
    let expr = Expression::Variable(read.to_string());
    let new = build_derived_eval_fn(expr.clone())(ctx);
    let reference = reference_derived_eval(&expr, ctx);
    assert!(
        new.to_bits() == reference.to_bits() || (new.is_nan() && reference.is_nan()),
        "{cell}: `{read}` reads {new} (bits {:#x}), the reference map {reference} (bits {:#x})",
        new.to_bits(),
        reference.to_bits()
    );
    let thresholds: &[f64] =
        if reference.is_finite() { &[reference - 0.5, reference + 0.5] } else { &[0.0] };
    for &c in thresholds {
        let cond = Condition::Compare(expr.clone(), CmpOp::Gt, Expression::Literal(c));
        let new = build_derived_filter_fn(cond.clone())(ctx);
        assert_eq!(new, reference_derived_filter(&cond, ctx), "{cell}: filter `{read} > {c}`");
    }
    reference
}

#[cfg(test)]
fn hmap(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
    pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

/// A `DerivedContext` with distinct built-in values, over the given sources.
#[cfg(test)]
fn derived_lookup_ctx<'a>(
    indiv: &'a HashMap<String, f64>, cov: &'a HashMap<String, f64>, prev: &'a HashMap<String, f64>,
    compartments: &'a [f64], names: &'a [String],
) -> DerivedContext<'a> {
    DerivedContext {
        theta: &[],
        eta: &[],
        indiv_params: indiv,
        covariates: cov,
        ipred: 4.25,
        pred: 3.0,
        dv: 5.5,
        time: 12.0,
        tafd: 11.0,
        tad: 2.0,
        cmt: 1.0,
        prev_derived: prev,
        compartments,
        compartment_names: names,
    }
}

/// A `[derived]` read gives the same bits as the per-call map it replaced (#3458), on
/// every source, every spelling and every precedence collision, through both the
/// expression and the filter closure.
///
/// Mutations of the lookup, each reddening this test: M1/M2 drop the lowercase /
/// uppercase arm of the ASCII fast path (`wt`, `CRCL`); M3 `__cmt_5` reads 0 instead of
/// `NaN` (the hand value); M4 a compartment name with no state reads 0 (`depot` on
/// the empty-state context); M5 covariates ahead of earlier `[derived]` columns (cell
/// b); M6 built-ins matched case-insensitively (cell d, `Ipred`); M7 the last named
/// compartment wins even without a state (cell f); M10 a non-ASCII key compared
/// byte-wise (cell g). Two keys of one source that both resolve a read (`WT`,
/// `wt`) are where the lookup leaves the map on purpose (#3474):
/// `derived_lookup_exact_spelling_wins_on_every_iteration_order`. `__cmt_<i>` goes through `derived_cmt_index`, shared with the refusal of
/// hand-written `__cmt_` names (#3462); its mutants are that function's tests', and
/// `__cmt_03`, `__cmt_256` and `__cmt_` here read nothing on both sides.
///
/// The one read where the map and the lookup differ is refused before a fit runs:
/// `__cmt_<i>` past `MAX_CMT_INDEX` on a context with more states than that (the map
/// seeded every state; `compartments[i]` cannot emit it, #3462), so it is not compared.
#[test]
fn derived_lookup_matches_the_per_call_map() {
    let indiv = hmap(&[("ke", 0.1), ("V", 10.0)]);
    let cov = hmap(&[("WT", 70.0), ("Crcl", 90.0)]);
    let prev = hmap(&[("KE2", 3.0)]);
    let names: Vec<String> = vec!["depot".into(), "central".into()];
    let two = [1.5, 2.5];
    let many: Vec<f64> = (0..300).map(|i| 100.0 + i as f64).collect();
    let none: &[String] = &[];

    let mut contexts: Vec<(&str, DerivedContext<'_>)> = vec![
        ("2 states", derived_lookup_ctx(&indiv, &cov, &prev, &two, &names)),
        ("no states", derived_lookup_ctx(&indiv, &cov, &prev, &[], &names)),
        ("300 states", derived_lookup_ctx(&indiv, &cov, &prev, &many, none)),
    ];

    // Hand values, independent of both engines.
    let ctx = &contexts[0].1;
    assert!(derived_lookup_matches_reference(ctx, "__cmt_5", "hand").is_nan());
    assert_eq!(derived_lookup_matches_reference(ctx, "wt", "hand"), 70.0);
    assert_eq!(derived_lookup_matches_reference(ctx, "CRCL", "hand"), 90.0);
    assert_eq!(derived_lookup_matches_reference(ctx, "absent", "hand"), 0.0);
    assert_eq!(derived_lookup_matches_reference(ctx, "__cmt_256", "hand"), 0.0);
    assert!(derived_lookup_matches_reference(&contexts[1].1, "depot", "hand").is_nan());
    assert_eq!(derived_lookup_matches_reference(&contexts[2].1, "__cmt_255", "hand"), 355.0);

    // Collision cells: (a) covariate over individual parameter; (b) earlier
    // `[derived]` column over covariate; (c) built-in over covariate; (d) a covariate
    // `Ipred` (built-ins bind only `IPRED`/`ipred`); (e) individual parameter over
    // compartment name; (f) names `A`, `a` over one state; (g) a non-ASCII key.
    let x_indiv = hmap(&[("X", 1.0), ("central", 7.0)]);
    let x_cov = hmap(&[("X", 2.0), ("IPRED", 9.0), ("Ipred", 8.0), ("Ä", 6.0)]);
    let x_prev = hmap(&[("x", 3.0)]);
    let empty = HashMap::new();
    let a_names: Vec<String> = vec!["A".into(), "a".into()];
    let one = [1.0];
    let a_cov = hmap(&[("X", 2.0)]);
    contexts.push(("a", derived_lookup_ctx(&x_indiv, &a_cov, &empty, &two, &names)));
    contexts.push(("b,c,d,e,g", derived_lookup_ctx(&x_indiv, &x_cov, &x_prev, &two, &names)));
    contexts.push(("f", derived_lookup_ctx(&empty, &empty, &empty, &one, &a_names)));
    assert_eq!(derived_lookup_matches_reference(&contexts[4].1, "X", "b"), 3.0);
    assert_eq!(derived_lookup_matches_reference(&contexts[4].1, "Ipred", "d"), 8.0);
    assert_eq!(derived_lookup_matches_reference(&contexts[5].1, "a", "f"), 1.0);

    for (cell, ctx) in &contexts {
        for read in DERIVED_LOOKUP_READS {
            let refused_past_max = ctx.compartments.len() > MAX_CMT_INDEX + 1
                && read.starts_with("__cmt_")
                && derived_cmt_index(read).is_none();
            if !refused_past_max {
                derived_lookup_matches_reference(ctx, read, cell);
            }
        }
    }
}

/// Two keys of ONE source that both resolve a read (#3474): `WT` reads `WT`, `wt`
/// reads `wt`, on every iteration order of a fresh `HashMap`, in each of the three
/// map sources; a single case-fold match still resolves; two case-fold matches with
/// no exact spelling read `NaN` and never fall through to the next source.
///
/// Straddle: the reference map (#3458's oracle, `reference_derived_vars`) keeps
/// whichever key its iteration order inserts last, so across the 64 maps it must
/// give both winners: the maps cover both orders. Mutations, each reddening this
/// test: M1 the last resolving key wins (the reference's two winners); M2 no
/// exact-spelling arm (`WT` reads `NaN`); M3 an ambiguous read falls through
/// (reads the individual parameter, 5); M4 an ambiguous read takes its first match
/// (not `NaN`); M5 no single-fold arm (`{wt}` read as `WT` gives 0).
#[test]
fn derived_lookup_exact_spelling_wins_on_every_iteration_order() {
    let empty = HashMap::new();
    let none: &[String] = &[];
    let read = |ctx: &DerivedContext<'_>, name: &str| {
        build_derived_eval_fn(Expression::Variable(name.to_string()))(ctx)
    };
    for source in ["prev_derived", "covariates", "indiv_params"] {
        let mut reference_winners = std::collections::BTreeSet::new();
        for _ in 0..64 {
            let pair = hmap(&[("WT", 1.0), ("wt", 2.0)]);
            let (indiv, cov, prev) = match source {
                "prev_derived" => (&empty, &empty, &pair),
                "covariates" => (&empty, &pair, &empty),
                _ => (&pair, &empty, &empty),
            };
            let ctx = derived_lookup_ctx(indiv, cov, prev, &[], none);
            let expr = Expression::Variable("WT".to_string());
            reference_winners.insert(reference_derived_eval(&expr, &ctx).to_bits());
            assert_eq!(read(&ctx, "WT"), 1.0, "{source}: `WT` reads `WT`");
            assert_eq!(read(&ctx, "wt"), 2.0, "{source}: `wt` reads `wt`");

            let single = hmap(&[("wt", 2.0)]);
            let (indiv, cov, prev) = match source {
                "prev_derived" => (&empty, &empty, &single),
                "covariates" => (&empty, &single, &empty),
                _ => (&single, &empty, &empty),
            };
            let ctx = derived_lookup_ctx(indiv, cov, prev, &[], none);
            assert_eq!(read(&ctx, "WT"), 2.0, "{source}: the one case-fold match resolves");
        }
        assert_eq!(
            reference_winners.len(),
            2,
            "{source}: 64 fresh maps must give the reference map both winners"
        );
    }
    let indiv = hmap(&[("WT", 5.0)]);
    for _ in 0..64 {
        let cov = hmap(&[("Wt", 1.0), ("wT", 2.0)]);
        let ctx = derived_lookup_ctx(&indiv, &cov, &empty, &[], none);
        let v = read(&ctx, "WT");
        assert!(v.is_nan(), "an ambiguous covariate read gives NaN, never 5 or a key: {v}");
    }
}
