//! Binary and count sdtab rows carry `TAD` and `TAFD` (#3586).
//!
//! A discrete row reads the Gaussian row's engines at its own engine time, which the
//! reader moves at a co-timed dose as it moves a Gaussian sample (#2568). So each
//! binary / count row carries the cell of the Gaussian (CMT 1) row at the same
//! `(ID, TIME)` and record position: bit for bit where the engine times agree, within the
//! one ULP #1810 puts between them elsewhere.
//!
//! Fixture: warfarin one-compartment oral, plus a `[binary_model]` on CMT 3 and a Poisson
//! `[count_model]` on CMT 4. Subject 1 has doses at 2, 14 and 26 and records at 1 (before
//! the first dose), 6, 14 (listed after its dose), 26 (listed **before** its dose: the
//! trough) and 30. Subject 2 has an `SS = 1, II = 12` dose at 0 and records at 5, 17 and
//! 29. Each time has one record on each of CMT 1, 3 and 4, and each subject's last time
//! one time-to-event record on CMT 5 (a censor at 30, an event at 29).
//!
//! Tier 2: one evaluation-only fit (`maxiter = 0`) per model; not gated.

#[cfg(feature = "survival")]
mod discrete_tad {
    use ferx_core::api::read_population_for;
    use ferx_core::fit;
    use ferx_core::io::output::sdtab;
    use ferx_core::parser::model_parser::parse_full_model;
    use ferx_core::types::FitOptions;

    const DATA: &str = "\
ID,TIME,DV,EVID,AMT,CMT,SS,II,MDV
1,1,0.5,0,.,1,0,0,0
1,1,0,0,.,3,0,0,0
1,1,2,0,.,4,0,0,0
1,2,.,1,100,1,0,0,1
1,6,6.1,0,.,1,0,0,0
1,6,1,0,.,3,0,0,0
1,6,3,0,.,4,0,0,0
1,14,.,1,100,1,0,0,1
1,14,4.0,0,.,1,0,0,0
1,14,0,0,.,3,0,0,0
1,14,1,0,.,4,0,0,0
1,26,3.0,0,.,1,0,0,0
1,26,1,0,.,3,0,0,0
1,26,2,0,.,4,0,0,0
1,26,.,1,100,1,0,0,1
1,30,7.5,0,.,1,0,0,0
1,30,0,0,.,3,0,0,0
1,30,4,0,.,4,0,0,0
1,30,0,0,.,5,0,0,0
2,0,.,1,100,1,1,12,1
2,5,7.0,0,.,1,0,0,0
2,5,1,0,.,3,0,0,0
2,5,3,0,.,4,0,0,0
2,17,6.5,0,.,1,0,0,0
2,17,0,0,.,3,0,0,0
2,17,2,0,.,4,0,0,0
2,29,6.0,0,.,1,0,0,0
2,29,1,0,.,3,0,0,0
2,29,5,0,.,4,0,0,0
2,29,1,0,.,5,0,0,0
";

    /// The model; `lag` is `", lagtime=LAGT"` for the lag variant, else empty.
    fn model(lag: &str) -> String {
        format!(
            "[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  theta TH0(0.0, -10.0, 10.0)
  theta LBASE(1.0, -10.0, 10.0)
  theta LAM(0.05, 0.0001, 10.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
  LAGT = 1.5

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA{lag})

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = focei

[binary_model]
  cmt   = 3
  logit = TH0

[count_model]
  cmt        = 4
  type       = poisson
  log_lambda = LBASE

[event_model]
  cmt    = 5
  family = exponential
  scale  = LAM
"
        )
    }

    struct Fit {
        cols: Vec<(String, Vec<f64>)>,
        res: ferx_core::types::FitResult,
        pop: ferx_core::types::Population,
    }

    /// The sdtab of an evaluation-only fit of `model(lag)` on [`DATA`], and the fit.
    fn fit_of(lag: &str) -> Fit {
        let dir = tempfile::tempdir().expect("temp dir");
        let data = dir.path().join("data.csv");
        std::fs::write(&data, DATA).unwrap();
        let parsed = parse_full_model(&model(lag)).expect("model must parse");
        let (pop, _) = read_population_for(
            &parsed.model,
            &None,
            data.to_str().unwrap(),
            None,
            None,
            None,
            &[],
        )
        .expect("data must read");
        let opts =
            FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options };
        let res = fit(&parsed.model, &pop, &parsed.model.default_params, &opts).expect("fit");
        Fit { cols: sdtab(&res, &pop), res, pop }
    }

    fn col<'a>(cols: &'a [(String, Vec<f64>)], name: &str) -> &'a [f64] {
        &cols.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no {name} column")).1
    }

    /// `(TAD, TAFD)` of the sdtab row with this `(ID, CMT, TIME)`; exactly one exists.
    fn cell(cols: &[(String, Vec<f64>)], id: f64, cmt: f64, time: f64) -> (f64, f64) {
        let (ids, cmts, times) = (col(cols, "ID"), col(cols, "CMT"), col(cols, "TIME"));
        let rows: Vec<usize> = (0..ids.len())
            .filter(|&i| ids[i] == id && cmts[i] == cmt && times[i] == time)
            .collect();
        assert_eq!(rows.len(), 1, "one row at ID {id} CMT {cmt} TIME {time}");
        (col(cols, "TAD")[rows[0]], col(cols, "TAFD")[rows[0]])
    }

    const TIMES: [(f64, f64); 8] =
        [(1., 1.), (1., 6.), (1., 14.), (1., 26.), (1., 30.), (2., 5.), (2., 17.), (2., 29.)];

    /// The engine times of the CMT 1 sample and of the binary record at `(ID, TIME)`.
    fn engine_times(f: &Fit, id: f64, t: f64) -> (f64, f64) {
        let si = id as usize - 1;
        let s = &f.pop.subjects[si];
        let j = s.obs_raw_times.iter().position(|&u| u == t).expect("a CMT 1 sample");
        let r = f.res.subjects[si].discrete_rows.iter().find(|r| r.cmt == 3 && r.time == t);
        (s.obs_times[j], r.expect("a binary record").model_time)
    }

    /// Each discrete row's `TAD` / `TAFD` against the CMT 1 row at the same `(ID, TIME)`.
    /// The binary and the count row agree bit for bit. Where the sample shares the record's
    /// engine time the cells are bit-equal. Elsewhere the sample is the first record at its
    /// time and #1810 put it one ULP below the co-timed `$PK` rows, the discrete records
    /// among them, so the cells differ by that ULP and no more. Returns the binary rows'
    /// `TAD`s in [`TIMES`] order and the `(ID, TIME)`s that compared bit for bit.
    fn compare_to_gaussian(f: &Fit) -> (Vec<f64>, Vec<(f64, f64)>) {
        let n_discrete = col(&f.cols, "CMT").iter().filter(|&&c| c == 3.0 || c == 4.0).count();
        assert_eq!(n_discrete, 16, "premise: 8 binary and 8 count rows");
        let mut same_clock = Vec::new();
        let tad = TIMES
            .iter()
            .map(|&(id, t)| {
                let (b_tad, b_tafd) = cell(&f.cols, id, 3.0, t);
                let (c_tad, c_tafd) = cell(&f.cols, id, 4.0, t);
                assert_eq!(
                    (b_tad.to_bits(), b_tafd.to_bits()),
                    (c_tad.to_bits(), c_tafd.to_bits())
                );
                let (g_tad, g_tafd) = cell(&f.cols, id, 1.0, t);
                let (g_t, d_t) = engine_times(f, id, t);
                let msg = format!(
                    "ID {id} TIME {t}: discrete ({b_tad}, {b_tafd}) at {d_t}, \
                     CMT 1 ({g_tad}, {g_tafd}) at {g_t}"
                );
                if g_t == d_t {
                    same_clock.push((id, t));
                    assert_eq!(
                        (b_tad.to_bits(), b_tafd.to_bits()),
                        (g_tad.to_bits(), g_tafd.to_bits()),
                        "{msg}"
                    );
                } else {
                    assert_eq!(g_t, d_t.next_down(), "only #1810's move: {msg}");
                    for (d, g) in [(b_tad, g_tad), (b_tafd, g_tafd)] {
                        assert_eq!(d.is_nan(), g.is_nan(), "{msg}");
                        if d.is_finite() {
                            assert!(g.is_finite() && (d - g).abs() <= 2.0 * (d_t - g_t), "{msg}");
                        }
                    }
                }
                b_tad
            })
            .collect();
        (tad, same_clock)
    }

    /// Each time-to-event row (CMT 5, at subject 1's 30 and subject 2's 29) against the
    /// CMT 1 row at its `(ID, TIME)`, under [`compare_to_gaussian`]'s rule: it is listed
    /// after the sample, which #1810 put one ULP below it. Returns the TTE rows' `TAD`s.
    fn compare_tte_to_gaussian(f: &Fit) -> Vec<f64> {
        [(1.0, 30.0), (2.0, 29.0)]
            .iter()
            .map(|&(id, t)| {
                let (d_tad, d_tafd) = cell(&f.cols, id, 5.0, t);
                let (g_tad, g_tafd) = cell(&f.cols, id, 1.0, t);
                let si = id as usize - 1;
                let s = &f.pop.subjects[si];
                let g_t = s.obs_times[s.obs_raw_times.iter().position(|&u| u == t).unwrap()];
                let d_t = f.res.subjects[si].tte_rows[0].model_time;
                let msg = format!("ID {id} TIME {t}: TTE ({d_tad}, {d_tafd}) at {d_t}, CMT 1 ({g_tad}, {g_tafd}) at {g_t}");
                assert_eq!(g_t, d_t.next_down(), "only #1810's move: {msg}");
                for (d, g) in [(d_tad, g_tad), (d_tafd, g_tafd)] {
                    assert!(d.is_finite() && g.is_finite(), "{msg}");
                    assert!((d - g).abs() <= 2.0 * (d_t - g_t), "{msg}");
                }
                d_tad
            })
            .collect()
    }

    /// No lag, no `[derived]`/`[output]`: the sdtab fallback engine. The trough at 26
    /// reads 12 less an ULP (the dose listed after it does not count, #2568), the SS
    /// subject keeps counting past `II` (5, 17, 29; #3786), and the record before the first dose has `TAD` NaN,
    /// `TAFD` −1.
    #[test]
    fn discrete_rows_carry_the_gaussian_tad_and_tafd() {
        let f = fit_of("");
        assert!(f.res.subjects.iter().all(|s| s.per_discrete_tad.is_empty()), "fallback path");
        // #2568's reader move, which carries the record order: the binary and count
        // records listed before the dose at 26 run one ULP earlier.
        let trough: Vec<f64> = f.res.subjects[0]
            .discrete_rows
            .iter()
            .filter(|r| r.time == 26.0)
            .map(|r| r.model_time)
            .collect();
        assert_eq!(trough, vec![26f64.next_down(); 2], "the tie moves both trough records");

        let (tad, same_clock) = compare_to_gaussian(&f);
        // The dose at 14 is listed first, and the trough at 26 moves sample and records
        // alike, so those two compare bit for bit.
        assert_eq!(same_clock, vec![(1.0, 14.0), (1.0, 26.0)]);
        assert!(tad[0].is_nan(), "before the first dose: TAD NaN, got {}", tad[0]);
        let got: Vec<u64> = tad[1..].iter().map(|t| t.to_bits()).collect();
        let want = [4.0, 0.0, 26f64.next_down() - 14.0, 4.0, 5.0, 17.0, 29.0];
        assert_eq!(got, want.map(f64::to_bits), "{:?}", &tad[1..]);
        assert_eq!(cell(&f.cols, 1.0, 3.0, 1.0).1, -1.0, "TAFD before the first dose");
        assert_eq!(cell(&f.cols, 1.0, 4.0, 30.0).1, 28.0, "TAFD after the first dose");
        assert!(f.res.subjects.iter().all(|s| s.per_tte_tad.is_empty()), "fallback path");
        assert_eq!(compare_tte_to_gaussian(&f), vec![4.0, 29.0]);
    }

    /// `lagtime = 1.5`: `compute_extra_output_columns` runs, so the discrete rows read the
    /// lag-aware `per_discrete_tad`, not the lag-free fallback (which would give 4, not 2.5,
    /// at 6).
    #[test]
    fn discrete_rows_carry_the_lagged_tad() {
        let f = fit_of(", lagtime=LAGT");
        assert!(f.res.subjects.iter().all(|s| s.per_discrete_tad.len() == s.discrete_rows.len()));
        let (tad, same_clock) = compare_to_gaussian(&f);
        assert_eq!(same_clock, vec![(1.0, 14.0), (1.0, 26.0)]);
        let got: Vec<u64> = tad[1..].iter().map(|t| t.to_bits()).collect();
        let want = [2.5, 10.5, 26f64.next_down() - 15.5, 2.5, 3.5, 15.5, 27.5];
        assert_eq!(got, want.map(f64::to_bits), "{:?}", &tad[1..]);
        assert!(f.res.subjects.iter().all(|s| s.per_tte_tad.len() == s.tte_rows.len()));
        assert_eq!(compare_tte_to_gaussian(&f), vec![2.5, 27.5]);
    }

    /// #3545's interleaved ties at 24, through the real reader. Subject 1 lists
    /// `dose, records, dose`: the first group moves `RESET_TIE_GAP` below 24, the last dose
    /// stays. Subject 2 lists `records, dose, records, dose`: the group before every dose
    /// moves one ULP below the lowest moved group. Each subject has a dose at 0, records at
    /// 5 (`OCC` 1) and 30 (`OCC` 2, with a censor on CMT 5), and every row at 24 is `OCC` 2.
    const TIE_DATA: &str = "\
ID,TIME,DV,EVID,AMT,CMT,SS,II,MDV,OCC
1,0,.,1,100,1,0,0,1,1
1,5,7.0,0,.,1,0,0,0,1
1,5,1,0,.,3,0,0,0,1
1,5,3,0,.,4,0,0,0,1
1,24,.,1,100,1,0,0,1,2
1,24,0,0,.,3,0,0,0,2
1,24,1,0,.,4,0,0,0,2
1,24,4.0,0,.,1,0,0,0,2
1,24,.,1,100,1,0,0,1,2
1,30,7.5,0,.,1,0,0,0,2
1,30,0,0,.,3,0,0,0,2
1,30,4,0,.,4,0,0,0,2
1,30,0,0,.,5,0,0,0,2
2,0,.,1,100,1,0,0,1,1
2,5,7.0,0,.,1,0,0,0,1
2,5,1,0,.,3,0,0,0,1
2,5,3,0,.,4,0,0,0,1
2,24,1,0,.,3,0,0,0,2
2,24,2,0,.,4,0,0,0,2
2,24,.,1,100,1,0,0,1,2
2,24,0,0,.,3,0,0,0,2
2,24,1,0,.,4,0,0,0,2
2,24,4.0,0,.,1,0,0,0,2
2,24,.,1,100,1,0,0,1,2
2,30,7.5,0,.,1,0,0,0,2
2,30,0,0,.,3,0,0,0,2
2,30,4,0,.,4,0,0,0,2
2,30,0,0,.,5,0,0,0,2
";

    /// The binary and count rows at [`TIE_DATA`]'s interleaved ties read `TAD` from the
    /// dose the reader put at or before them, bit-equal to the CMT 1 row where the engine
    /// times agree, and carry their own row's `OCC`.
    ///
    /// Dies on: the fallback `TAD` read at the written `TIME`, not the engine clock
    /// (subject 2's first record reads 0, not ≈24); the endpoint `OCC` lookup returning
    /// blank. The reader's row-to-`OCC` mapping is pinned by its own unit test
    /// (`endpoint_records_carry_their_own_rows_occasion`).
    #[test]
    fn interleaved_ties_carry_tad_tafd_and_occ() {
        let src = model("")
            .replace("  sigma PROP_ERR", "  kappa KAPPA_CL ~ 0.01\n  sigma PROP_ERR")
            .replace("exp(ETA_CL)", "exp(ETA_CL + KAPPA_CL)")
            .replace("  method = focei", "  method = focei\n  iov_column = OCC");
        let dir = tempfile::tempdir().expect("temp dir");
        let data = dir.path().join("tie.csv");
        std::fs::write(&data, TIE_DATA).unwrap();
        let parsed = parse_full_model(&src).expect("model must parse");
        let iov = parsed.fit_options.iov_column.clone();
        let (pop, _) = read_population_for(
            &parsed.model,
            &None,
            data.to_str().unwrap(),
            None,
            iov.as_deref(),
            None,
            &[],
        )
        .expect("data must read");
        let opts =
            FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options };
        let res = fit(&parsed.model, &pop, &parsed.model.default_params, &opts).expect("fit");
        let cols = sdtab(&res, &pop);

        let gap: f64 = 24.0 - 1e-10;
        let want_clock = [vec![5.0, gap, 30.0], vec![5.0, gap.next_down(), gap, 30.0]];
        let want_tad = [vec![5.0, 0.0, 6.0], vec![5.0, gap.next_down(), 0.0, 6.0]];
        let want_occ = [vec![1.0, 2.0, 2.0], vec![1.0, 2.0, 2.0, 2.0]];
        let (ids, cmts) = (col(&cols, "ID"), col(&cols, "CMT"));
        let (tad, tafd, occ) = (col(&cols, "TAD"), col(&cols, "TAFD"), col(&cols, "OCC"));
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (si, s) in pop.subjects.iter().enumerate() {
            let id = (si + 1) as f64;
            for cmt in [3.0, 4.0] {
                let rows: Vec<usize> =
                    (0..ids.len()).filter(|&i| ids[i] == id && cmts[i] == cmt).collect();
                let clock: Vec<f64> = res.subjects[si]
                    .discrete_rows
                    .iter()
                    .filter(|r| r.cmt as f64 == cmt)
                    .map(|r| r.model_time)
                    .collect();
                assert_eq!(bits(&clock), bits(&want_clock[si]), "ID {id} CMT {cmt}: {clock:?}");
                let got: Vec<f64> = rows.iter().map(|&i| tad[i]).collect();
                assert_eq!(bits(&got), bits(&want_tad[si]), "ID {id} CMT {cmt} TAD {got:?}");
                let got: Vec<f64> = rows.iter().map(|&i| tafd[i]).collect();
                assert_eq!(bits(&got), bits(&clock), "ID {id} CMT {cmt} TAFD {got:?}");
                let got: Vec<f64> = rows.iter().map(|&i| occ[i]).collect();
                assert_eq!(got, want_occ[si], "ID {id} CMT {cmt} OCC");
                // The CMT 1 row at the tie runs on the second group's clock: same cells.
                let j = s.obs_times.iter().position(|&t| t == gap).expect("a sample at the tie");
                let g = (0..ids.len())
                    .filter(|&i| ids[i] == id && cmts[i] == 1.0)
                    .nth(j)
                    .expect("the tie's CMT 1 row");
                let k = clock.iter().position(|&t| t == gap).unwrap();
                assert_eq!(
                    (tad[rows[k]].to_bits(), tafd[rows[k]].to_bits()),
                    (tad[g].to_bits(), tafd[g].to_bits()),
                    "ID {id} CMT {cmt}: the tie row against CMT 1"
                );
            }
        }
    }

    /// A reloaded `.fitrx` bundle of the lag model writes the same `TAD` and `TAFD` on
    /// every row, Gaussian and discrete, as the live fit: the lag-aware values are stored,
    /// not recomputed lag-free (2.5 would read 4.0 at 6).
    #[test]
    fn a_reloaded_lag_fit_keeps_its_tad() {
        let f = fit_of(", lagtime=LAGT");
        let dir = tempfile::tempdir().unwrap();
        let bundle = dir.path().join("lag.fitrx");
        ferx_core::io::fitrx::save_fit(
            &f.res,
            &f.pop,
            &model(", lagtime=LAGT"),
            &bundle,
            Default::default(),
        )
        .unwrap();
        let back = ferx_core::io::fitrx::load_fit(&bundle).unwrap().fit;
        let reloaded = sdtab(&back, &f.pop);
        for name in ["TAD", "TAFD"] {
            let (live, again) = (col(&f.cols, name), col(&reloaded, name));
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(again), bits(live), "{name}: live {live:?}, reloaded {again:?}");
        }
        assert_eq!(cell(&reloaded, 1.0, 3.0, 6.0).0, 2.5, "the lag survives on a binary row");
        assert_eq!(cell(&reloaded, 1.0, 5.0, 30.0).0, 2.5, "and on a time-to-event row");
    }
}
