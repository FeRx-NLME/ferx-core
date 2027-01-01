//! The `ROW` column (#3591): every `simulate()` row and every sdtab row names the 1-based
//! data-file row of the record it reports, so output joins back to its data exactly, on any
//! platform and under any `[data_selection]`. Tier 2: one simulation and a fit of a few
//! outer iterations, read through the real reader.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The data records of `csv` by 1-based file row (header excluded), as cell maps.
fn records(csv: &str) -> BTreeMap<usize, BTreeMap<String, String>> {
    let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    lines
        .enumerate()
        .map(|(i, line)| {
            let cells = header.iter().zip(line.split(',')).map(|(h, c)| (h.to_string(), c.into()));
            (i + 1, cells.collect())
        })
        .collect()
}

fn prepare(dir: &Path, model: &str, csv: &str) -> ferx_core::PreparedRun {
    let (m, d) = (dir.join("m.ferx"), dir.join("d.csv"));
    std::fs::write(&m, model).unwrap();
    std::fs::write(&d, csv).unwrap();
    ferx_core::prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).unwrap()
}

/// A fit of a few outer iterations: enough for an sdtab.
fn short_fit(p: &ferx_core::PreparedRun) -> ferx_core::FitResult {
    let options = ferx_core::FitOptions {
        outer_maxiter: 2,
        run_covariance_step: false,
        verbose: false,
        ..p.parsed.fit_options.clone()
    };
    ferx_core::fit(&p.parsed.model, &p.population, &p.init_params, &options).unwrap()
}

/// The fit's sdtab as rows of `(column → value)`.
fn sdtab_rows(p: &ferx_core::PreparedRun) -> Vec<BTreeMap<String, f64>> {
    let fit = short_fit(p);
    let cols = ferx_core::io::output::sdtab(&fit, &p.population);
    (0..cols[0].1.len())
        .map(|i| cols.iter().map(|(name, v)| (name.clone(), v[i])).collect())
        .collect()
}

/// A Gaussian PK observation on CMT 2 with a duplicate (CMT, ID, TIME) pair whose first
/// record `[data_selection]` drops (rows 5, 6). Shared by the Gaussian-only test and, with
/// the endpoint blocks appended, the joint one.
const PK_MODEL: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[data_selection]
  ignore = DROP == 1

[fit_options]
  method = foce
";

/// A record that `[data_selection]` drops keeps its file row in the numbering, and the kept
/// twin of a duplicate (CMT, ID, TIME) pair reports its own row, not the dropped one's.
/// Mutations: number the kept set instead of the file (row 6 reads 5, row 7 reads 6), or
/// take the row from the emit position; both change the asserted row lists.
#[test]
fn gaussian_rows_carry_their_own_file_row_under_data_selection() {
    let csv = "\
ID,TIME,AMT,DV,CMT,EVID,MDV,DROP
1,0,100,.,1,1,1,0
1,1,.,5.0,2,0,0,0
1,2,.,4.0,2,0,0,1
1,2,.,4.2,2,0,0,0
1,4,.,3.1,2,0,0,0
2,0,100,.,1,1,1,0
2,1,.,6.0,2,0,0,0
";
    let dir = tempfile::tempdir().unwrap();
    let p = prepare(dir.path(), PK_MODEL, csv);
    assert_eq!(p.population.subjects[0].obs_rows, [2, 4, 5]);
    assert_eq!(p.population.subjects[1].obs_rows, [7]);

    let sims = ferx_core::simulate_with_seed(&p.parsed.model, &p.population, &p.init_params, 1, 7)
        .unwrap();
    let rows: Vec<Option<usize>> = sims.iter().map(|s| s.row).collect();
    assert_eq!(rows, [Some(2), Some(4), Some(5), Some(7)]);

    let sdtab = sdtab_rows(&p);
    let sd: Vec<f64> = sdtab.iter().map(|r| r["ROW"]).collect();
    assert_eq!(sd, [2.0, 4.0, 5.0, 7.0]);

    // The CSV writes a row number as an integer, so it joins without float formatting.
    let fit = short_fit(&p);
    let out = dir.path().join("sdtab.csv");
    ferx_core::io::output::write_sdtab_csv(&fit, &p.population, out.to_str().unwrap()).unwrap();
    let written = std::fs::read_to_string(&out).unwrap();
    let rows = records(&written);
    let cells: Vec<&str> = rows.values().map(|r| r["ROW"].as_str()).collect();
    assert_eq!(cells, ["2", "4", "5", "7"]);
}

/// A data column named `ROW` is kept the way `W_OUTPUT_DUPLICATE` advises: renamed in
/// `[data]` and listed under the new name, it is echoed beside ferx's own `ROW`.
/// Mutation: drop the rename (the model no longer finds `SRCROW`).
#[test]
fn a_data_column_named_row_is_echoed_after_a_rename() {
    let csv = "\
ID,TIME,AMT,DV,CMT,EVID,MDV,DROP,ROW
1,0,100,.,1,1,1,0,101
1,1,.,5.0,2,0,0,0,102
1,2,.,4.0,2,0,0,0,103
";
    let model = format!("{PK_MODEL}\n[data]\n  SRCROW = ROW\n\n[output]\n  SRCROW\n");
    let dir = tempfile::tempdir().unwrap();
    let p = prepare(dir.path(), &model, csv);
    let rows: Vec<(f64, f64)> = sdtab_rows(&p).iter().map(|r| (r["ROW"], r["SRCROW"])).collect();
    assert_eq!(rows, [(2.0, 102.0), (3.0, 103.0)]);
}

/// A population built in memory has no file rows: `simulate()` rows carry `None`, and the
/// sdtab has no `ROW` column (the table it always had).
#[test]
fn an_in_memory_population_writes_no_row() {
    let csv = "ID,TIME,AMT,DV,CMT,EVID,MDV,DROP\n1,0,100,.,1,1,1,0\n1,1,.,5.0,2,0,0,0\n";
    let dir = tempfile::tempdir().unwrap();
    let mut p = prepare(dir.path(), PK_MODEL, csv);
    p.population.subjects[0].obs_rows.clear();
    let sims = ferx_core::simulate_with_seed(&p.parsed.model, &p.population, &p.init_params, 1, 7)
        .unwrap();
    assert!(sims.iter().all(|s| s.row.is_none()));
    assert!(sdtab_rows(&p).iter().all(|r| !r.contains_key("ROW")));
}

#[cfg(feature = "survival")]
mod endpoints {
    use super::*;

    /// Gaussian (CMT 2), binary (CMT 3) and count (CMT 4) records interleaved, sorted by ID
    /// and TIME, with a dropped duplicate on each of CMT 2 (rows 5, 6) and CMT 3 (rows 10,
    /// 11).
    const CSV: &str = "\
ID,TIME,AMT,DV,CMT,EVID,MDV,DROP
1,0,100,.,1,1,1,0
1,1,.,5.0,2,0,0,0
1,1,.,1,3,0,0,0
1,2,.,3,4,0,0,0
1,2,.,4.0,2,0,0,1
1,2,.,4.2,2,0,0,0
1,4,.,0,3,0,0,0
1,4,.,2,4,0,0,0
2,0,100,.,1,1,1,0
2,1,.,0,3,0,0,1
2,1,.,1,3,0,0,0
2,1,.,6.0,2,0,0,0
2,3,.,5,4,0,0,0
2,3,.,3.0,2,0,0,0
";

    fn joint_model() -> String {
        format!(
            "{PK_MODEL}
[binary_model]
  cmt   = 3
  logit = TVKA - 1.5 + ETA_CL

[count_model]
  cmt        = 4
  type       = poisson
  log_lambda = log(TVCL)
"
        )
    }

    /// The kept observation rows of `CSV`: every record but the doses and the dropped twins.
    const KEPT: [usize; 10] = [2, 3, 4, 6, 7, 8, 11, 12, 13, 14];

    /// The row a record names has the record's ID, CMT and written TIME, and is not a
    /// dropped one; the rows are exactly the kept records, each once. Gaussian rows are
    /// emitted before the endpoint rows, so the emit order is not the file order: a row taken
    /// from the emit position names a record of another CMT, which the per-row check sees.
    fn assert_rows_name_their_records(
        what: &str, rows: impl Iterator<Item = (String, usize, f64, Option<usize>)>,
    ) {
        let data = records(CSV);
        let mut seen = BTreeSet::new();
        for (id, cmt, time, row) in rows {
            let row = row.unwrap_or_else(|| panic!("{what}: no ROW on {id}/{cmt}/{time}"));
            let rec = &data[&row];
            assert_eq!(rec["ID"], id, "{what}: ROW {row}");
            assert_eq!(rec["CMT"].parse::<usize>().unwrap(), cmt, "{what}: ROW {row}");
            assert_eq!(rec["TIME"].parse::<f64>().unwrap(), time, "{what}: ROW {row}");
            assert_eq!(rec["DROP"], "0", "{what}: ROW {row} is a dropped record");
            assert!(seen.insert(row), "{what}: ROW {row} twice");
        }
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), KEPT, "{what}");
    }

    /// Every simulated row of every family names its own record, and the sdtab names the
    /// same record for the same (ID, CMT, TIME) as `simulate()` does.
    #[test]
    fn joint_simulate_and_sdtab_rows_name_their_records() {
        let dir = tempfile::tempdir().unwrap();
        let p = prepare(dir.path(), &joint_model(), CSV);
        let sims =
            ferx_core::simulate_with_seed(&p.parsed.model, &p.population, &p.init_params, 1, 11)
                .unwrap();
        let families: BTreeSet<usize> = sims.iter().map(|s| s.cmt).collect();
        assert_eq!(families, BTreeSet::from([2, 3, 4]), "every family simulated");
        assert_rows_name_their_records(
            "simulate",
            sims.iter().map(|s| (s.id.clone(), s.cmt, s.time, s.row)),
        );

        let sdtab = sdtab_rows(&p);
        assert_rows_name_their_records(
            "sdtab",
            sdtab.iter().map(|r| {
                let row = r["ROW"].is_finite().then_some(r["ROW"] as usize);
                (format!("{}", r["ID"]), r["CMT"] as usize, r["TIME"], row)
            }),
        );
        let key = |id: &str, cmt: usize, t: f64| (id.to_string(), cmt, t.to_bits());
        let by_sim: BTreeMap<_, _> =
            sims.iter().map(|s| (key(&s.id, s.cmt, s.time), s.row)).collect();
        for r in &sdtab {
            let k = key(&format!("{}", r["ID"]), r["CMT"] as usize, r["TIME"]);
            assert_eq!(by_sim[&k].map(|v| v as f64), Some(r["ROW"]), "{k:?}");
        }
    }

    /// A fit saved with its data file bundled restores the same `ROW` in every block: the
    /// Gaussian rows from the re-read `data.csv` (same bytes, same `[data_selection]`), the
    /// binary and count rows from the bundle's own cells. Mutation: the bundle's discrete
    /// `ROW` cells not read back (the binary and count half goes blank).
    #[test]
    fn a_restored_bundle_writes_the_live_rows_in_every_block() {
        use ferx_core::io::fitrx::{load_fit, save_fit, SaveFitOptions};
        let dir = tempfile::tempdir().unwrap();
        let p = prepare(dir.path(), &joint_model(), CSV);
        let fit = short_fit(&p);
        let path = dir.path().join("fit.fitrx");
        let opts = SaveFitOptions { include_data: Some(dir.path().join("d.csv")) };
        save_fit(&fit, &p.population, &joint_model(), &path, opts).unwrap();
        let loaded = load_fit(&path).unwrap();
        let population = loaded.population.expect("the bundled data re-read");
        let rows = |fit: &ferx_core::FitResult, pop: &ferx_core::Population| -> Vec<(f64, f64)> {
            let cols = ferx_core::io::output::sdtab(fit, pop);
            let col = |name: &str| cols.iter().find(|(n, _)| n == name).unwrap().1.clone();
            col("CMT").into_iter().zip(col("ROW")).collect()
        };
        let live = rows(&fit, &p.population);
        assert_eq!(live.len(), KEPT.len(), "premise: every kept record in the sdtab");
        assert_eq!(rows(&loaded.fit, &population), live);
    }

    const TTE_MODEL: &str = r"
[parameters]
  theta TVLAMBDA(0.05, 0.001, 10.0)
  theta DUMMY_CL(1.0, FIX)
  theta DUMMY_V(1.0, FIX)
  omega ETA_LAMBDA ~ 0.09
  sigma SIGMA_DV ~ 0.01 FIX

[individual_parameters]
  CL = DUMMY_CL
  V  = DUMMY_V

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ additive(SIGMA_DV)

[event_model]
  cmt    = 2
  family = exponential
  scale  = TVLAMBDA * exp(ETA_LAMBDA)

[fit_options]
  method = focei
";

    /// A sampled event time is no record's, so a simulated TTE row has no `ROW`. The sdtab's
    /// TTE rows do: an exact event its own row (1), an interval its `DV = 2` right bound (3,
    /// not the `DV = 0` left bound 2), a right censor its `DV = 0` row whether the end of the
    /// subject (4), a later event (5, closed by the event on row 6) or a later censor (7,
    /// closed by the censor on row 8) flushes it. Mutations: a censor flushed by an event or
    /// by a censor taking the flushing row (5 reads 6, 7 reads 8), an interval its left
    /// bound. Subjects 4 and 5 are start-stop records (`TENTRY`), so `fit()` accepts them.
    #[test]
    fn tte_rows_have_no_row_in_simulate_and_their_record_row_in_sdtab() {
        let csv = "\
ID,TIME,DV,EVID,AMT,CMT,MDV,TENTRY
1,7.25,1,0,0,2,0,0
2,2,0,0,0,2,0,0
2,5,2,0,0,2,0,0
3,30,0,0,0,2,0,0
4,3,0,0,0,2,0,0
4,8,1,0,0,2,0,3
5,2,0,0,0,2,0,0
5,4,0,0,0,2,0,2
5,6,1,0,0,2,0,4
";
        let dir = tempfile::tempdir().unwrap();
        let p = prepare(dir.path(), TTE_MODEL, csv);
        let records: Vec<&[usize]> =
            p.population.subjects.iter().map(|s| s.record_rows.as_slice()).collect();
        assert_eq!(records, [&[1][..], &[3], &[4], &[5, 6], &[7, 8, 9]]);

        // `simulate()` takes one record per subject on a single-event CMT (#3797).
        let mut one_record = p.population.clone();
        one_record.subjects.retain(|s| s.obs_records.len() == 1);
        let sims =
            ferx_core::simulate_with_seed(&p.parsed.model, &one_record, &p.init_params, 1, 3)
                .unwrap();
        assert_eq!(sims.len(), 3);
        assert!(sims.iter().all(|s| s.row.is_none()), "a sampled TTE row has no ROW");

        let sd: Vec<f64> = sdtab_rows(&p).iter().map(|r| r["ROW"]).collect();
        assert_eq!(sd, [1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    /// A TTE record behind a binary record of the same subject takes its own row: the sdtab
    /// looks the row up by the record's index among all of the subject's records, not by its
    /// position among the TTE ones. Mutation: index by TTE position (the event on row 3
    /// reads row 1 and the one on row 5 reads row 4, each subject's first binary record).
    #[test]
    fn a_tte_record_behind_a_binary_record_takes_its_own_row() {
        let model = format!(
            "{TTE_MODEL}
[binary_model]
  cmt   = 3
  logit = log(TVLAMBDA) + ETA_LAMBDA
"
        );
        let csv = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,1,1,0,0,3,0
1,2,0,0,0,3,0
1,7.25,1,0,0,2,0
2,1,0,0,0,3,0
2,9,0,0,0,2,0
";
        let dir = tempfile::tempdir().unwrap();
        let p = prepare(dir.path(), &model, csv);
        let fit = short_fit(&p);
        let tte: Vec<(String, Option<usize>)> = fit
            .subjects
            .iter()
            .flat_map(|s| s.tte_rows.iter().map(|t| (s.id.clone(), t.row)))
            .collect();
        assert_eq!(tte, [("1".into(), Some(3)), ("2".into(), Some(5))]);
    }

    /// A fit whose only rows from the file are binary records writes the sdtab `ROW` column:
    /// the column is kept when a discrete row has one, not only a Gaussian or TTE row.
    /// Mutation: decide the column on Gaussian and TTE rows alone (the column is omitted).
    #[test]
    fn a_binary_only_fit_writes_the_row_column() {
        let model = r"
[parameters]
  theta TVP(0.0, -10.0, 10.0)
  omega ETA_P ~ 0.09

[binary_model]
  cmt   = 3
  logit = TVP + ETA_P

[fit_options]
  method = laplace
";
        let csv = "\
ID,TIME,DV,MDV,CMT
1,1,1,0,3
1,2,0,0,3
2,1,0,0,3
2,2,1,0,3
";
        let dir = tempfile::tempdir().unwrap();
        let p = prepare(dir.path(), model, csv);
        assert!(p.population.subjects.iter().all(|s| s.obs_rows.is_empty()), "premise");
        let sd: Vec<f64> = sdtab_rows(&p).iter().map(|r| r["ROW"]).collect();
        assert_eq!(sd, [1.0, 2.0, 3.0, 4.0]);
    }

    /// A DTMM chain's simulated rows name their records, across a dropped record in the
    /// chain (file row 2). Mutation: push the chain's first record's row for every state.
    #[test]
    #[cfg(feature = "markov")]
    fn dtmm_rows_name_their_records() {
        let model = r"
[parameters]
  theta A_AS(-1.0, -10.0, 10.0)
  theta A_SA(-0.6, -10.0, 10.0)
  omega ETA_AS ~ 0.06

[markov_model]
  type   = dtmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = inv_logit(A_AS + ETA_AS)
  transition asleep -> awake  = inv_logit(A_SA)

[data_selection]
  ignore = DROP == 1
";
        let csv = "\
ID,TIME,DV,MDV,CMT,DROP
1,0,1,0,5,0
1,0.5,0,0,5,1
1,1,1,0,5,0
1,2,0,0,5,0
2,0,0,0,5,0
2,1,1,0,5,0
";
        let dir = tempfile::tempdir().unwrap();
        let p = prepare(dir.path(), model, csv);
        let sims =
            ferx_core::simulate_with_seed(&p.parsed.model, &p.population, &p.init_params, 1, 5)
                .unwrap();
        let rows: Vec<Option<usize>> = sims.iter().map(|s| s.row).collect();
        assert_eq!(rows, [Some(1), Some(3), Some(4), Some(5), Some(6)]);
    }
}
