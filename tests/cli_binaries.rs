//! End-to-end coverage for the `generate_data` maintainer binary.
//!
//! This runs the built binary as a subprocess; cargo exposes its path via the
//! `CARGO_BIN_EXE_<name>` env var. The generator is fast (no model fitting), so
//! it stays in the default test job rather than the slow tier.
//!
//! The `ferx` CLI half of this file moved to `crates/ferx-cli/tests/cli_ferx.rs`
//! when the binary moved to the `ferx-cli` package (#1114):
//! `CARGO_BIN_EXE_ferx` is only defined for test targets of the package that
//! declares the binary, so those tests cannot live here any more.

use std::process::Command;

// ── generate_data: writes the four example datasets into ./data ──────────────

#[test]
fn generate_data_writes_all_datasets() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // The generator writes to relative `data/<name>.csv`, so it needs a `data`
    // subdirectory in its working directory.
    std::fs::create_dir(tmp.path().join("data")).expect("mkdir data");

    let status = Command::new(env!("CARGO_BIN_EXE_generate_data"))
        .current_dir(tmp.path())
        .status()
        .expect("run generate_data");
    assert!(status.success(), "generate_data exited with {status:?}");

    // (file, compartment its observations are recorded on): central, as NONMEM reads them,
    // so CMT 2 on the oral models, whose CMT 1 is the depot (#3621).
    for (name, obs_cmt) in [
        ("warfarin.csv", "2"),
        ("two_cpt_iv.csv", "1"),
        ("two_cpt_oral_cov.csv", "2"),
        ("mm_oral.csv", "2"),
    ] {
        let p = tmp.path().join("data").join(name);
        let meta = std::fs::metadata(&p)
            .unwrap_or_else(|e| panic!("expected {} to exist: {e}", p.display()));
        assert!(meta.len() > 0, "{} is empty", p.display());
        // First line should be the NONMEM-style header.
        let contents = std::fs::read_to_string(&p).unwrap();
        let header = contents.lines().next().unwrap_or("");
        assert!(
            header.starts_with("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV"),
            "unexpected header in {}: {header}",
            p.display()
        );
        let obs: Vec<&str> = contents
            .lines()
            .skip(1)
            .map(|l| l.split(',').collect::<Vec<_>>())
            .filter(|f| f[3] == "0")
            .map(|f| f[5])
            .collect();
        assert!(!obs.is_empty() && obs.iter().all(|&c| c == obs_cmt), "{name}: {obs:?}");
    }
}
