//! Compare the prototype joint NUTS sampler (`estimation::nuts`) with `method = bayes` on one model,
//! both started from a FOCEI fit. `RAYON_NUM_THREADS=1` makes the times single-core.
//!
//! ```text
//! cargo run -p ferx-core --release --example nuts_vs_bayes -- MODEL DATA bayes|diag|lowrank SEED [occ=COL] [acc=P]
//! ```
use ferx_core::estimation::{bayes, nuts};
use ferx_core::{parser::model_parser::parse_model_file, read_nonmem_csv, types::*};
use std::{path::Path, time::Instant};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().find_map(|x| x.strip_prefix(&format!("{k}=")).map(str::to_string));
    let model = parse_model_file(Path::new(&a[1])).unwrap();
    let pop = read_nonmem_csv(Path::new(&a[2]), None, opt("occ").as_deref()).unwrap();
    let mut init = model.default_params.clone();
    let o = FitOptions {
        method: EstimationMethod::FoceI,
        verbose: false,
        run_covariance_step: false,
        ..Default::default()
    };
    let i0 = Instant::now();
    let f = ferx_core::fit(&model, &pop, &init, &o).unwrap();
    init.theta = f.theta.clone();
    let tmpl = init.omega.clone();
    init.omega = OmegaMatrix::from_matrix_with_mask(
        f.omega.clone(),
        tmpl.eta_names,
        tmpl.diagonal,
        tmpl.free_mask,
    );
    if let (Some(t), Some(m)) = (init.omega_iov.clone(), f.omega_iov.clone()) {
        init.omega_iov =
            Some(OmegaMatrix::from_matrix_with_mask(m, t.eta_names, t.diagonal, t.free_mask));
    }
    init.sigma.values = f.sigma.clone();
    let ebes = nuts::Ebes {
        etas: f.subjects.iter().map(|s| s.eta.iter().copied().collect()).collect(),
        kappas: f
            .ebe_kappas
            .iter()
            .map(|s| s.iter().map(|k| k.iter().copied().collect()).collect())
            .collect(),
    };
    eprintln!(
        "focei {:.1}s ofv {:.3} theta {:?} omega_sd {:?} sigma {:?}",
        i0.elapsed().as_secs_f64(),
        f.ofv,
        f.theta,
        f.omega.diagonal().iter().map(|x| x.sqrt()).collect::<Vec<_>>(),
        f.sigma
    );
    let (what, seed) = (a[3].as_str(), a[4].parse::<u64>().unwrap());
    let i0 = Instant::now();
    let (summaries, gradients, divergent, non_centred) = if what == "bayes" {
        let o = FitOptions {
            method: EstimationMethod::Bayes,
            bayes_warmup: 1000,
            bayes_iters: 1000,
            bayes_chains: 4,
            bayes_seed: Some(seed),
            verbose: false,
            run_covariance_step: false,
            ..Default::default()
        };
        let r = bayes::run_bayes(&model, &pop, &init, &o).unwrap().bayes.unwrap();
        (r.summaries.clone(), 0, 0, vec![])
    } else {
        let metric = if what == "diag" { nuts::Metric::Diagonal } else { nuts::Metric::LowRank };
        let target_accept = opt("acc").map_or(0.8, |v| v.parse().unwrap());
        let o = nuts::NutsOptions { metric, target_accept, seed, ..Default::default() };
        let r = nuts::run_nuts(&model, &pop, &init, &ebes, &o).unwrap();
        let column = |i: usize| -> Vec<Vec<f64>> {
            r.chains.iter().map(|c| c.draws.iter().map(|d| d[i]).collect()).collect()
        };
        let s = (r.names.iter().enumerate())
            .map(|(i, name)| bayes::summarize_param(name, &column(i)))
            .collect();
        let sum = |f: fn(&nuts::ChainOut) -> u64| r.chains.iter().map(f).sum::<u64>();
        (s, sum(|c| c.gradients), sum(|c| c.divergent), r.non_centred)
    };
    println!(
        "{what} seed {seed}: {:.1} s, {gradients} gradients, {divergent} divergent, non-centred {non_centred:?}",
        i0.elapsed().as_secs_f64()
    );
    for s in &summaries {
        println!(
            "{:16} mean {:10.4} sd {:10.4} rhat {:.3} ess {:6.0}",
            s.name, s.mean, s.sd, s.rhat, s.ess_bulk
        );
    }
}
