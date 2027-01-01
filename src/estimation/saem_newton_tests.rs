//! The corrected statistics keep the posterior means of the plain ones, and vary less.

use super::*;
use crate::estimation::saem_balanced::{value, Balanced, Line, Score};
use crate::estimation::saem_hmc::Target;
use crate::parser::model_parser::parse_model_string;
use crate::types::{DoseEvent, EstimationMethod, FitOptions, Population, SaemKernel};

const MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.05
  sigma PROP ~ 0.04
  sigma ADD ~ 0.02

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ combined(PROP, ADD)
";

fn no_target(_: usize, _: &mut dyn FnMut(&Target)) {
    unreachable!("no jump")
}

fn subject() -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 8.0],
        observations: vec![4.1, 1.6],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        ..Default::default()
    }
}

/// The coordinates of `at` with their tables, and the score at a draw.
fn balanced(at: &Posterior, jumps: &[bool], target: &Target) -> (Balanced, Vec<Line>) {
    let lines = Line::all(at, jumps, target).expect("the lines have values");
    (Balanced::new(at, &lines).expect("balanced"), lines)
}

fn score_at(
    (b, lines): &(Balanced, Vec<Line>), z: &[f64], target: &Target, free: &[usize],
) -> Score {
    let g = target.nll_gradient(z, None).expect("a gradient").gradient;
    b.score(lines, z, &g, value(target, z, free), target, free).expect("a score")
}

/// By quadrature over a posterior that is not normal, for a coefficient that is not one: the
/// corrected statistics have the means of the plain ones, and a fraction of their variance.
#[test]
fn the_corrected_statistics_keep_their_means() {
    let model = parse_model_string(MODEL).expect("parses");
    let (s, p) = (subject(), &model.default_params);
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let target = Target::at(&model, &s, p, None, false);
    let lowest = target.nll(&at.mode);
    // z and zzᵀ, plain and corrected. (By parts the density at the grid's edge is left over: at ±7
    // the means are 7e-6 sd apart.)
    let n = 181;
    let (mut mass, mut plain, mut both) = (0.0, vec![[0.0; 2]; 5], vec![[0.0; 2]; 5]);
    for i in 0..n * n {
        let x = |i: usize| -11.0 + 22.0 * i as f64 / (n - 1) as f64;
        let z = &at.l * DVector::from_vec(vec![x(i % n), x(i / n)]);
        let z: Vec<f64> = z.iter().zip(&at.mode).map(|(a, b)| a + b).collect();
        let g = target.nll_gradient(&z, None).expect("a gradient").gradient;
        let w = (lowest - target.nll(&z)).exp();
        let c = Correction::of(&metric(&at, None), z.clone(), &DVector::from_vec(g), 0.7, 0.7, &[]);
        let stats = [z[0], z[1], z[0] * z[0], z[0] * z[1], z[1] * z[1]];
        let (m, o) = (&c.mean, &c.outer);
        let add = [m[0], m[1], o[(0, 0)], o[(0, 1)], o[(1, 1)]];
        mass += w;
        for (j, (s, a)) in stats.iter().zip(add).enumerate() {
            for (sum, v) in [(&mut plain[j], *s), (&mut both[j], s + a)] {
                sum[0] += w * v;
                sum[1] += w * v * v;
            }
        }
    }
    for (j, (a, b)) in plain.iter().zip(&both).enumerate() {
        let moments = |s: &[f64; 2]| (s[0] / mass, s[1] / mass - (s[0] / mass).powi(2));
        let ((m0, v0), (m1, v1)) = (moments(a), moments(b));
        assert!((m1 - m0).abs() < 1e-8 * v0.sqrt(), "statistic {j}: {m0} plain, {m1} corrected");
        // The measured ratios and a tenth: a wrong multiplier keeps the means and shows only here.
        let ratio = [0.228, 0.126, 0.465, 0.277, 0.094][j];
        assert!(v1 < 1.1 * ratio * v0, "statistic {j}: variance {v0} plain, {v1} corrected");
    }
}

/// A bolus whose lag carries a random effect makes the posterior jump, under a correlated Ω and
/// with observations just after the arrival. By quadrature over the plane every correction has mean
/// zero, the plain gradient has not.
#[test]
fn the_orbit_keeps_every_mean_across_a_jump() {
    let text = MODEL
        .replace("  theta TVV", "  theta TVLAG(1.2, 0.1, 5.0)\n  theta TVV")
        .replace(
            "  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.05\n",
            "  block_omega (ETA_CL, ETA_LAG) = [0.09, 0.05, 0.09]\n",
        )
        .replace("  V  = TVV * exp(ETA_V)", "  V  = TVV\n  ALAG = TVLAG * exp(ETA_LAG)")
        .replace("pk one_cpt_iv(cl=CL, v=V)", "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)")
        .replace("  sigma PROP ~ 0.04\n  sigma ADD ~ 0.02\n", "  sigma ADD ~ 4.0\n")
        .replace("DV ~ combined(PROP, ADD)", "DV ~ additive(ADD)");
    let model = parse_model_string(&text).expect("parses");
    let mut s = subject();
    s.obs_times = vec![1.0, 1.1, 1.2, 1.3, 1.45, 8.0];
    s.observations = vec![0.5, 1.0, 2.0, 3.0, 4.0, 1.6];
    s.obs_cmts = vec![1; 6];
    s.cens = vec![0; 6];
    let p = &model.default_params;
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let target = Target::at(&model, &s, p, None, false);
    let jumps = jumping_axes(&model, &s);
    assert_eq!(jumps, [false, true]);
    let balanced = balanced(&at, &jumps, &target);
    let lowest = target.nll(&at.mode);
    let (mut mass, mut mean) = (0.0, [0.0; 9]);
    const N: usize = 120;
    for i in 0..=N {
        let simpson = if i == 0 || i == N { 1.0 } else { 2.0 + 2.0 * (i % 2) as f64 };
        let z0 = -2.7 + 5.4 * i as f64 / N as f64;
        // Midpoints across the jump.
        for k in 0..4000 {
            let z = vec![z0, -2.7 + 4.5 * (k as f64 + 0.5) / 4000.0];
            let w = simpson * (lowest - target.nll(&z)).exp();
            if !(w > 1e-13) {
                continue;
            }
            let g = target.nll_gradient(&z, None).expect("a gradient").gradient;
            let score = score_at(&balanced, &z, &target, &[0]);
            let c = Balanced::correct(&balanced.0.metric(&at, None), z, score, 0.7, 0.7);
            let (e, o, v) = (&c.mean, &c.outer, &c.virial);
            let all = [e[0], e[1], o[(0, 0)], o[(0, 1)], o[(1, 1)], v[0], v[1], c.sigma[0], g[1]];
            mass += w;
            mean.iter_mut().zip(all).for_each(|(m, f)| *m += w * f);
        }
    }
    let mean: Vec<f64> = mean.iter().map(|m| m / mass).collect();
    println!("ORBIT means (the last is the plain gradient) {mean:?}");
    assert!(mean[..8].iter().all(|m| m.abs() < 2e-3), "{mean:?}");
    assert!(mean[8].abs() > 2e-2, "the fixture shows no jump: {mean:?}");
}

/// A lag's and a scale's effect that both move a jump, under a correlated Ω.
fn two_jumps() -> (CompiledModel, Subject) {
    let text = MODEL
        .replace("  theta TVV", "  theta TVLAG(1.2, 0.1, 5.0)\n  theta TVV")
        .replace(
            "  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.05\n",
            "  block_omega (ETA_CL, ETA_V, ETA_LAG) = [0.09, 0.03, 0.05, 0.05, 0.02, 0.09]\n",
        )
        .replace(
            "  V  = TVV * exp(ETA_V)",
            "  V  = TVV * exp(ETA_V)\n  ALAG = TVLAG * exp(ETA_LAG)",
        )
        .replace(
            "pk one_cpt_iv(cl=CL, v=V)",
            "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)\n[scaling]\n  \
             obs_scale = if (ETA_V > 0.05) 1.3 else 1.0",
        )
        .replace("  sigma PROP ~ 0.04\n  sigma ADD ~ 0.02\n", "  sigma ADD ~ 1.0\n")
        .replace("DV ~ combined(PROP, ADD)", "DV ~ additive(ADD)");
    let model = parse_model_string(&text).expect("parses");
    let mut s = subject();
    s.obs_times = vec![1.0, 1.2, 1.45, 8.0];
    s.observations = vec![0.5, 2.0, 4.0, 1.6];
    s.obs_cmts = vec![1; 4];
    s.cens = vec![0; 4];
    (model, s)
}

/// Two effects can move a jump, a lag's and a scale's, under a correlated Ω: by random points of
/// the prior every correction keeps its mean, and σ takes the average over the two effects, not
/// their sum, which would have the same mean and more noise.
#[test]
fn the_orbit_keeps_every_mean_with_two_jumping_effects() {
    let (model, s) = two_jumps();
    let p = &model.default_params;
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let target = Target::at(&model, &s, p, None, false);
    let jumps = jumping_axes(&model, &s);
    assert_eq!(jumps, [false, true, true]);
    let both = balanced(&at, &jumps, &target);
    let one = [[false, true, false], [false, false, true]].map(|j| balanced(&at, &j, &target));
    let lowest = target.nll(&at.mode);
    let correct = |b: &(Balanced, Vec<Line>), z: &[f64]| {
        let score = score_at(b, z, &target, &[0]);
        Balanced::correct(&b.0.metric(&at, None), z.to_vec(), score, 0.7, 0.7)
    };
    let (mut mass, mut mean, mut plain) = (0.0, [0.0; 13], 0.0);
    for i in 0..1 << 16 {
        // A Kronecker sequence under the prior, weighted by the likelihood.
        let x = DVector::from_fn(3, |j, _| {
            let a = [0.8191725133961645, 0.6710436067037893, 0.5497004779019703][j];
            crate::estimation::importance_sampling::inv_normal_cdf((a * (i as f64 + 0.5)).fract())
        });
        let z: Vec<f64> = (&p.omega.chol * x).iter().copied().collect();
        let zv = DVector::from_column_slice(&z);
        let w = (lowest - target.nll(&z) + 0.5 * zv.dot(&(&p.omega.inv * &zv))).exp();
        if !(w > 1e-12) {
            continue;
        }
        let c = correct(&both, &z);
        if i % 997 == 0 {
            let each = one.each_ref().map(|b| correct(b, &z).sigma[0]);
            let off = (c.sigma[0] - (each[0] + each[1]) / 2.0).abs();
            assert!(off.is_finite() && off < 1e-9, "sigma is not the average: off by {off}");
            plain += (each[0] - each[1]).abs();
        }
        let (e, o, v) = (&c.mean, &c.outer, &c.virial);
        let all = [
            e[0],
            e[1],
            e[2],
            o[(0, 0)],
            o[(0, 1)],
            o[(0, 2)],
            o[(1, 1)],
            o[(1, 2)],
            o[(2, 2)],
            v[0],
            v[1],
            v[2],
            c.sigma[0],
        ];
        mass += w;
        mean.iter_mut().zip(all).for_each(|(m, f)| *m += w * f);
    }
    let mean: Vec<f64> = mean.iter().map(|m| m / mass).collect();
    println!("ORBIT2 means {mean:?} spread {plain:e}");
    assert!(mean.iter().all(|m| m.abs() < 1e-2), "{mean:?}");
    assert!(plain > 1e-3, "the two effects give σ one correction: {plain}");
}

/// The move within the orbit is in detailed balance with the posterior: with respect to `du = q ds`
/// the flow from a point to another of its orbit is the flow back, exactly, for each of two jumping
/// effects under a correlated Ω, with tables from other parameters, as between two of their
/// renewals. The choice takes each point as often as its weight says.
#[test]
fn the_move_across_a_jump_is_in_detailed_balance() {
    let (model, s) = two_jumps();
    let p = &model.default_params;
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let target = Target::at(&model, &s, p, None, false);
    let mut before = p.clone();
    before.theta.iter_mut().for_each(|t| *t *= 1.1);
    let then = Posterior::at(&model, &s, &before, None, None, &FitOptions::default());
    let (then, by) = (then.expect("served"), Target::at(&model, &s, &before, None, false));
    let lines = Line::all(&then, &jumping_axes(&model, &s), &by).expect("the lines have values");
    let balanced = (Balanced::new(&at, &lines).expect("balanced"), lines);
    let lowest = target.nll(&at.mode);
    let orbits = |z: &[f64]| score_at(&balanced, z, &target, &[]).orbit;
    let (mut flows, mut crossings) = (0, 0);
    for i in 0..300 {
        let z: Vec<f64> = (0..3)
            .map(|j| {
                let a = [0.8191725133961645, 0.6710436067037893, 0.5497004779019703][j];
                at.mode[j] + 2.0 * at.l[(j, j)] * (2.0 * (a * (i as f64 + 0.5)).fract() - 1.0)
            })
            .collect();
        for (turn, (j, points)) in orbits(&z).into_iter().enumerate() {
            let total: f64 = points.iter().map(|p| p.1).sum();
            for &(by, weight) in &points[1..] {
                let mut there = z.clone();
                there[j] += by;
                let back = &orbits(&there)[turn].1;
                let near = |p: &&(f64, f64)| (p.0 + by).abs() < 1e-9;
                let home =
                    back.iter().skip(1).find(near).expect("the draw is in its point's orbit");
                let share = home.1 / back.iter().map(|p| p.1).sum::<f64>();
                let density = |z: &[f64]| {
                    (lowest - target.nll(z)).exp() / balanced.1[turn].density(z).at(z[turn + 1])
                };
                let (out, back) = (density(&z) * weight / total, density(&there) * share);
                assert!((out - back).abs() < 1e-9 * out.max(back), "{z:?} {j}: {out} and {back}");
                flows += 1;
                crossings += usize::from((target.nll(&z) - target.nll(&there)).abs() > 0.5);
            }
        }
    }
    assert!(flows > 1500 && crossings > 300, "{flows} flows, {crossings} over a step");

    let z = at.mode.clone();
    let score = score_at(&balanced, &z, &target, &[]);
    for (turn, (j, points)) in score.orbit.iter().enumerate() {
        let total: f64 = points.iter().map(|p| p.1).sum();
        for (by, weight) in points {
            let drawn = (0..10_000)
                .filter(|i| score.choose(turn + 2, (*i as f64 + 0.5) / 10_000.0) == (*j, *by));
            assert!((drawn.count() as f64 / 10_000.0 - weight / total).abs() < 2e-4);
        }
    }
}

/// With the move a long chain has the moments of a quadrature on a posterior in two pieces, and
/// changes the piece far more often.
#[test]
fn a_chain_that_moves_across_a_jump_samples_the_exact_posterior() {
    use crate::estimation::saem_hmc::{transition, Chain};
    use rand::{RngExt, SeedableRng};
    let text = MODEL.replace(
        "  pk one_cpt_iv(cl=CL, v=V)",
        "  pk one_cpt_iv(cl=CL, v=V)\n[scaling]\n  obs_scale = if (ETA_CL > 0) 0.5 else 1.0",
    );
    let model = parse_model_string(&text).expect("parses");
    let s = Subject { observations: vec![5.5, 2.75], ..subject() };
    let p = &model.default_params;
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let target = Target::at(&model, &s, p, None, false);
    let balanced = balanced(&at, &jumping_axes(&model, &s), &target);
    let of = |z: &[f64]| {
        let above = f64::from(u8::from(z[0] > 0.0));
        [z[0], z[1], z[0] * z[0], z[0] * z[1], z[1] * z[1], above]
    };
    let lowest = target.nll(&at.mode);
    let (mut mass, mut exact) = (0.0, [0.0; 6]);
    const N: usize = 400;
    for i in 0..N * N {
        // The step is at the edge of a cell.
        let x = |i: usize| -2.2 + 4.4 * (i as f64 + 0.5) / N as f64;
        let z = [x(i % N), x(i / N)];
        let w = (lowest - target.nll(&z)).exp();
        mass += w;
        exact.iter_mut().zip(of(&z)).for_each(|(e, f)| *e += w * f);
    }
    let run = |with: bool| {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3835);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
        let (mut crossed, mut batches) = (0, vec![[0.0; 6]; 50]);
        for k in 0..20_000 {
            let was = chain.z[0] > 0.0;
            transition(&mut chain, &at.l, &target, &mut rng).expect("a gradient");
            batches[k / 400].iter_mut().zip(of(&chain.z)).for_each(|(b, f)| *b += f / 400.0);
            if with {
                let score = score_at(&balanced, &chain.z, &target, &[]);
                let (j, by) = score.choose(k, rng.random());
                let mut z = chain.z.clone();
                z[j] += by;
                chain = Chain { nll: target.nll(&z), z, at: None };
            }
            crossed += usize::from((chain.z[0] > 0.0) != was);
        }
        (batches, crossed)
    };
    let (batches, crossed) = run(true);
    for (j, exact) in exact.iter().map(|e| e / mass).enumerate() {
        let n = batches.len() as f64;
        let mean = batches.iter().map(|b| b[j]).sum::<f64>() / n;
        let se =
            (batches.iter().map(|b| (b[j] - mean).powi(2)).sum::<f64>() / (n * (n - 1.0))).sqrt();
        println!("MOVE {j}: {mean:.5} exact {exact:.5} se {se:.5}");
        assert!((mean - exact).abs() < 4.0 * se, "statistic {j}: {mean}, exact {exact}, se {se}");
    }
    let alone = run(false).1;
    println!("MOVE crossings {crossed}, {alone} without");
    assert!(crossed > 2 * alone, "{crossed} crossings with the move, {alone} without");
}

/// The tables across the jumps are made anew when the iterations of the phase have doubled.
#[test]
fn the_tables_are_renewed_at_doubling_iterations() {
    let model = parse_model_string(MODEL).expect("parses");
    let mut newton = Newton::new(&model, &[subject()]);
    let exploration = (1..=150).filter(|k| k % 5 == 0).map(|k| (k, k));
    let averaging = [1, 14, 28, 42, 56, 70, 112, 168, 224].map(|k| (150 + k, k));
    let made = exploration.chain(averaging).filter(|&(_, k)| {
        newton.lines = vec![Some(None)];
        newton.renew(k);
        newton.lines.is_empty()
    });
    let made: Vec<usize> = made.map(|m| m.0).collect();
    assert_eq!(made, [5, 10, 20, 40, 80, 151, 164, 178, 206, 262, 374]);
}

/// A whole fit of twenty copies of a subject whose posterior is in two halves, with ω² at the
/// maximum known by quadrature. Without the move no chain changes sides, and in twenty fits ω² ended
/// 69 % too high and 73 % too low; with it the root mean square is 18 % here, against 73 %.
#[test]
fn a_fit_across_a_jump_ends_near_the_exact_omega() {
    let text = MODEL
        .replace("TVCL(3.0, 0.5, 30.0)", "TVCL(4.5, 0.5, 30.0) FIX")
        .replace("TVV(20.0, 2.0, 200.0)", "TVV(10.0, 1.0, 200.0) FIX")
        .replace("ETA_CL ~ 0.09", "ETA_CL ~ 0.1")
        .replace("ETA_V ~ 0.05", "ETA_V ~ 0.3")
        .replace("PROP ~ 0.04", "PROP ~ 0.04 FIX")
        .replace("ADD ~ 0.02", "ADD ~ 0.02 FIX")
        .replace(
            "  pk one_cpt_iv(cl=CL, v=V)",
            "  pk one_cpt_iv(cl=CL, v=V)\n[scaling]\n  obs_scale = if (ETA_CL > 0) 0.5 else 1.0",
        );
    let model = parse_model_string(&text).expect("parses");
    let one = |i: usize| Subject { id: format!("{i}"), observations: vec![6.0, 1.5], ..subject() };
    let population = Population {
        subjects: (1..=20).map(one).collect(),
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let off = (1..=4).flat_map(|seed| {
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: SaemKernel::HMC,
            saem_seed: Some(seed),
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let r = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        [r.omega[(0, 0)] / 0.17291 - 1.0, r.omega[(1, 1)] / 0.45237 - 1.0]
    });
    let off: Vec<f64> = off.collect();
    let rms = (off.iter().map(|x| x * x).sum::<f64>() / off.len() as f64).sqrt();
    println!("ACROSS {rms} {off:?}");
    // 15 groups of four seeds: 0.08 to 0.28 with the move, 0.62 to 0.78 without.
    assert!(rms < 0.45, "{off:?}");
}

/// A move of an occasion's effect leaves θ and η as they are, from which a kept solve is known to
/// hold: in a test build the kernel checks that a kept solve is the one at the chain's state.
#[test]
fn a_move_of_an_occasions_effect_drops_the_kept_solve() {
    let text = MODEL
        .replace("  theta TVV", "  theta TVLAG(1.2, 0.1, 5.0)\n  theta TVV")
        .replace("  omega ETA_V ~ 0.05\n", "  omega ETA_LAG ~ 0.05\n  kappa KAPPA_LAG ~ 0.05\n")
        .replace("  V  = TVV * exp(ETA_V)", "  V  = TVV\n  ALAG = TVLAG * exp(ETA_LAG + KAPPA_LAG)")
        .replace("pk one_cpt_iv(cl=CL, v=V)", "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)");
    let model = parse_model_string(&text).expect("parses");
    let one = |i: usize| Subject {
        id: format!("{i}"),
        doses: [0.0, 100.0].map(|t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).to_vec(),
        obs_times: vec![1.0, 1.5, 8.0, 101.0, 101.5, 108.0],
        observations: vec![0.3, 4.5, 1.6 + 0.1 * i as f64, 0.2, 4.1, 1.5],
        obs_cmts: vec![1; 6],
        cens: vec![0; 6],
        occasions: vec![1, 1, 1, 2, 2, 2],
        dose_occasions: vec![1, 2],
        ..Default::default()
    };
    let population = Population {
        subjects: (0..5).map(one).collect(),
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let options = FitOptions {
        method: EstimationMethod::Saem,
        saem_kernel: SaemKernel::HMC,
        saem_n_exploration: 40,
        saem_n_convergence: 40,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let r = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
    assert_eq!(r.saem_n_subjects_hmc, Some(5));
}

/// The same for the score in every `ln σ`, under each residual error: no code of the correction
/// knows which one it is.
#[test]
fn the_corrected_sigma_score_keeps_its_mean() {
    let error = |line: &str| MODEL.replace("DV ~ combined(PROP, ADD)", line);
    let one = |line: &str| error(line).replace("  sigma ADD ~ 0.02\n", "");
    let combined = MODEL.to_string();
    let with_theta = |text: String, theta: &str| {
        text.replace("  omega ETA_CL", &format!("  theta {theta}\n  omega ETA_CL"))
    };
    let magnitude = one("DV ~ proportional(PROP * exp(TH_W * TIME))");
    let serial = error("DV ~ combined(PROP, ADD)\n  correlation ar1(RHO) by ARM")
        + "[covariates]\n  ARM continuous\n";
    let block = combined.replace(
        "  sigma PROP ~ 0.04\n  sigma ADD ~ 0.02\n",
        "  block_sigma (PROP, ADD) = [0.04, 0.01, 0.02]\n",
    );
    let by_eta = one("DV ~ proportional(PROP)\n  iiv_on_ruv = ETA_R")
        .replace("  omega ETA_CL ~ 0.09\n", "  omega ETA_R ~ 0.06\n")
        .replace("TVCL * exp(ETA_CL)", "TVCL");
    let endpoints = error("CMT=1: DV ~ proportional(PROP)\n  CMT=2: DV ~ additive(ADD)").replace(
        "  pk one_cpt_iv(cl=CL, v=V)\n",
        "  ode(obs_cmt=central, states=[central, effect])\n[odes]\n  d/dt(central) = -CL / V * central\n  \
         d/dt(effect) = 0.5 * (central / V - effect)\n[scaling]\n  y[CMT=1] = central / V\n  \
         y[CMT=2] = effect\n",
    );
    for (label, text, bound) in [
        ("additive", one("DV ~ additive(PROP)"), &[0.11][..]),
        ("proportional", one("DV ~ proportional(PROP)"), &[0.08][..]),
        ("combined", combined.clone(), &[0.09, 0.44][..]),
        ("log", one("log(DV) ~ additive(PROP)"), &[0.09][..]),
        ("log, combined", error("log(DV) ~ combined(PROP, ADD)"), &[0.09, 0.59][..]),
        ("censored", combined.clone() + "[fit_options]\n  bloq_method = m3\n", &[0.10, 0.15][..]),
        ("magnitude", with_theta(magnitude, "TH_W(0.05, -1.0, 1.0)"), &[0.10][..]),
        ("correlated in time", with_theta(serial, "RHO(0.5, -0.9, 0.9)"), &[0.09, 0.46][..]),
        ("correlated", block, &[0.09, 0.32][..]),
        ("random effect on σ", by_eta, &[0.17][..]),
        ("endpoints", endpoints, &[0.10, 0.16][..]),
    ] {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        let (mut s, p) = (subject(), &model.default_params);
        s.obs_times = vec![1.0, 4.0, 8.0];
        s.observations = vec![4.1, 2.9, 1.6];
        s.covariates = [("ARM".to_string(), 1.0)].into();
        (s.obs_cmts, s.cens) = (vec![1; 3], vec![0, 0, i8::from(label == "censored")]);
        if label == "endpoints" {
            s.obs_cmts[1] = 2;
        }
        if model.log_transform {
            s.observations.iter_mut().for_each(|y| *y = y.ln());
        }
        s.obs_rgroup = crate::stats::residual_error::residual_groups(&model, &s);
        let free: Vec<usize> = (0..p.sigma.values.len()).collect();
        let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default())
            .unwrap_or_else(|| panic!("{label}: no posterior"));
        let curves = sigma_curves(&model, &s, p, &at, &free, None).expect(label);
        let target = Target::at(&model, &s, p, None, false);
        let (centre, lowest) = (metric(&at, None), target.nll(&at.mode));
        let n = 81;
        let (mut mass, mut sums) = (0.0, vec![[0.0; 4]; free.len()]);
        for i in 0..n * n {
            let x = |i: usize| -10.0 + 20.0 * i as f64 / (n - 1) as f64;
            let z = &at.l * DVector::from_vec(vec![x(i % n), x(i / n)]);
            let z: Vec<f64> = z.iter().zip(&at.mode).map(|(a, b)| a + b).collect();
            let w = (lowest - target.nll(&z)).exp();
            let g = DVector::from_vec(target.nll_gradient(&z, None).expect(label).gradient);
            let c = Correction::of(&centre, z.clone(), &g, 0.7, 0.7, &curves);
            let preds = crate::pk::compute_predictions_with_tv(&model, &s, &p.theta, &z);
            #[rustfmt::skip]
            let score = crate::estimation::fixed_eta_gradient::sigma_score_info(
                &model, &s, &p.theta, &z, &preds, &p.sigma.values, &free,
            );
            mass += w;
            for (k, (sum, plain)) in sums.iter_mut().zip(&score.grad).enumerate() {
                let v = plain + c.sigma[k] * 2.0 * p.sigma.values[k].powi(2);
                for (sum, v) in sum.iter_mut().zip([*plain, plain * plain, v, v * v]) {
                    *sum += w * v;
                }
            }
        }
        for (k, [a, aa, b, bb]) in sums.into_iter().enumerate() {
            let (v0, v1) = (aa / mass - (a / mass).powi(2), bb / mass - (b / mass).powi(2));
            let off = (b - a) / mass / v0.sqrt();
            println!("SIGMA {label} {k}: off {off:.1e} sd, variance x{:.3}", v1 / v0);
            assert!(off.abs() < 1e-6, "{label}, σ {k}: the mean moved by {off} sd");
            assert!(v1 < bound[k] * v0, "{label}, σ {k}: variance {v0} plain, {v1} corrected");
        }
    }
}

/// For one σ of a proportional error the step is the average of the mean squared residuals; a σ
/// that would leave its bounds stops there, and the other takes the step it takes with that one
/// held.
#[test]
fn the_sigma_step_averages_and_keeps_the_bounds() {
    use crate::estimation::saem::sigma_scoring_step;
    let step = |text: &str, room: f64, free: &[usize]| {
        let model = parse_model_string(text).expect("parses");
        let (s, p) = (subject(), &model.default_params);
        let preds = crate::pk::compute_predictions_with_tv(&model, &s, &p.theta, &[0.2, -0.1]);
        let sum = crate::estimation::fixed_eta_gradient::sigma_score_info(
            &model,
            &s,
            &p.theta,
            &[0.2, -0.1],
            &preds,
            &p.sigma.values,
            free,
        );
        let mut log_sigma: Vec<f64> = p.sigma.values.iter().map(|v| v.ln()).collect();
        // `room` is what the second σ has on either side.
        let mut bounds: (Vec<f64>, Vec<f64>) =
            (vec![-20.0; log_sigma.len()], vec![5.0; log_sigma.len()]);
        if let Some(s) = log_sigma.get(1) {
            (bounds.0[1], bounds.1[1]) = (s - room, s + room);
        }
        sigma_scoring_step(&mut log_sigma, (&bounds.0, &bounds.1), free, &sum, 0.3, &|_| 0.0);
        (log_sigma, preds, p.sigma.values.clone())
    };
    let one = MODEL
        .replace("  sigma ADD ~ 0.02\n", "")
        .replace("combined(PROP, ADD)", "proportional(PROP)");
    let (log_sigma, preds, before) = step(&one, 9.0, &[0]);
    let y = subject().observations;
    let squares = y.iter().zip(&preds).map(|(y, f)| (y / f - 1.0).powi(2));
    let want = 0.7 * before[0].powi(2) + 0.3 * squares.sum::<f64>() / 2.0;
    let got = (2.0 * log_sigma[0]).exp();
    assert!((got / want - 1.0).abs() < 1e-9, "{got} for {want}");

    let (free, held) = (step(MODEL, 9.0, &[0, 1]).0, step(MODEL, 1e-9, &[0, 1]).0);
    let alone = step(MODEL, 9.0, &[0]).0;
    assert!((free[1] - alone[1]).abs() > 1e-3 && (free[0] - alone[0]).abs() > 1e-3);
    assert!((held[0] - alone[0]).abs() < 1e-6, "{held:?} for {alone:?}, {free:?} with room");
}

/// Centring and scaling the draws of an η turns their corrections into those of the posterior
/// moved the same way.
#[test]
fn a_moved_eta_moves_its_corrections() {
    let l = DMatrix::from_row_slice(2, 2, &[0.3, 0.0, 0.1, 0.2]);
    let (mode, z, g) = ([0.4, -0.2], [0.9, 0.3], [1.5, -0.7]);
    let of = |shift: f64, a: f64| {
        let moved = |v: &[f64; 2]| vec![v[0], (v[1] - shift) * a];
        let scale = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, a]));
        let prior = DMatrix::zeros(2, 2);
        let (l, h) = (&scale * &l, prior.clone());
        let at = Posterior { mode: moved(&mode), h, l, laplace: true, prior, others: Vec::new() };
        let g = DVector::from_vec(vec![g[0], g[1] / a]);
        Correction::of(&metric(&at, None), moved(&z), &g, 0.6, 0.6, &[])
    };
    let (mut newton, _) = one(1.0, 0.0);
    for (shift, a) in [(0.25, 1.0), (0.0, 1.3)] {
        newton.draws = vec![Some(of(0.0, 1.0))];
        newton.outer = [of(0.0, 1.0).outer, DMatrix::zeros(0, 0)];
        newton.moves = vec![(Some((1, 0.5)), 1)];
        newton.recentred(1, shift);
        newton.rescaled(1, a);
        assert_eq!(newton.take_move(0), Some((1, 0.5 * a)), "the point it goes to moves too");
        let (got, want) = (newton.draws[0].as_ref().unwrap(), of(shift, a));
        assert!(
            (&got.outer - &want.outer).amax() < 1e-14 && (&got.mean - &want.mean).amax() < 1e-14
        );
        let averaged = if a == 1.0 { of(0.0, 1.0).outer } else { want.outer };
        assert!((&newton.outer[0] - averaged).amax() < 1e-14);
    }
}

/// By quadrature, for random effects of other distributions and in a class of a mixture: every
/// correction has mean zero.
#[test]
fn the_corrections_have_mean_zero_whatever_the_distribution() {
    let one_eta = MODEL.replace("  omega ETA_V ~ 0.05\n", "").replace("TVV * exp(ETA_V)", "TVV");
    let real =
        |kind: &str| one_eta.replace("ETA_CL ~ 0.09", &format!("ETA_CL ~ 0.09 density {kind}"));
    let positive = |kind: &str| real(kind).replace("TVCL * exp(ETA_CL)", "TVCL * ETA_CL");
    let unit = |kind: &str| real(kind).replace("TVCL * exp(ETA_CL)", "TVCL * 2 * ETA_CL");
    let mixture = one_eta
        .replace("  omega", "  theta TVCL2(9.0, 0.5, 60.0)\n  theta P1(0.4, -9.0, 9.0)\n  omega")
        .replace(
            "TVCL * exp(ETA_CL)",
            "if (MIXNUM == 1) TVCL * exp(ETA_CL) else TVCL2 * exp(ETA_CL)",
        )
        + "[mixture]\n  nsub = 2\n  logit(1) = P1\n";
    for (label, text) in [
        ("normal", one_eta.clone()),
        ("t", real("t(NU)").replace("  omega", "  theta NU(4.0, 2.1, 50.0)\n  omega")),
        ("laplace", real("laplace")),
        ("cauchy", real("cauchy")),
        ("gumbel", real("gumbel")),
        ("epanechnikov", real("epanechnikov")),
        ("semicircle", real("semicircle")),
        ("gamma", positive("gamma")),
        ("lognormal_mean", positive("lognormal_mean")),
        ("beta", unit("beta(MU)").replace("  omega", "  theta MU(0.5, 0.01, 0.99)\n  omega")),
        ("mixture", mixture),
    ] {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        let (s, p) = (subject(), &model.default_params);
        for class in 1..=if label == "mixture" { 2 } else { 1 } {
            let _class = crate::parser::model_parser::MixtureClassGuard::enter(class);
            let at = match label {
                // The mode is on the kink or beside it, and may count as none. Any centre will do,
                // here where a chain may stand, with a gradient far from zero.
                "laplace" => Posterior::around(&model, &s, p, vec![0.15]),
                _ => Posterior::at(&model, &s, p, None, None, &FitOptions::default()),
            };
            let at = at.unwrap_or_else(|| panic!("{label}: no posterior"));
            let target = Target::at(&model, &s, p, None, false);
            let (centre, lowest) = (metric(&at, None), target.nll(&at.mode));
            let (mut mass, mut sums, mut squares) = (0.0, [0.0; 3], [0.0; 3]);
            // Midpoints, so that a kink is none of them, in a variable that reaches the tails.
            let sd = at.l[(0, 0)];
            let n = 40_000;
            for i in 0..n {
                let t = -12.0 + 24.0 * (i as f64 + 0.5) / n as f64;
                let z = vec![at.mode[0] + sd * t.sinh() / 10.0];
                let w = (lowest - target.nll(&z)).exp() * t.cosh();
                if w == 0.0 {
                    continue;
                }
                let g =
                    target.nll_gradient(&z, None).unwrap_or_else(|| panic!("{label}: at {z:?}"));
                let c = Correction::of(&centre, z, &DVector::from_vec(g.gradient), 0.7, 0.7, &[]);
                let own = [c.mean[0], c.outer[(0, 0)], c.virial[0]];
                mass += w;
                for (j, v) in own.into_iter().enumerate() {
                    sums[j] += w * v;
                    squares[j] += w * v * v;
                }
            }
            for j in 0..3 {
                let off = sums[j] / mass / (squares[j] / mass).sqrt();
                println!("DENSITY {label} {class} {j}: {off:.1e}");
                // The gradient jumps at a kink, or is infinite at an edge, inside one cell.
                let bound = match label {
                    "laplace" | "epanechnikov" => 1e-4,
                    "semicircle" => 1e-3,
                    _ => 1e-5,
                };
                assert!(off.abs() < bound, "{label}, class {class}, correction {j}: mean {off} sd");
            }
        }
    }
}

/// A σ far below the other, with a correction made when it was not: the step stays that of scoring
/// in the variances, and does not grow as the variance falls.
#[test]
fn the_sigma_step_has_no_scale_of_its_own_near_the_floor() {
    use crate::estimation::saem::sigma_scoring_step;
    let info = [900.0, 5.0, 5.0, 0.2];
    let step = |small: f64| {
        // Score and information per variance held, the second σ `small` times what it was.
        let v = [0.02, 0.04 * small * small];
        let per_log = |a: usize| 2.0 * v[a];
        let of_v = |a: usize| 1.0 / (2.0 * [0.02, 0.04][a]);
        let sum = crate::estimation::mstep_newton::ValueGradInfo {
            val: 0.0,
            grad: vec![3.0 * of_v(0) * per_log(0), -0.5 * of_v(1) * per_log(1)],
            info: (0..4)
                .map(|i| info[i] * of_v(i / 2) * of_v(i % 2) * per_log(i / 2) * per_log(i % 2))
                .collect(),
        };
        let mut s: Vec<f64> = v.iter().map(|v| 0.5 * v.ln()).collect();
        sigma_scoring_step(&mut s, (&[-20.0; 2], &[5.0; 2]), &[0, 1], &sum, 0.2, &|_| 0.0);
        [(2.0 * s[0]).exp() - v[0], (2.0 * s[1]).exp() - v[1]]
    };
    let (large, tiny) = (step(1.0), step(1e-3));
    for a in 0..2 {
        assert!((tiny[a] / large[a] - 1.0).abs() < 1e-6, "{tiny:?} for {large:?}");
    }
}

/// A subject without a gradient once has no correction from then on.
#[test]
fn a_subject_that_lost_its_gradient_stays_plain() {
    let (mut newton, at) = one(1.0, 0.0);
    let mut draw = |made: Option<(Vec<f64>, Vec<f64>)>| {
        newton.draw(
            &at,
            true,
            |i| i,
            |_, _| None,
            |_, _| None,
            |_| made.clone(),
            (&no_target, &[]),
            |_, _, _, _| unreachable!("no jump"),
            |_| 0.0,
        );
        newton.means(&[vec![0.0]])[0][0]
    };
    let made = |z: f64| Some((vec![z], vec![z]));
    draw(made(0.4));
    assert_ne!(draw(made(0.5)), 0.0);
    assert_eq!(draw(None), 0.0);
    assert_eq!(draw(made(0.3)), 0.0);
}

/// The same for random effects that share a distribution.
#[test]
fn the_corrections_of_a_block_have_mean_zero() {
    let block = |kind: &str| {
        MODEL.replace(
            "  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.05\n",
            &format!("  block_omega (ETA_CL, ETA_V) = [0.09, 0.03, 0.05] density {kind}\n"),
        )
    };
    let with_nu =
        |text: String| text.replace("  block_omega", "  theta NU(5.0, 2.1, 50.0)\n  block_omega");
    let positive =
        |text: String| text.replace("exp(ETA_CL)", "ETA_CL").replace("exp(ETA_V)", "ETA_V");
    let copula = "copula(ETA_CL = gamma, ETA_V = t(NU))";
    for (label, text) in [
        ("t", with_nu(block("t(NU)"))),
        ("log-normal", positive(block("lognormal_mean"))),
        ("copula", with_nu(block(copula)).replace("exp(ETA_CL)", "ETA_CL")),
    ] {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        let (s, p) = (subject(), &model.default_params);
        let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default())
            .unwrap_or_else(|| panic!("{label}: no posterior"));
        let target = Target::at(&model, &s, p, None, false);
        let (centre, lowest) = (metric(&at, None), target.nll(&at.mode));
        let n = 221;
        let (mut mass, mut sums, mut squares) = (0.0, [0.0; 5], [0.0; 5]);
        for i in 0..n * n {
            // In a variable that reaches a polynomial tail.
            let t = |i: usize| -7.0 + 14.0 * i as f64 / (n - 1) as f64;
            let (a, b) = (t(i % n), t(i / n));
            let z = &at.l * DVector::from_vec(vec![a.sinh(), b.sinh()]);
            let z: Vec<f64> = z.iter().zip(&at.mode).map(|(a, b)| a + b).collect();
            let w = (lowest - target.nll(&z)).exp() * a.cosh() * b.cosh();
            if w == 0.0 {
                continue;
            }
            let g = target.nll_gradient(&z, None).expect(label).gradient;
            let c = Correction::of(&centre, z, &DVector::from_vec(g), 0.7, 0.7, &[]);
            let (e, o) = (&c.mean, &c.outer);
            let own = [e[0], e[1], o[(0, 0)], o[(0, 1)], o[(1, 1)]];
            mass += w;
            for (j, v) in own.into_iter().enumerate() {
                sums[j] += w * v;
                squares[j] += w * v * v;
            }
        }
        for j in 0..5 {
            let off = sums[j] / mass / (squares[j] / mass).sqrt();
            assert!(off.abs() < 1e-5, "{label}, correction {j}: mean {off} sd");
        }
    }
}

/// One gain for every entry.
fn steady(gain: f64, n_eta: usize, n_kappa: usize) -> [DMatrix<f64>; 2] {
    [n_eta, n_kappa].map(|n| DMatrix::from_element(n, n, gain))
}

/// One subject with a posterior of width `sd` about `mode`.
fn one(sd: f64, mode: f64) -> (Newton, [Option<Posterior>; 1]) {
    let of = |v: f64| DMatrix::from_element(1, 1, v);
    let (h, l, prior) = (of(sd.powi(-2)), of(sd), of(0.0));
    let at = [Some(Posterior { mode: vec![mode], h, l, laplace: true, prior, others: Vec::new() })];
    let newton = Newton {
        smooth: vec![true],
        jumps: vec![Vec::new()],
        steep: vec![(0.0, 0.0)],
        draws: vec![],
        outer: Default::default(),
        curves: vec![],
        last: vec![(false, vec![])],
        changes: [vec![[0.0; 3]; 1], vec![]],
        used: [1, 0].map(|n| DMatrix::from_element(n, n, 1.0)),
        gain: [1, 0].map(|n| DMatrix::from_element(n, n, 1.0)),
        balanced: vec![],
        lines: vec![],
        lines_from: 0,
        moves: vec![(None, 0)],
        blocks: vec![vec![]],
    };
    (newton, at)
}

/// The coefficient of a draw comes from the draws before it, however steep the draw itself is; the
/// first has none, and stays plain.
#[test]
fn a_draw_is_not_in_its_own_coefficient() {
    let (mut newton, at) = one(1.0, 0.0);
    let mut mean = |g: f64, averaging: bool| {
        newton.draw(
            &at,
            averaging,
            |i| i,
            |_, _| None,
            |_, _| None,
            |_| Some((vec![0.0], vec![g])),
            (&no_target, &[]),
            |_, _, _, _| unreachable!("no jump"),
            |_| 0.0,
        );
        newton.means(&[vec![0.0]])[0][0]
    };
    assert_eq!(mean(2.0, true), 0.0, "no draw before it");
    assert_eq!(mean(2.0, false), -2.0 / 4.0, "in the exploration too");
    assert_eq!(mean(10.0, true), -10.0 * 2.0 / 8.0);
    assert_eq!(mean(1.0, true), -3.0 / 108.0);
    let (mut newton, at) = one(1.0, 0.0);
    for g in [0.5, 2.0] {
        newton.draw(
            &at,
            true,
            |i| i,
            |_, _| None,
            |_, _| None,
            |_| Some((vec![0.0], vec![g])),
            (&no_target, &[]),
            |_, _, _, _| unreachable!("no jump"),
            |_| 0.0,
        );
    }
    assert_eq!(newton.means(&[vec![0.0]])[0][0], -2.0, "never above one, four here");
}

/// A posterior with walls three standard deviations out that the exploration never met, one of 50
/// subjects (as `tte_gompertz` gave it). The chain goes from wall to wall as the averaging begins:
/// the coefficient falls with the first visit, and ω² recovers. With the exploration's coefficient
/// every visit weighs as much as the first, and ω² stays at half.
#[test]
fn a_wall_met_late_does_not_take_omega_down() {
    let (sd, mode, omega) = (0.227, 0.1, 0.07);
    let (mut newton, at) = one(sd, mode);
    for k in 0..130 {
        let white = if k % 2 == 0 { 1.0 } else { -1.0 };
        newton.draw(
            &at,
            false,
            |i| i,
            |_, _| None,
            |_, _| None,
            |_| Some((vec![mode + sd * white], vec![white / sd])),
            (&no_target, &[]),
            |_, _, _, _| unreachable!("no jump"),
            |_| 0.0,
        );
    }
    let plain = DMatrix::from_element(1, 1, omega);
    let (mut coefficients, mut corrected) = (vec![], vec![]);
    for k in 1..=6 {
        let side = if k % 2 == 0 { -1.0 } else { 1.0 };
        newton.draw(
            &at,
            true,
            |i| i,
            |_, _| None,
            |_, _| None,
            |_| Some((vec![0.75 * side], vec![10.0 * side / sd])),
            (&no_target, &[]),
            |_, _, _, _| unreachable!("no jump"),
            |_| 0.0,
        );
        newton.average(
            &steady(f64::from(k).powf(-0.6), 1, 0),
            |_, _, _| true,
            &DMatrix::from_element(1, 1, 50),
        );
        coefficients.push(newton.means(&[vec![0.0]])[0][0] / (-10.0 * sd * side));
        corrected.push(newton.second_moment(0, &plain, &DMatrix::from_element(1, 1, true))[(0, 0)]);
    }
    assert!((coefficients[0] - 1.0).abs() < 1e-12, "the first visit is a surprise");
    assert!(coefficients[1] < 0.6 && coefficients.is_sorted_by(|a, b| a > b), "{coefficients:?}");
    assert!(corrected[0] < 0.6 * omega, "premise: a visit weighs, {corrected:?}");
    assert!(corrected[5] > 0.75 * omega && corrected.is_sorted(), "{corrected:?}");
}

/// The corrections of the second moments are averaged like those, each level over its own blocks and
/// count, and used while Ω, its free entries only, stays a covariance.
#[test]
fn the_averaged_second_moment_is_corrected_where_omega_stays_a_covariance() {
    let draw = |outer: [f64; 3], cross: f64| {
        let mut outer = DMatrix::from_diagonal(&DVector::from_row_slice(&outer));
        (outer[(0, 1)], outer[(1, 0)]) = (cross, cross);
        Some(Correction {
            mean: DVector::zeros(3),
            outer,
            sigma: vec![],
            to_c: 1.0,
            virial: DVector::zeros(3),
        })
    };
    let (mut newton, _) = one(1.0, 0.0);
    let free = |n: usize| DMatrix::from_element(n, n, true);
    // Two subjects, one η and two occasions of one κ each.
    newton.draws = vec![draw([-0.4, 0.1, 0.3], 0.0), None];
    // Each of two occasions.
    newton.blocks = vec![vec![(vec![0], 1), (vec![0], 2)]; 2];
    newton.used = steady(1.0, 1, 1);
    newton.average(&steady(1.0, 1, 1), |_, _, _| true, &DMatrix::from_element(1, 1, 2));
    let of = |v: f64| DMatrix::from_element(1, 1, v);
    let near = |a: &DMatrix<f64>, b: f64| (a[(0, 0)] - b).abs() < 1e-15;
    assert!(near(&newton.second_moment(0, &of(1.0), &free(1)), 0.8));
    assert!(near(&newton.second_moment(1, &of(1.0), &free(1)), 1.1));
    assert!(near(&newton.second_moment(0, &of(0.1), &free(1)), 0.1), "no covariance: plain");
    newton.draws = vec![None, None];
    newton.average(&steady(0.25, 1, 1), |_, _, _| true, &DMatrix::from_element(1, 1, 2));
    assert!(near(&newton.second_moment(0, &of(0.2), &free(1)), 0.05), "the average decides");
    // Nested levels: a block holds one level's κ, and an entry averages over the blocks with it.
    newton.draws = vec![draw([-0.4, 0.1, 0.3], 0.0), None];
    newton.blocks = vec![vec![(vec![0], 1), (vec![1], 2)], vec![(vec![0], 1)]];
    newton.used = steady(1.0, 1, 2);
    newton.average(&steady(1.0, 1, 2), |_, _, _| true, &DMatrix::from_element(1, 1, 2));
    let nested = newton.second_moment(1, &DMatrix::identity(2, 2), &free(2));
    assert!((nested - DMatrix::from_diagonal(&DVector::from_vec(vec![1.05, 1.3]))).amax() < 1e-15);

    // A subject whose class has an Ω of its own is not in the common one's average.
    newton.draws = vec![draw([-0.4, 0.0, 0.0], 0.0), draw([-0.2, 0.0, 0.0], 0.0)];
    newton.blocks = vec![vec![]; 2];
    newton.used = steady(1.0, 1, 0);
    newton.average(&steady(1.0, 1, 0), |i, _, _| i == 0, &DMatrix::from_element(1, 1, 1));
    assert!(near(&newton.second_moment(0, &of(1.0), &free(1)), 0.6));
    assert_eq!((newton.product(0, (0, 0)), newton.product(1, (0, 0))), (-0.4, -0.2));

    // An off-diagonal entry that Ω does not have decides nothing.
    newton.draws = vec![draw([0.0, 0.0, 0.0], 3.0)];
    newton.used = steady(1.0, 3, 0);
    newton.average(&steady(1.0, 3, 0), |_, _, _| true, &DMatrix::from_element(3, 3, 1));
    let plain = DMatrix::identity(3, 3);
    assert_eq!(
        newton.second_moment(0, &plain, &DMatrix::from_fn(3, 3, |i, j| i == j))[(0, 1)],
        3.0
    );
    assert_eq!(newton.second_moment(0, &plain, &free(3)), plain);
}

/// Which of CL's and V's effects the statistics take to jump: those a step or a lag reads, both
/// where that cannot be told, and then, as with a cut density, the statistics stay plain.
#[test]
fn the_statistics_know_where_the_likelihood_jumps() {
    let iv = "[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)";
    let with = |more: &str, structural: &str| {
        MODEL.replace("  V  = TVV", &format!("{more}\n  V  = TVV")).replace(iv, structural)
    };
    let iv_lag = "[structural_model]\n  pk one_cpt_iv(cl=CL, v=V, lagtime=LAGTIME)";
    let scaled = |line: &str| format!("[scaling]\n  {line}\n{iv}");
    let ode = |rhs: &str| {
        let head = "[structural_model]\n  ode(obs_cmt=central, states=[central])\n[odes]\n";
        format!("{head}  d/dt(central) = {rhs}\n")
    };
    let branch = |on: &str| format!("  if ({on}) {{\n    S = 2.0\n  }} else {{\n    S = 1.0\n  }}");
    let iv_f = "[structural_model]\n  pk one_cpt_iv(cl=CL, v=V, f=S)";
    let covariate = with(&branch("WT > 70"), iv_f) + "[covariates]\n  WT continuous\n";
    // Per effect `J` where it jumps; "plain" where nothing is corrected.
    let cases = [
        ("smooth", MODEL.to_string(), "--"),
        ("density", MODEL.replace("~ 0.09", "~ 0.09 density laplace"), "--"),
        ("cut", MODEL.replace("~ 0.09", "~ 0.09 density truncated(laplace, -1, 2)"), "plain"),
        ("a lag with a random effect", with("  LAGTIME = 0.5 * exp(ETA_V)", iv_lag), "-J"),
        ("a lag without one", with("  LAGTIME = 0.5", iv_lag), "--"),
        ("condition on a random effect", with(&branch("ETA_CL > 0.1"), iv_f), "J-"),
        ("condition on a covariate", covariate, "--"),
        ("remainder", with("  S = 1 + (CL mod 2)", iv_f), "JJ"),
        ("scale", with("", &scaled("obs_scale = if (ETA_V > 0) 1.3 else 1.0")), "-J"),
        ("readout", with("", &scaled("y = floor(central) / V")), "JJ"),
        ("ODE", with("", &ode("-CL / V * central")), "--"),
        ("ODE, floor", with("", &ode("-floor(40 * CL) / V * central")), "J-"),
        ("ODE, switch", with("", &ode("-(if (central > V) CL else 2 * CL) / V * central")), "JJ"),
    ];
    for (label, text, want) in cases {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        let newton = Newton::new(&model, &[subject()]);
        let jumps = &newton.jumps[0];
        let got: String = match newton.smooth[0] {
            false => "plain".into(),
            true => (0..2).map(|k| if jumps.get(k) == Some(&true) { 'J' } else { '-' }).collect(),
        };
        assert_eq!(got, want, "{label}");
    }
}

/// A scale that switches with CL's effect: the draws averaged across the jump take most of the
/// noise out of V's statistics without moving their means. Chains at fixed parameters,
/// the averages of 250 draws after 150.
#[test]
fn the_orbit_takes_out_noise_beside_a_jump_without_a_shift() {
    use crate::estimation::saem_hmc::{transition, Chain};
    use rand::SeedableRng;
    let text = MODEL.replace(
        "  pk one_cpt_iv(cl=CL, v=V)",
        "  pk one_cpt_iv(cl=CL, v=V)\n[scaling]\n  obs_scale = if (ETA_CL > 0.1) 1.15 else 1.0",
    );
    let model = parse_model_string(&text).expect("parses");
    let (mut s, p) = (subject(), &model.default_params);
    s.dose_occasions = vec![1];
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let target = Target::at(&model, &s, p, None, false);
    let posterior = [Some(at.clone())];
    const REPS: u64 = 200;
    // Sums over the chains of the plain average of η_V and of its square, and of the corrected.
    let mut sums = [[0.0; 5]; 2];
    for rep in 0..REPS {
        let mut rng = rand::rngs::StdRng::seed_from_u64(rep);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
        let mut newton = Newton::new(&model, &[s.clone()]);
        let mut means = [[0.0; 2]; 2];
        for k in 0..400 {
            transition(&mut chain, &at.l, &target, &mut rng).expect("a gradient");
            let z = chain.z.clone();
            let g = chain.at.as_ref().expect("a gradient").0.clone();
            newton.draw(
                &posterior,
                k >= 150,
                |i| i,
                |_, _| None,
                |_, _| None,
                |_| Some((z.clone(), g.clone())),
                (&|_, f: &mut dyn FnMut(&Target)| f(&target), &[]),
                |_, target, z, free| value(target, z, free),
                |_| 0.0,
            );
            let Some(c) = newton.draws[0].as_ref() else { continue };
            assert!(c.sigma.is_empty());
            for (j, (plain, add)) in
                [(z[1], c.mean[1]), (z[1] * z[1], c.outer[(1, 1)])].into_iter().enumerate()
            {
                means[j][0] += plain / 250.0;
                means[j][1] += (plain + add) / 250.0;
            }
        }
        for (sum, [a, b]) in sums.iter_mut().zip(means) {
            for (sum, v) in sum.iter_mut().zip([a, a * a, b, b * b, (b - a).powi(2)]) {
                *sum += v;
            }
        }
    }
    let r = REPS as f64;
    for (j, [a, aa, b, bb, dd]) in sums.into_iter().enumerate() {
        let ratio = (bb / r - (b / r).powi(2)) / (aa / r - (a / r).powi(2));
        let shift = (b - a) / r;
        let z = shift / ((dd / r - shift * shift) / r).sqrt();
        println!("JUMP {j}: variance ratio {ratio:.3}, shift {z:.2} se");
        assert!(ratio < 0.5 && z.abs() < 4.0, "{j}: ratio {ratio}, shift {z} se");
    }
}

/// What a fit does with the corrected statistics: seeds agree in θ, Ω and Ω of the occasions far
/// closer than plain draws let them.
#[test]
fn the_corrected_statistics_bring_the_seeds_together() {
    let single = |text: &str| {
        text.replace("  sigma ADD ~ 0.02\n", "")
            .replace("combined(PROP, ADD)", "proportional(PROP)")
    };
    let occasions =
        MODEL.replace("  omega ETA_V ~ 0.05", "  omega ETA_V ~ 0.05\n  kappa K_CL ~ 0.04");
    let occasions = single(&occasions).replace("exp(ETA_CL)", "exp(ETA_CL + K_CL)");
    let one = single(MODEL);
    let group = single(MODEL)
        .replace("TVCL * exp", "TVCL * (WT / 70)^TH_WT * exp")
        .replace("  omega ETA_CL", "  theta TH_WT(0.5, -2.0, 3.0)\n  omega ETA_CL")
        + "[covariates]\n  WT continuous\n";
    let with = |text: &str, from: &str, to: &str| {
        assert!(text.contains(from), "{from}");
        text.replace(from, to)
    };
    let two_sigma = MODEL.to_string();
    let on_sigma = with(&one, "proportional(PROP)", "proportional(PROP)\n  iiv_on_ruv = ETA_R");
    let on_sigma = with(&on_sigma, "  sigma", "  omega ETA_R ~ 0.1\n  sigma");
    let density = with(&one, "ETA_CL ~ 0.09", "ETA_CL ~ 0.09 density gamma");
    let density = with(&density, "TVCL * exp(ETA_CL)", "TVCL * ETA_CL");
    let classes = "if (MIXNUM == 1) TVCL * exp(ETA_CL) else TVCL2 * exp(ETA_CL)";
    let classes = with(&one, "TVCL * exp(ETA_CL)", classes);
    let classes = with(
        &classes,
        "  omega ETA_CL",
        "  theta TVCL2(15.0, 0.5, 60.0)\n  theta P1(0.1, -9.0, 9.0)\n  omega ETA_CL",
    ) + "[mixture]\n  nsub = 2\n  logit(1) = P1\n  omega(2) ETA_CL ~ 0.05\n";
    let own_sigma = with(&classes, "proportional(PROP)", "combined(PROP, ADD)");
    let own_sigma =
        with(&own_sigma, "  sigma PROP ~ 0.04\n", "  sigma PROP ~ 0.04\n  sigma ADD ~ 0.02\n");
    let own_sigma = with(&own_sigma, "omega(2) ETA_CL ~ 0.05", "sigma(2) ADD ~ 0.5");
    // Bounds between the measured spread and that with one correction left out. (The data have no
    // additive error: the second of two σ goes to its floor.)
    for (label, text, varies, bounds) in [
        ("plain", &one, 0.0, vec![0.0003, 0.0008, 0.0025, 0.005, 0.002]),
        ("two σ", &two_sigma, 0.0, vec![0.0003, 0.0008, 0.0025, 0.005, 0.002, 0.05]),
        ("occasions", &occasions, 0.2, vec![0.0009, 0.0005, 0.01, 0.005, 0.004, 0.012]),
        ("a covariate group", &group, 0.0, vec![0.0003, 0.0008, 0.008, 0.0025, 0.005, 0.002]),
        (
            "a random effect on σ",
            &on_sigma,
            0.0,
            vec![0.0015, 0.002, 0.008, 0.01, 0.025, f64::INFINITY],
        ),
        // The third, the density's own ω, takes a plain step.
        ("a density", &density, 0.0, vec![0.0008, 0.0008, 0.016, 0.005, 0.002]),
        (
            "a mixture",
            &classes,
            0.0,
            vec![0.0006, 0.0008, 0.0006, 0.001, 0.007, 0.004, 0.002, 0.006],
        ),
        (
            "a class with its own σ",
            &own_sigma,
            0.0,
            vec![0.0004, 0.002, 0.007, f64::INFINITY, 0.02, 0.025, 0.012, 0.4, 1e-9],
        ),
        ("scaled", &one, 0.0, vec![0.0003, 0.0008, 0.0018, 0.004, 0.002]),
    ] {
        let model = parse_model_string(text).expect("parses");
        let subjects: Vec<Subject> = (0..24)
            .map(|i| {
                let u = |a: usize| 2.0 * ((i * a % 24) as f64 + 0.5) / 24.0 - 1.0;
                let obs_times: Vec<f64> = vec![1.0, 4.0, 10.0, 25.0, 28.0, 34.0];
                let v = 20.0 * (0.35 * u(7)).exp();
                let second = label.starts_with("a mixture") && i % 3 == 0
                    || label.starts_with("a class") && i % 2 == 0;
                let observations = obs_times.iter().enumerate().map(|(j, t)| {
                    let k = varies * if j < 3 { u(11) } else { u(13) };
                    let (cl, wide) = match label {
                        "a mixture" | "a class with its own σ" => {
                            (if second { 15.0 } else { 3.0 }, 0.25)
                        }
                        _ => (3.0, 0.5),
                    };
                    let ke = cl * (wide * u(5) + k).exp() / v;
                    let on =
                        if label == "a random effect on σ" { (0.6 * u(17)).exp() } else { 1.0 };
                    let eps = 0.05 * on * (2.4 * (i * 6 + j) as f64).sin();
                    let add = match label {
                        "a class with its own σ" => {
                            if second {
                                0.5
                            } else {
                                0.05
                            }
                        }
                        _ => 0.0,
                    };
                    let add = add * (1.7 * (i * 6 + j) as f64 + 0.4).sin();
                    100.0 / v * (-ke * (t % 24.0)).exp() * (1.0 + eps) + add
                });
                Subject {
                    id: i.to_string(),
                    covariates: [("WT".to_string(), 70.0 * (0.3 * u(11)).exp())].into(),
                    doses: [0.0, 24.0].map(|t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).into(),
                    dose_occasions: vec![1, 2],
                    occasions: vec![1, 1, 1, 2, 2, 2],
                    obs_cmts: vec![1; 6],
                    cens: vec![0; 6],
                    observations: observations.collect(),
                    obs_times,
                    ..Default::default()
                }
            })
            .collect();
        let population = Population {
            subjects,
            covariate_names: vec!["WT".into()],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let fits: Vec<Vec<f64>> = (1..=5)
            .map(|seed| {
                let options = FitOptions {
                    method: EstimationMethod::Saem,
                    saem_kernel: SaemKernel::HMC,
                    saem_px: label == "scaled",
                    saem_n_exploration: 80,
                    saem_n_convergence: 120,
                    saem_seed: Some(seed),
                    run_covariance_step: false,
                    verbose: false,
                    ..FitOptions::default()
                };
                let fit =
                    crate::fit(&model, &population, &model.default_params, &options).expect("fits");
                let iov = fit.omega_iov.iter().map(|o| o[(0, 0)]);
                let omega = [fit.omega[(0, 0)], fit.omega[(1, 1)]];
                let own = fit.mixture_overrides.iter().flatten().copied();
                let more = fit.sigma.iter().copied().chain(iov).chain(own);
                fit.theta.iter().copied().chain(omega).chain(more).collect()
            })
            .collect();
        for j in 0..fits[0].len() {
            let x: Vec<f64> = fits.iter().map(|f| f[j].abs().ln()).collect();
            let mean = x.iter().sum::<f64>() / 5.0;
            let sd = (x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 4.0).sqrt();
            println!("SPREAD {label} {j}: {:.4} sd {sd:.5}", mean.exp());
            assert!(sd < bounds[j], "{label}, estimate {j}: the seeds' relative sd is {sd}");
            // The residuals of the class with its own additive σ would take the other's to its floor.
            assert!(label != "a class with its own σ" || j != 7 || mean.exp() > 0.005, "{mean}");
        }
    }
}

/// The step of σ on data for which its scale is wrong: residual errors with a correlation of 0.95,
/// where the information of independent rows is a tenth of theirs, and a σ that no row has. Neither
/// takes a σ away from where the data have it.
#[test]
fn the_sigma_step_survives_a_wrong_scale() {
    let one = MODEL
        .replace("  sigma ADD ~ 0.02\n", "")
        .replace("combined(PROP, ADD)", "proportional(PROP)");
    let unused =
        one.replace("  sigma PROP ~ 0.04\n", "  sigma PROP ~ 0.04\n  sigma UNUSED ~ 0.02\n");
    let paired = MODEL
        .replace(
            "  sigma PROP ~ 0.04\n  sigma ADD ~ 0.02\n",
            "  block_sigma (PROP, ADD) = [0.0225, 0.0285, 0.04]\n",
        )
        .replace(
            "  pk one_cpt_iv(cl=CL, v=V)\n",
            "  ode(states=[central])\n[odes]\n  d/dt(central) = -CL / V * central\n[scaling]\n  \
             y[CMT=1] = central / V\n  y[CMT=2] = 0.1 * central / V\n",
        )
        .replace(
            "DV ~ combined(PROP, ADD)",
            "CMT=1: DV ~ proportional(PROP)\n  CMT=2: DV ~ proportional(ADD)",
        );
    let fit = |text: &str, rows: usize, exploration: usize| {
        let model = parse_model_string(text).expect("parses");
        let subject = |i: usize| {
            let u = |a: usize| 2.0 * ((i * a % 40) as f64 + 0.5) / 40.0 - 1.0;
            let (cl, v) = (3.0 * (0.5 * u(7)).exp(), 20.0 * (0.35 * u(11)).exp());
            let mut s = Subject {
                id: i.to_string(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                ..Default::default()
            };
            for (j, t) in [1.0, 4.0, 8.0, 14.0].into_iter().enumerate() {
                let wave = |a: f64| 2f64.sqrt() * (a * (i * 4 + j) as f64 + 0.3).sin();
                let (e, other) = (wave(2.4), wave(1.7));
                let f = 100.0 / v * (-cl / v * t).exp();
                let second = 0.95 * e + (1.0 - 0.95f64 * 0.95).sqrt() * other;
                for (cmt, y) in [f * (1.0 + 0.1 * e), 0.1 * f * (1.0 + 0.3 * second)]
                    .into_iter()
                    .enumerate()
                    .take(rows)
                {
                    s.obs_times.push(t);
                    s.observations.push(y);
                    s.obs_cmts.push(cmt + 1);
                    s.cens.push(0);
                }
            }
            s.obs_rgroup = crate::stats::residual_error::residual_groups(&model, &s);
            s
        };
        let population = Population {
            subjects: (0..40).map(subject).collect(),
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: SaemKernel::HMC,
            saem_n_exploration: exploration,
            saem_n_convergence: 100,
            saem_seed: Some(1),
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let fit = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        println!("SCALE {rows} {exploration}: {:?}", fit.sigma);
        fit.sigma
    };
    let sigma = fit(&paired, 2, 60);
    for (got, truth) in sigma.iter().zip([0.1, 0.3]) {
        assert!((got / truth - 1.0).abs() < 0.2, "{sigma:?}");
    }
    let (plain, unused) = (fit(&one, 1, 10), fit(&unused, 1, 10));
    assert!((unused[0] / plain[0] - 1.0).abs() < 0.02, "{unused:?} for {plain:?}");
}

/// The gain of the exploration grows by what the corrections take off the noise of the squares, a
/// correction that adds noise is not used, and a block of Ω has one of each.
#[test]
fn the_gain_follows_the_noise_that_is_left() {
    // The squares of two effects change by one from draw to draw, their corrections by `c`.
    let of = |c: [f64; 2], block: bool| {
        let (mut newton, _) = one(1.0, 0.0);
        newton.changes = [vec![[0.0; 3]; 2], vec![]];
        for k in 0..6 {
            let up = f64::from(k % 2);
            let outer = DMatrix::from_diagonal(&DVector::from_vec(c.map(|c| c * up).to_vec()));
            let zero = DVector::zeros(2);
            let (mean, virial) = (zero.clone(), zero);
            newton.draws = vec![Some(Correction { mean, outer, sigma: vec![], virial, to_c: 1.0 })];
            newton.measure(|_| vec![(1.0 + up).sqrt(); 2]);
        }
        let gains = newton.gains(0, &DMatrix::from_fn(2, 2, |a, b| block || a == b), 0.1, false);
        let diagonal = |m: &DMatrix<f64>| [m[(0, 0)], m[(1, 1)]];
        (diagonal(&gains), diagonal(&newton.used[0]), gains[(0, 1)])
    };
    let near = |a: [f64; 2], b: [f64; 2]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12);
    // Half of each change is left, a quarter of the variance; and all of it.
    let (gain, used, _) = of([-0.5, 0.0], false);
    assert!(near(gain, [0.2, 0.1]) && near(used, [1.0, 1.0]), "{gain:?}, {used:?}");
    // One that adds noise, and one twice too large: half of it leaves nothing.
    let (gain, used, _) = of([1.0, -2.0], false);
    assert!(near(gain, [0.1, 1.0]) && near(used, [0.0, 0.5]), "{gain:?}, {used:?}");
    let (gain, used, cross) = of([-0.5, -2.0], true);
    assert!(near(used, [0.5; 2]), "{used:?}");
    // With half of the first correction three quarters of its change are left.
    let want = 0.1 / 0.75;
    assert!(near(gain, [want; 2]) && (cross - want).abs() < 1e-12, "{gain:?}, {cross}");
}

/// The averaging goes on with the exploration's gain until its own is smaller, and takes the
/// corrections in full, whatever share the exploration has learned.
#[test]
fn the_averaging_goes_on_from_the_exploration() {
    let (mut newton, _) = one(1.0, 0.0);
    let free = DMatrix::from_element(1, 1, true);
    // The regression's share is a half; three quarters of the variance are left.
    newton.changes[0] = vec![[4.0, -2.0, 4.0]];
    let gain = newton.gains(0, &free, 0.1, false)[(0, 0)];
    assert!(
        (gain - 0.1 / 0.75_f64.sqrt()).abs() < 1e-12 && newton.used[0][(0, 0)] == 0.5,
        "{gain}"
    );
    assert_eq!([1.0, 0.05].map(|g| newton.gains(0, &free, g, true)[(0, 0)]), [gain, 0.05]);
    assert_eq!(newton.used[0][(0, 0)], 1.0);
}

/// Where the data say little the posterior is nearly the prior, and the corrections take off nearly
/// all of the noise: from the third draw on ω² takes whole steps, though no strength is learned
/// yet.
#[test]
fn a_small_omega_takes_whole_steps_at_once() {
    let sd = 0.1;
    let (mut newton, at) = one(sd, 0.0);
    for white in [1.9, -0.3, 1.1] {
        let slope = white / sd * (1.0 + 0.02 * white);
        let draw = |_| Some((vec![sd * white], vec![slope]));
        newton.draw(
            &at,
            false,
            |i| i,
            |_, _| None,
            |_, _| None,
            draw,
            (&no_target, &[]),
            |_, _, _, _| unreachable!("no jump"),
            |_| 0.0,
        );
        newton.measure(|_| vec![sd * white]);
    }
    let gain = newton.gains(0, &DMatrix::from_element(1, 1, true), 0.1, false)[(0, 0)];
    assert_eq!(gain, 1.0);
}

/// The present draw of `one` has the correction `c` of its square, or none.
fn corrected(newton: &mut Newton, c: Option<f64>) {
    let zero = DVector::zeros(1);
    newton.draws = vec![c.map(|c| Correction {
        mean: zero.clone(),
        outer: DMatrix::from_element(1, 1, c),
        sigma: vec![],
        virial: zero,
        to_c: 0.5,
    })];
}

/// A gain does not know the draw it is for.
#[test]
fn a_gain_is_made_before_its_draw_is_measured() {
    let (mut newton, _) = one(1.0, 0.0);
    let free = DMatrix::from_element(1, 1, true);
    let mut gain = |s: f64, c: f64| {
        corrected(&mut newton, Some(c));
        newton.gains_before([Some(&free), None], 0.1, false, |_| vec![s.sqrt()])[0]
            .take()
            .expect("η's")[(0, 0)]
    };
    assert_eq!([gain(1.0, 0.0), gain(2.0, -0.5)], [0.1, 0.1], "no change before them");
    let of_one = gain(9.0, 7.0);
    assert!((of_one - 0.2).abs() < 1e-12, "half of the one change before it is left: {of_one}");
    assert!(gain(9.0, 7.0) < 0.11, "the next one knows it");
}

/// Between a plain draw and a corrected one all of the correction would count as a change. With no
/// other change nothing is measured, and the averaging starts from one, as with plain statistics.
#[test]
fn a_first_correction_is_no_change() {
    let (mut newton, _) = one(1.0, 0.0);
    let free = DMatrix::from_element(1, 1, true);
    for (s, c) in [(1.0_f64, None), (4.0, None), (1.0, Some(-0.8)), (9.0, None)] {
        corrected(&mut newton, c);
        newton.measure(|_| vec![s.sqrt()]);
    }
    assert_eq!(newton.changes[0], [[9.0, 0.0, 0.0]]);
    assert_eq!(newton.gains(0, &free, 0.1, false)[(0, 0)], 0.1);
    assert_eq!([1.0, 0.5].map(|g| newton.gains(0, &free, g, true)[(0, 0)]), [1.0, 0.5]);
}

/// A block of Ω goes on with the smallest gain that was measured in it, and an average without a
/// share takes the correction with the subject's own strength.
#[test]
fn a_block_goes_on_with_what_was_measured_in_it() {
    let (mut newton, _) = one(1.0, 0.0);
    newton.changes = [vec![[4.0, -2.0, 4.0], [1.0, 0.0, 0.0]], vec![]];
    let free = DMatrix::from_element(2, 2, true);
    assert_eq!(newton.gains(0, &free, 0.1, false), DMatrix::from_element(2, 2, 0.1));
    let after = newton.gains(0, &free, 1.0, true);
    assert!((after - DMatrix::from_element(2, 2, 0.1 / 0.75_f64.sqrt())).amax() < 1e-12);
    corrected(&mut newton, Some(-0.4));
    assert_eq!((newton.square(0, 0), newton.product(0, (0, 0))), (-0.2, -0.4));
}

/// ω² falls twentyfold while the changes are summed, and the posterior is not renewed. The data say
/// nothing, so the correction takes nearly all of the noise off, with the curvature of the prior of
/// each draw.
#[test]
fn a_falling_omega_does_not_hide_what_the_correction_takes_off() {
    let (mut newton, mut at) = one(1.0, 0.0);
    at[0].as_mut().expect("one").prior = DMatrix::identity(1, 1);
    let free = DMatrix::from_element(1, 1, true);
    for k in 0..60 {
        let omega = 0.95_f64.powi(k);
        // Squares of 0.6 and 1.4 times ω², on both sides.
        let z = [0.6, 1.4, 1.4, 0.6][k as usize % 4] * omega;
        let z = z.sqrt() * [1.0, -1.0][k as usize % 2];
        let prior = |_, _| Some(DMatrix::from_element(1, 1, 1.0 / omega));
        let draw = |_| Some((vec![z], vec![z / omega]));
        newton.draw(
            &at,
            false,
            |i| i,
            |_, _| None,
            prior,
            draw,
            (&no_target, &[]),
            |_, _, _, _| unreachable!("no jump"),
            |_| 0.0,
        );
        newton.measure(|_| vec![z]);
    }
    let gain = newton.gains(0, &free, 0.1, false)[(0, 0)];
    assert!(gain > 0.4 && newton.used[0][(0, 0)] > 0.9, "{gain}, {}", newton.used[0]);
}

/// The curvature and the centre under another Ω are those of the posterior there: exactly on a
/// normal one.
#[test]
fn the_metric_follows_omega() {
    let data = DMatrix::from_row_slice(2, 2, &[12.0, 3.0, 3.0, 7.0]);
    let slope = DVector::from_vec(vec![4.0, -2.0]);
    let prior = |a: f64, b: f64| DMatrix::from_row_slice(2, 2, &[a, -1.0, -1.0, b]);
    let posterior = |prior: &DMatrix<f64>| {
        let m = (&data + prior).cholesky().expect("a covariance").inverse();
        (&m * &slope, m)
    };
    let (then, now) = (prior(5.0, 9.0), prior(60.0, 4.0));
    let (mode, m) = posterior(&then);
    let l = m.cholesky().expect("a covariance").l();
    let h = &data + &then;
    let at =
        Posterior { mode: mode.data.into(), h, l, laplace: true, prior: then, others: Vec::new() };
    let (mode, m) = metric(&at, Some(now.clone()));
    let want = posterior(&now);
    assert!((mode - want.0).amax() < 1e-12 && (m - want.1).amax() < 1e-12);
}

/// From a start twenty times too small ω² reaches, on data that say little about it, what it is
/// from the right one.
#[test]
fn a_low_start_reaches_omega() {
    let one = MODEL
        .replace("  sigma ADD ~ 0.02\n", "")
        .replace("combined(PROP, ADD)", "proportional(PROP)")
        .replace("  sigma PROP ~ 0.04", "  sigma PROP ~ 0.3 (sd) FIX");
    let omega = |start: &str, seed: u64| {
        let model = parse_model_string(&one.replace("ETA_CL ~ 0.09", &format!("ETA_CL ~ {start}")))
            .expect("parses");
        let subjects = (0..40).map(|i| {
            let u = |a: usize| 2.0 * ((i * a % 40) as f64 + 0.5) / 40.0 - 1.0;
            let ke = 0.15 * (0.6 * u(7) - 0.35 * u(11)).exp();
            let observations = [2.0, 8.0].map(|t: f64| {
                let wave = (2.4 * i as f64 + t).sin() * 0.4;
                100.0 / 20.0 * (-0.35 * u(11) - ke * t + wave).exp()
            });
            Subject { id: i.to_string(), observations: observations.into(), ..subject() }
        });
        let population = Population {
            subjects: subjects.map(|s| Subject { obs_times: vec![2.0, 8.0], ..s }).collect(),
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: SaemKernel::HMC,
            saem_n_exploration: 80,
            saem_n_convergence: 40,
            saem_seed: Some(seed),
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let fit = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        println!("LOW {start} {seed}: {:.4}", fit.omega[(0, 0)]);
        fit.omega[(0, 0)]
    };
    for seed in 1..=3 {
        let (low, right) = (omega("0.0045", seed), omega("0.09", seed));
        // Measured 0.02; with the plain gain 0.11 to 0.18.
        assert!((low / right - 1.0).abs() < 0.07, "seed {seed}: {low} for {right}");
    }
}
