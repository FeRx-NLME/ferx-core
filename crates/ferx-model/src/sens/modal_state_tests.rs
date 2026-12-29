//! The walk in modes against the matrix exponential of the amounts' own equations
//! (`linear_reference::exp`): no mode, no basis, no closed form in common.

use super::super::dual2::Dual2;
use super::*;
use crate::ode::linear_reference::exp;

const MODELS: [PkModel; 6] = [
    PkModel::OneCptIv,
    PkModel::OneCptOral,
    PkModel::TwoCptIv,
    PkModel::TwoCptOral,
    PkModel::ThreeCptIv,
    PkModel::ThreeCptOral,
];

/// The amounts, per slot of the state layout, by the exponential of their augmented generator.
fn amounts<T: PkNum>(m: PkModel, x: &[T], dt: T, pk: &PkDual<T>, r: &Rates<T>) -> Vec<T> {
    let (n, c) = m.topology().state_layout();
    let w = n + 1;
    let zero = T::from_f64(0.0);
    let mut a = vec![zero; w * w];
    let mut flow = |from: usize, to: Option<usize>, k: T| {
        a[from * w + from] = a[from * w + from] - k * dt;
        if let Some(to) = to {
            a[to * w + from] = a[to * w + from] + k * dt;
        }
    };
    flow(c, None, pk.cl / pk.v);
    if c == 1 {
        flow(0, Some(1), pk.ka);
    }
    for (p, (q, v)) in [(pk.q, pk.v2), (pk.q3, pk.v3)].into_iter().take(n - c - 1).enumerate() {
        flow(c, Some(c + 1 + p), q / pk.v);
        flow(c + 1 + p, Some(c), q / v);
    }
    for (k, r) in r.iter().enumerate() {
        if let Some(r) = r {
            let to = if k == DEPOT { 0 } else { c + k };
            a[to * w + n] = a[to * w + n] + *r * dt;
        }
    }
    let e = exp(&a, w).expect("finite");
    let row = |i: usize| (0..n).fold(e[i * w + n], |s, j| s + e[i * w + j] * x[j]);
    (0..n).map(row).collect()
}

/// `(value, first and second derivatives)` where the type has them.
trait Lanes: PkNum {
    fn lanes(&self) -> Vec<f64>;
    /// `x` moved along direction `k mod 2`, by `x·exp(η)`.
    fn moved(x: f64, k: usize) -> Self;
}
impl Lanes for f64 {
    fn lanes(&self) -> Vec<f64> {
        vec![*self]
    }
    fn moved(x: f64, _: usize) -> f64 {
        x
    }
}
impl Lanes for Dual2<2> {
    fn lanes(&self) -> Vec<f64> {
        let h = &self.hess;
        vec![self.value, self.grad[0], self.grad[1], h[0][0], h[1][0], h[1][1]]
    }
    fn moved(x: f64, k: usize) -> Self {
        Dual2::from_f64(x) * Dual2::var(0.0, k % 2).exp()
    }
}

/// Parameters of occasion `o`; `same` peripheral rate constants (`k21 = k31`).
fn pk<T: Lanes>(o: usize, same: bool, ka_moves: bool) -> PkDual<T> {
    let by = 1.0 + 0.3 * o as f64;
    let (q, v2) = (7.0, 45.0 * by);
    let (q3, v3) = if same { (2.0 * q, 2.0 * v2) } else { (2.0, 110.0) };
    PkDual {
        cl: T::moved(4.0 * by, 0),
        v: T::moved(30.0, 1),
        q: T::moved(q, 1),
        v2: T::moved(v2, 0),
        ka: T::moved(if ka_moves { 1.1 * by } else { 1.1 }, 0),
        q3: T::moved(q3, 1),
        v3: T::moved(v3, if same { 0 } else { 1 }),
        f: T::from_f64(1.0),
    }
}

/// The worst error of `got` over the lanes of `want`, each lane on the scale of its largest.
fn apart<T: Lanes>(got: &[T], want: &[T]) -> f64 {
    let (g, w): (Vec<_>, Vec<_>) =
        got.iter().zip(want).map(|(g, w)| (g.lanes(), w.lanes())).unzip();
    let mut worst = 0.0f64;
    for l in 0..w[0].len() {
        let scale = w.iter().fold(0.0f64, |s, w| s.max(w[l].abs())); // nan-ok: every lane is asserted finite below
        for (g, w) in g.iter().zip(&w) {
            assert!(g[l].is_finite() && w[l].is_finite(), "lane {l}: {} against {}", g[l], w[l]);
            let e = (g[l] - w[l]).abs();
            worst = worst.max(if scale > 0.0 { e / scale } else { e }); // nan-ok: finite, asserted above
        }
    }
    worst
}

/// Doses into every compartment on residual drug, infusions into every one starting and ending,
/// parameters changing at every interval: all amounts after every interval.
fn walk<T: Lanes>(m: PkModel, same: bool, ka_moves: bool, infused: bool) -> f64 {
    let (n, c) = m.topology().state_layout();
    let mut w = ModalStates::<T>::over(m, infused, &[]);
    let mut s = None;
    let mut x = vec![T::from_f64(0.0); n];
    let (mut at, mut want) = (Vec::new(), Vec::new());
    for i in 0..10 {
        let p = pk::<T>(i / 2 % 3, same, ka_moves);
        let slot = i % n;
        let dose = T::moved(100.0 + i as f64, i);
        if i % 3 != 2 {
            s = Some(w.bolus(s, slot, dose, &p));
            x[slot] = x[slot] + dose;
        }
        let mut rates = [None; 4];
        if infused && i % 4 != 3 {
            // Two compartments at a time; into the depot in every other interval.
            let into = |k: usize| if k < c { DEPOT } else { k - c };
            rates[into(slot)] = Some(T::moved(12.0 + i as f64, i));
            rates[into((i / 2) % n)] = Some(T::moved(5.0, 1));
        }
        let dt = T::moved([0.7, 3.0, 11.0][i % 3], i);
        s = w.flow(s, dt, &p, &rates);
        x = amounts(m, &x, dt, &p, &rates);
        for k in c..n {
            at.push(w.read_slot(s.as_ref().expect("a state"), k));
            want.push(x[k]);
        }
    }
    let got = w.finish();
    apart(&at.iter().map(|&k| got[k]).collect::<Vec<_>>(), &want)
}

#[test]
fn a_walk_agrees_with_the_matrix_exponential() {
    let mut worst = [0.0f64; 2];
    for m in MODELS {
        for k in 0..8 {
            let (same, ka, inf) = (k & 1 == 1, k & 2 == 2, k & 4 == 4);
            let e = [walk::<f64>(m, same, ka, inf), walk::<Dual2<2>>(m, same, ka, inf)];
            assert!(e[0] < 1e-13 && e[1] < 1e-12, "{m:?} same {same} ka {ka} inf {inf}: {e:?}");
            worst = [worst[0].max(e[0]), worst[1].max(e[1])];
        }
    }
    eprintln!("worst {worst:?}");
}

/// A steady state against its pulses given one by one until nothing changes; infusions shorter
/// and longer than the interval, read before and after their end, then carried on.
#[test]
fn a_steady_state_agrees_with_its_pulses() {
    fn check<T: Lanes>(m: PkModel) -> f64 {
        let (n, c) = m.topology().state_layout();
        let (p, ii) = (pk::<T>(0, false, false), 12.0);
        let zero = T::from_f64(0.0);
        let mut worst = 0.0f64;
        for slot in 0..n {
            for (dur, t0) in
                [(0.0, 0.0), (0.0, 5.0), (3.0, 1.0), (3.0, 7.0), (30.0, 4.0), (30.0, 9.0)]
            {
                let t = T::moved(t0, 1);
                let (amt, d) = (T::moved(100.0, 0), T::moved(dur, 0));
                let pulse =
                    if dur == 0.0 { Pulse::Bolus(amt) } else { Pulse::Infusion(amt / d, d) };
                let mut w = ModalStates::<T>::over(m, dur > 0.0, &[]);
                let mut s = w.steady(&p, slot, &pulse, ii, t);
                assert!(s.is_some());
                // Carried on with what runs then, so that the depot counts too.
                let mut rates = [None; 4];
                let lane = if slot < c { DEPOT } else { slot - c };
                let on = (0..4).filter(|k| t0 + ii * *k as f64 <= dur && dur > 0.0).count();
                if on > 0 {
                    rates[lane] = Some(amt / d * T::from_f64(on as f64));
                }
                let more = T::from_f64(0.5);
                s = w.flow(s, more, &p, &rates);
                let at: Vec<_> = (c..n).map(|k| w.read_slot(s.as_ref().unwrap(), k)).collect();
                let got = w.finish();
                // Each pulse on its own, oldest first, by superposition. What `N` pulses leave out is
                // `M^N·(I − M)⁻¹·x`, on the slowest rate here (0.0111/h, three compartments)
                // 2.6e-9 of the value at 150 and 9.2e-24 at 400.
                let mut want = vec![zero; n];
                for k in (0..400).rev() {
                    let since = t + T::from_f64(ii * k as f64);
                    let mut x = vec![zero; n];
                    if dur == 0.0 {
                        x[slot] = amt;
                        x = amounts(m, &x, since, &p, &[None; 4]);
                    } else {
                        let mut r = [None; 4];
                        r[lane] = Some(amt / d);
                        if t0 + ii * k as f64 > dur {
                            x = amounts(m, &x, d, &p, &r);
                            x = amounts(m, &x, since - d, &p, &[None; 4]);
                        } else {
                            x = amounts(m, &x, since, &p, &r);
                        }
                    }
                    want.iter_mut().zip(x).for_each(|(w, x)| *w = *w + x);
                }
                want = amounts(m, &want, more, &p, &rates);
                let got: Vec<T> = at.iter().map(|&k| got[k]).collect();
                let e = apart(&got, &want[c..]);
                assert!(e < 1e-11, "{m:?} slot {slot} dur {dur} t {t0}: {e:e}");
                worst = worst.max(e); // nan-ok: a NaN fails the bound above
            }
        }
        worst
    }
    for m in MODELS {
        eprintln!("{m:?} {:e} {:e}", check::<f64>(m), check::<Dual2<2>>(m));
    }
}

/// An infusion into the depot so long that the time since its last pulse ended rounds to -32768 h
/// still gives the central compartment its mean, `r·dur/(k·II)`. Mutation: `end` without the
/// floor of `running_pulses` -> `NaN` (#3761).
#[test]
fn a_depot_infusion_of_a_huge_duration_reaches_its_mean() {
    let (p, ii, dur, t) = (pk::<f64>(0, false, false), 12.0, 2.8265625e20_f64, 0.5);
    assert_eq!(t - dur + (((dur - t) / ii).floor() + 1.0) * ii, -32768.0, "nothing to floor");
    let mut w = ModalStates::<f64>::over(PkModel::OneCptOral, true, &[]);
    let s = w.steady(&p, 0, &Pulse::Infusion(1.0, dur), ii, t).expect("a steady state");
    let at = w.read(&s);
    let (got, mean) = (w.finish()[at], dur * p.v / (p.cl * ii));
    let gap = (got / mean - 1.0).abs();
    eprintln!("depot against its mean: {gap:e}");
    // Measured 2.2e-16.
    assert!(gap < 1e-14, "{got:e} against {mean:e}: {gap:e}");
}

/// Degenerate `CL` or `V` empty the system, and the empty system asks nothing of its parameters.
#[test]
fn degenerate_parameters() {
    let good = pk::<f64>(0, false, false);
    let mut w = ModalStates::<f64>::over(PkModel::TwoCptOral, false, &[]);
    let none = [None; 4];
    assert!(w.flow(None, 1.0, &PkDual { cl: f64::NAN, ..good }, &none).is_none());
    let s = w.bolus(None, 1, 10.0, &good);
    assert!(w.flow(Some(s), 1.0, &PkDual { v: 0.0, ..good }, &none).is_none());
}

/// Compartments that stop exchanging and start again, the depot's way out among them, with doses
/// and infusions into every one: all amounts after every interval, against the matrix
/// exponential.
#[test]
fn a_compartment_without_exchange_stands_still_alone() {
    let mut worst = 0.0f64;
    for m in MODELS {
        let (n, c) = m.topology().state_layout();
        for first in 0..8usize {
            let sets: Vec<PkDual<f64>> = (0..8)
                .map(|i| {
                    let (mut p, off) = (pk::<f64>(i % 3, false, true), (first * i + i / 2) % 8);
                    p.q *= f64::from(u8::from(off & 1 == 0));
                    p.q3 *= f64::from(u8::from(off & 2 == 0));
                    p.ka *= f64::from(u8::from(off & 4 == 0));
                    p
                })
                .collect();
            let mut w = ModalStates::<f64>::over(m, true, &sets);
            let (mut s, mut x) = (None, vec![0.0; n]);
            let (mut at, mut want) = (Vec::new(), Vec::new());
            for (i, p) in sets.iter().enumerate() {
                let slot = i % n;
                s = Some(w.bolus(s, slot, 100.0, p));
                x[slot] += 100.0;
                let mut rates = [None; 4];
                if i % 3 != 2 {
                    let k = (i / 2) % n;
                    rates[if k < c { DEPOT } else { k - c }] = Some(12.0);
                }
                s = w.flow(s, 1.5, p, &rates);
                x = amounts(m, &x, 1.5, p, &rates);
                for (k, x) in x.iter().enumerate().skip(c) {
                    at.push(w.read_slot(s.as_ref().expect("a state"), k));
                    want.push(*x);
                }
            }
            let got = w.finish();
            let e = apart(&at.iter().map(|&k| got[k]).collect::<Vec<_>>(), &want);
            assert!(e < 1e-12, "{m:?} {first}: {e:e}");
            worst = worst.max(e); // nan-ok: a NaN fails the bound above
        }
    }
    eprintln!("worst {worst:e}");
}

/// A second way on from a state, then the first: neither changes the other. Mutation: `branch`
/// not telling the walk.
#[test]
fn a_branch_leaves_the_state_it_is_from() {
    let p = pk::<f64>(0, false, false);
    let mut w = ModalStates::<f64>::over(PkModel::OneCptOral, true, &[&p].map(|p| *p));
    let s = Some(w.bolus(None, 0, 10.0, &p));
    let s = w.flow(s, 1.0, &p, &[None; 4]);
    let mut on = [None; 4];
    on[DEPOT] = Some(5.0);
    let side = w.branch(&s);
    let side = w.flow(side, 0.0, &p, &on);
    let main = w.flow(s, 2.0, &p, &on);
    let at = [&side, &main].map(|s| w.read(s.as_ref().expect("a state")));
    let got = w.finish();
    let x = amounts(PkModel::OneCptOral, &[10.0, 0.0], 1.0, &p, &[None; 4]);
    let want = [x[1], amounts(PkModel::OneCptOral, &x, 2.0, &p, &on)[1]];
    for (k, want) in at.into_iter().zip(want) {
        assert!((got[k] - want).abs() < 1e-13 * want, "{} against {want}", got[k]);
    }
}

/// A steady-state dose with no steady state says so and has none, and one that has it does not
/// (the note of the dose before it is cleared first, so neither half passes on the other's). Only
/// a compartment the dose reaches counts.
#[test]
fn a_steady_state_that_does_not_exist_is_noted() {
    use crate::dosing::{last_ss_equilibration_warned, record_ss_nonconvergence_warning};
    let good = pk::<f64>(0, false, false);
    let noted = |m: PkModel, slot: usize, pk: &PkDual<f64>| {
        record_ss_nonconvergence_warning(None);
        let mut w = ModalStates::<f64>::over(m, false, [pk]);
        let s = w.steady(pk, slot, &Pulse::Bolus(10.0), 12.0, 1.0);
        assert_eq!(s.is_none(), last_ss_equilibration_warned());
        s.is_none()
    };
    for m in MODELS {
        let (n, c) = m.topology().state_layout();
        for slot in 0..n {
            assert!(!noted(m, slot, &good), "{m:?}");
            assert!(noted(m, slot, &PkDual { cl: 0.0, ..good }), "{m:?}: CL = 0");
            let ka = noted(m, slot, &PkDual { ka: 0.0, ..good });
            assert_eq!(ka, slot < c, "{m:?} {slot}: KA = 0");
            let q = n > c + 1 && noted(m, slot, &PkDual { q: 0.0, ..good });
            assert_eq!(q, n > c + 1 && slot == c + 1, "{m:?} {slot}: Q = 0");
            let q3 = n > c + 2 && noted(m, slot, &PkDual { q3: 0.0, ..good });
            assert_eq!(q3, n > c + 2 && slot == c + 2, "{m:?} {slot}: Q3 = 0");
        }
    }
}

/// Shapes with nothing in them answer, they do not panic: a steady-state infusion into a
/// compartment the model lacks, a walk nothing is read off, and one without a component.
#[test]
fn an_empty_shape_answers() {
    let good = pk::<f64>(0, false, false);
    for m in MODELS {
        let n = m.topology().state_layout().0;
        let mut w = ModalStates::<f64>::over(m, true, &[]);
        assert!(w.steady(&good, n, &Pulse::Infusion(1.0, 2.0), 12.0, 1.0).is_none(), "{m:?}");
        let s = w.bolus(None, 0, 10.0, &good);
        assert!(w.flow(Some(s), 1.0, &good, &[None; 4]).is_some());
        assert!(w.finish().is_empty());
    }
    let mut w = ModeWalk::<f64>::new(0, None, None);
    let set = w.rates(None, &[]);
    let s = w.start(Vec::new());
    let s = w.flow(s, 1.0, set, Vec::new());
    let f = w.functional(Vec::new());
    w.read(s, f);
    assert_eq!(w.finish(), [0.0]);
}
