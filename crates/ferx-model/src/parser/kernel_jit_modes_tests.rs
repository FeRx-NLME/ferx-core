use super::*;
use crate::sens::dual2::Dual2;

const PLAIN: Layout = Layout::F64;
const FIRST: Layout = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
const SECOND: Layout = Layout { n: 2, m: 3, th: false, wide: false, tan: 0 };
const ALONG: Layout = Layout { n: 2, m: 1, th: true, wide: false, tan: 0 };

fn next(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

/// A call and its inputs' lanes.
struct Case {
    name: String,
    spec: ModeSpec,
    inputs: Vec<f64>,
}

/// Case `c`: 1 to 3 modes, with a depot, an infusion or both, rates apart, close, equal, 30-fold
/// faster or (past every exponent) stiff, five times; gaps with derivatives of their own in every
/// other one. From 90 on the first and the last time come under other rates too.
fn case(c: usize, l: usize, seed: &mut u64) -> Case {
    let (modes, depot, infused) = (1 + c % 3, c / 3 % 3 != 1, c / 3 % 3 != 0);
    let (kind, moves) = (c / 9 % 5, c / 45 % 2 == 1);
    let lam: Vec<f64> =
        (0..modes).map(|m| 0.06 * 6f64.powi(m as i32) * (1.0 + next(seed))).collect();
    let k = [1.3, lam[0] * (1.0 + 1e-9), lam[modes - 1], 30.0, 700.0][kind];
    let name = format!("case {c}: k {k}, rates {lam:?}, moving {moves}");
    let mut values: Vec<f64> = depot.then_some(k).into_iter().chain(lam).collect();
    let nr = values.len() as u32;
    let mut rates = vec![Vec::from_iter(0..nr)];
    if c >= 90 {
        rates.push((nr..2 * nr).collect());
        values.extend(values.clone().iter().rev().map(|r| 1.7 * r));
    }
    let first = values.len() as u32;
    values.extend([0.0, 0.5, 4.0, 6.0, 7.0]);
    let sets = rates.len() as u32;
    // An infusion runs in every other gap, and only those have its entries.
    let gap = |(t, set): (u32, u32)| Gap {
        t: first + t,
        moves,
        set,
        infused: infused && (t + set) % 2 == 0,
        at: 0,
    };
    let all = (0..5).flat_map(|t| (0..sets).map(move |s| (t, s)));
    let gaps: Vec<Gap> = all.filter(|&(t, s)| s == 0 || t % 4 == 0).map(gap).collect();
    let mut inputs = Vec::new();
    for (i, v) in values.iter().enumerate() {
        inputs.push(*v);
        let jets = if i as u32 >= first && !moves { 0.0 } else { 0.3 * (1.0 + v.abs()) };
        inputs.extend((1..l).map(|_| jets * (next(seed) - 0.5)));
    }
    let mut spec =
        ModeSpec { n_in: values.len(), modes, depot, rates, gaps, ..ModeSpec::default() };
    spec.lay_out();
    Case { name, spec, inputs }
}

fn cases(l: usize) -> Vec<Case> {
    let mut seed = 0x2545_F491_4F6C_DD1D;
    let mut all: Vec<Case> = (0..180).map(|c| case(c, l, &mut seed)).collect();
    // Degenerate volumes: the depot is all there is.
    let gap = |t, moves| Gap { t, moves, set: 0, infused: t == 2, at: 0 };
    let (rates, gaps) = (vec![vec![0]], vec![gap(1, false), gap(2, true)]);
    let mut spec = ModeSpec { n_in: 3, depot: true, rates, gaps, ..ModeSpec::default() };
    spec.lay_out();
    let inputs = [1.3, 0.5, 4.0].iter().enumerate().flat_map(|(i, &v)| {
        std::iter::once(v).chain((1..l).map(move |j| if i == 1 { 0.0 } else { 0.1 * j as f64 }))
    });
    all.push(Case { name: "a depot alone".into(), spec, inputs: inputs.collect() });
    all
}

impl Case {
    fn forward(&self, layout: Layout, x: &[f64]) -> (ModeLog, Vec<f64>) {
        let mut out = vec![0.0; self.spec.n_out() * layout.lanes()];
        let log = self.spec.run_packed(layout, x, true, &mut out).expect("kept");
        (log, out)
    }
    fn back(&self, layout: Layout, sweep: Sweep, x: &[f64], ob: &[f64]) -> Vec<f64> {
        let (log, es) = self.forward(layout, x);
        self.back_of(&log, layout, sweep, x, &es, ob)
    }
    /// The reverse of the pass `log` with the results `es`.
    fn back_of(
        &self, log: &ModeLog, layout: Layout, sweep: Sweep, x: &[f64], es: &[f64], ob: &[f64],
    ) -> Vec<f64> {
        let slots: Vec<u32> = (0..self.spec.n_in as u32).collect();
        let mut bars = [&vec![0.0; x.len()][..], ob].concat();
        let (n, at) = (bars.len(), Inputs { buf: x, slots: &slots });
        let once = std::iter::once(sweep);
        self.spec.run_rev(layout, once, log, at, es, &mut bars, n, x.len());
        bars.truncate(x.len());
        bars
    }
    /// Whether input `i` is a gap that stands still: no reader wants its adjoint.
    fn still(&self, i: usize) -> bool {
        self.spec.gaps.iter().any(|g| g.t as usize == i && !g.moves)
    }
}

/// The largest `|a − b|` relative to the largest `|b|` of its lane.
fn worst(a: &[f64], b: &[f64], l: usize) -> f64 {
    assert!(a.len() == b.len() && a.iter().chain(b).all(|x| x.is_finite()));
    (0..l).fold(0.0, |m: f64, k| {
        let lane = |v: &[f64]| v.iter().skip(k).step_by(l).copied().collect::<Vec<_>>();
        let (x, y) = (lane(a), lane(b));
        let scale = y.iter().fold(1e-300_f64, |s, v| s.max(v.abs())); // nan-ok: all finite, asserted above
        x.iter().zip(&y).fold(m, |m, (x, y)| m.max((x - y).abs() / scale)) // nan-ok: all finite, asserted above
    })
}

/// Every entry with its gradient and Hessian against the textbook formulas over `Dual2`, an
/// exponential per term and nothing shared; and the value run is the value lane.
/// Mutations: `φ''` left out of the second-order lanes; the driver and the mode swapped in a pair
/// whose driver is slower; a gap's rates of the first set.
#[test]
fn the_entries_are_the_textbook_formulas_to_second_order() {
    let l = SECOND.lanes();
    let mut w = 0.0_f64;
    for k in cases(l) {
        let dual = |v: &[f64]| Dual2::<2> {
            value: v[0],
            grad: [v[1], v[2]],
            hess: [[v[3], v[4]], [v[4], v[5]]],
        };
        let x: Vec<_> = k.inputs.chunks(l).map(dual).collect();
        let want: Vec<f64> = k
            .spec
            .reference(&x)
            .iter()
            .flat_map(|d| [d.value, d.grad[0], d.grad[1], d.hess[0][0], d.hess[1][0], d.hess[1][1]])
            .collect();
        let (_, got) = k.forward(SECOND, &k.inputs);
        let e = worst(&got, &want, l);
        assert!(e < 1e-12, "{}: {e:e}", k.name);
        w = w.max(e); // nan-ok: a NaN fails the bound above
        let vals: Vec<f64> = k.inputs.iter().step_by(l).copied().collect();
        let (_, plain) = k.forward(PLAIN, &vals);
        assert!(plain.iter().zip(got.iter().step_by(l)).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    eprintln!("worst relative error {w:e}");
}

/// The gradient lanes against central differences of the value run.
/// Mutation: the sign of `φ'`.
#[test]
fn the_gradient_is_the_values_difference() {
    let mut w = 0.0_f64;
    for k in cases(1) {
        let ob = vec![1.0; k.spec.n_out()];
        let g = k.back(PLAIN, Sweep::Reverse, &k.inputs, &ob);
        for i in (0..k.inputs.len()).filter(|&i| !k.still(i) && k.inputs[i] > 0.0) {
            let at = |s: f64| {
                let mut x = k.inputs.clone();
                x[i] *= 1.0 + s;
                k.forward(PLAIN, &x).1.iter().sum::<f64>()
            };
            let h = 1e-5;
            let fd = (at(h) - at(-h)) / (2.0 * h * k.inputs[i]);
            let size = at(0.0).abs() / k.inputs[i];
            let e = (g[i] - fd).abs() / size;
            assert!(e < 1e-8, "{}, input {i}: {} against {fd}", k.name, g[i]);
            w = w.max(e); // nan-ok: a NaN fails the bound above
        }
    }
    eprintln!("worst difference {w:e}");
}

/// `ōut·(∂out/∂in·d) = (∂out/∂in'·ōut)·d` for every lane of every layout.
/// Mutation: `z̄` not passed to the slower rate.
#[test]
fn the_reverse_is_the_transpose_of_the_forward_over_every_layout() {
    let mut w = 0.0_f64;
    for layout in [PLAIN, FIRST, SECOND, ALONG] {
        let l = layout.lanes();
        let lt = Layout { tan: 1, ..layout };
        let mut seed = 77;
        for k in cases(l) {
            let d: Vec<f64> = (0..k.inputs.len())
                .map(|x| if k.still(x / l) { 0.0 } else { next(&mut seed) - 0.5 })
                .collect();
            let both: Vec<f64> = (0..k.inputs.len() / l)
                .flat_map(|e| [&k.inputs[e * l..][..l], &d[e * l..][..l]].concat())
                .collect();
            let (_, y) = k.forward(lt, &both);
            let ob: Vec<f64> = (0..k.spec.n_out() * l).map(|_| next(&mut seed) - 0.5).collect();
            let left: Vec<f64> =
                (0..k.spec.n_out() * l).map(|x| ob[x] * y[x / l * 2 * l + l + x % l]).collect();
            let ib = k.back(layout, Sweep::Reverse, &k.inputs, &ob);
            let right: Vec<f64> = ib.iter().zip(&d).map(|(a, b)| a * b).collect();
            let size: f64 = left.iter().chain(&right).map(|x| x.abs()).sum();
            let e = (left.iter().sum::<f64>() - right.iter().sum::<f64>()).abs() / size;
            assert!(e < 1e-13, "{layout:?}, {}: {e:e}", k.name);
            w = w.max(e); // nan-ok: a NaN fails the bound above
        }
    }
    eprintln!("worst {w:e}");
}

/// Forward over reverse gives in tangent block `t` what reverse over forward gives with the seed
/// on the outputs' tangent `t`; the curvature sweep of a first-order forward is forward over
/// reverse of the values; and a reverse at leading lanes reads the wider forward.
/// Mutation: `φ'`'s own lanes left at its value.
#[test]
fn the_sweeps_agree_with_each_other() {
    let mut w = 0.0_f64;
    for base in [PLAIN, FIRST, SECOND] {
        let lt = Layout { tan: 2, ..base };
        let (lb, l) = (base.lanes(), lt.lanes());
        let mut seed = 99;
        for k in cases(l) {
            let n_out = k.spec.n_out();
            let s: Vec<f64> = (0..n_out * lb).map(|_| next(&mut seed) - 0.5).collect();
            let mut ob = vec![0.0; n_out * l];
            (0..n_out * lb).for_each(|x| ob[x / lb * l + x % lb] = s[x]);
            let got = k.back(lt, Sweep::TangentReverse, &k.inputs, &ob);
            for t in 0..2 {
                let mut ob = vec![0.0; n_out * l];
                (0..n_out * lb).for_each(|x| ob[x / lb * l + lb + x % lb * 2 + t] = s[x]);
                let want = k.back(lt, Sweep::Reverse, &k.inputs, &ob);
                let pick = |v: &[f64], at: &dyn Fn(usize) -> usize| -> Vec<f64> {
                    let ins = (0..v.len() / l).filter(|&i| !k.still(i));
                    ins.flat_map(|i| (0..lb).map(move |x| i * l + at(x))).map(|i| v[i]).collect()
                };
                let e = worst(&pick(&got, &|x| lb + x * 2 + t), &pick(&want, &|x| x), lb);
                assert!(e < 1e-11, "{base:?}, tangent {t}, {}: {e:e}", k.name);
                w = w.max(e); // nan-ok: a NaN fails the bound above
            }
            if base == PLAIN {
                let same = k.back(FIRST, Sweep::Curvature, &k.inputs, &ob);
                assert!(same.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    let hi = SECOND.lanes();
    for k in cases(hi) {
        let (log, xs) = k.forward(SECOND, &k.inputs);
        for lo in [PLAIN, FIRST] {
            let l = lo.lanes();
            let (x, xs) = (compact(&k.inputs, hi, l), compact(&xs, hi, l));
            let ob: Vec<f64> = xs.iter().map(|x| 1.0 / (1.0 + x.abs())).collect();
            let ib = k.back_of(&log, lo, Sweep::Reverse, &x, &xs, &ob);
            let e = worst(&ib, &k.back(lo, Sweep::Reverse, &x, &ob), l);
            assert!(e < 1e-13, "{lo:?} of a wider forward, {}: {e:e}", k.name);
        }
    }
    eprintln!("worst {w:e}");
}

/// Regular doses with one sampling scheme after each: the call holds a step matrix per distinct
/// time, not per step, and none of the amounts; and the readings are the sums they stand for.
/// Mutations: `ModeWalk::flow` never finds a known gap; an amount that replaces a component's
/// added to it.
#[test]
fn equal_times_share_their_step_matrix() {
    let (k, lam, r) = (1.3_f64, 0.2_f64, 5.0_f64);
    let mut w = ModeWalk::<f64>::new(1, Some(&[0]), Some(&[0]));
    let set = w.rates(Some(k), &[lam]);
    let f = w.functional(vec![(w.mode(0), 0.5)]);
    let mut at = w.start(vec![(0, 50.0, false), (w.rate(0), r, true)]);
    for d in 0..4 {
        if d > 0 {
            // The infusion ends at the second dose.
            let adds = vec![(0, 50.0, false), (w.rate(0), 0.0, true)];
            at = w.flow(at, 6.0, set, adds);
        }
        for t in [0.5, 4.0] {
            let s = w.flow(at, t, set, Vec::new());
            w.read(s, f);
        }
    }
    let (spec, inputs) = w.call();
    assert_eq!((spec.gaps.len(), inputs.len(), w.steps.len()), (3, 5, 12));
    let got = w.finish();
    let doses = |t: f64| -> f64 {
        let since = (0..4).map(|d| t - 6.0 * f64::from(d)).filter(|s| *s >= 0.0);
        since.map(|s| 50.0 * ((-lam * s).exp() - (-k * s).exp()) / (k - lam)).sum()
    };
    let infusion = |t: f64| {
        let run = t.min(6.0);
        r / lam * ((-lam * (t - run)).exp() - (-lam * t).exp())
    };
    for (i, g) in got.iter().enumerate() {
        let t = 6.0 * (i / 2) as f64 + [0.5, 4.0][i % 2];
        let want = 0.5 * (doses(t) + infusion(t));
        assert!((g - want).abs() < 1e-14 * want, "{t}: {g} against {want}");
    }
}
