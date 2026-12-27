use super::*;
use crate::ode::linear_reference;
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

/// A system of `n` states with random lanes, and the calls' inputs: losses on the diagonal, a
/// chain, other couplings here and there, forcing when `forced`.
struct Case {
    n: usize,
    held: Vec<bool>,
    spec: LinSpec,
    inputs: Vec<f64>,
}

const GAPS: [f64; 7] = [0.5, 1.0, 2.0, 0.75, 8.0, 0.5, 24.0];

/// The first start is taken up again after the third gap: a state restarted mid-call.
fn case(seed: &mut u64, n: usize, forced: bool, moving: bool, l: usize) -> Case {
    let w = n + 1;
    let held: Vec<bool> = (0..n * w)
        .map(|x| match (x / w, x % w) {
            (i, j) if j == n => forced && (i == 0 || next(seed) < 0.3),
            (i, j) => i == j || i == j + 1 || next(seed) < 0.2,
        })
        .collect();
    let from: Vec<_> = (0..GAPS.len()).map(|k| [Some(0), None, None, Some(1)][k.min(3)]).collect();
    let from: Vec<_> =
        from.into_iter().enumerate().map(|(k, f)| if k > 3 { None } else { f }).collect();
    let sys = Arc::new(System::of(n, &held));
    let mut inputs = Vec::new();
    let mut push = |v: f64, jets: f64, seed: &mut u64| {
        inputs.push(v);
        inputs.extend((1..l).map(|_| jets * (next(seed) - 0.5)));
    };
    for &e in &sys.src {
        let (i, j) = sys.shape.ent[e];
        let v = if i == j { -0.3 - next(seed) } else { 0.1 + 0.5 * next(seed) };
        push(if j == n { 40.0 * v } else { v }, 1.0, seed);
    }
    for _ in 0..2 * n {
        push(100.0 * next(seed), 10.0, seed);
    }
    for h in GAPS {
        push(h, if moving { 0.2 } else { 0.0 }, seed);
    }
    let spec = LinSpec { sys, from, starts: 2, moving: vec![moving; GAPS.len()] };
    Case { n, held, spec, inputs }
}

impl Case {
    fn args(&self) -> Vec<u32> {
        (0..self.spec.n_in() as u32).collect()
    }
    fn forward(&self, layout: Layout, inputs: &[f64]) -> (Store, Vec<f64>) {
        let (mut store, mut out) =
            (Store::default(), vec![0.0; self.spec.n_out() * layout.lanes()]);
        let at = self.spec.run(layout, &self.args(), inputs, &mut store, true, &mut out);
        assert_eq!(at, Some(0));
        (store, out)
    }
    /// The reverse of `forward` at `layout`, seeded by `ob`.
    fn back(&self, layout: Layout, sweep: Sweep, inputs: &[f64], ob: &[f64]) -> Vec<f64> {
        let (store, xs) = self.forward(layout, inputs);
        let mut ib = vec![0.0; inputs.len()];
        let mut back = Back::default();
        assert!(self.spec.run_rev(
            layout,
            &[sweep],
            &store,
            &mut back,
            0,
            inputs,
            &xs,
            ob,
            &mut ib
        ));
        ib
    }
}

/// The largest `|a − b|` relative to the largest `|b|` of its lane (`l` lanes per value).
fn worst(a: &[f64], b: &[f64], l: usize) -> f64 {
    assert!(a.len() == b.len() && a.iter().chain(b).all(|x| x.is_finite()));
    (0..l).fold(0.0, |m: f64, k| {
        let lane = |v: &[f64]| v.iter().skip(k).step_by(l).copied().collect::<Vec<_>>();
        let (x, y) = (lane(a), lane(b));
        let scale = y.iter().fold(1e-300_f64, |s, v| s.max(v.abs())); // nan-ok: all finite, asserted above
        x.iter().zip(&y).fold(m, |m, (x, y)| m.max((x - y).abs() / scale)) // nan-ok: all finite, asserted above
    })
}

fn cases(l: usize) -> Vec<Case> {
    let mut seed = 0x2545_F491_4F6C_DD1D;
    (0..48).map(|c| case(&mut seed, 1 + c % 6, c % 2 == 0, c % 4 > 1, l)).collect()
}

/// Every state, with its gradient and Hessian, against the textbook formulas over `Dual2`: one
/// dense exponential per gap, nothing shared, no zero skipped. Starts taken up mid-call, forcing,
/// and gaps with derivatives of their own.
/// Mutations: a family matched on the gap's value alone; the forcing column not scaled back; the
/// second-order products of two first-order lanes dropped.
#[test]
fn a_call_is_the_textbook_exponential_to_second_order() {
    let l = SECOND.lanes();
    let mut w = 0.0_f64;
    for (c, k) in cases(l).iter().enumerate() {
        let dual = |v: &[f64]| Dual2::<2> {
            value: v[0],
            grad: [v[1], v[2]],
            hess: [[v[3], v[4]], [v[4], v[5]]],
        };
        let x: Vec<_> = k.inputs.chunks(l).map(dual).collect();
        let (n, ns) = (k.n, GAPS.len());
        let zero = Dual2::from_f64(0.0);
        let (mut a, mut b) = (vec![zero; n * n], vec![zero; n]);
        for (&e, v) in k.spec.sys.src.iter().zip(&x) {
            let (i, j) = k.spec.sys.shape.ent[e];
            *(if j == n { &mut b[i] } else { &mut a[i * n + j] }) = *v;
        }
        assert_eq!(k.held.iter().filter(|h| **h).count(), k.spec.sys.src.len());
        let rest = &x[k.spec.sys.src.len()..];
        let want = linear_reference::flow(&a, &b, &rest[..2 * n], &k.spec.from, &rest[2 * n..]);
        let want: Vec<f64> = want
            .expect("exists")
            .iter()
            .flat_map(|d| [d.value, d.grad[0], d.grad[1], d.hess[0][0], d.hess[1][0], d.hess[1][1]])
            .collect();
        let (_, got) = k.forward(SECOND, &k.inputs);
        assert_eq!(want.len(), n * ns * l);
        let e = worst(&got, &want, l);
        assert!(e < 1e-12, "case {c}: {e:e}");
        w = w.max(e); // nan-ok: a NaN fails the bound above
                      // The value run is the value lane.
        let vals: Vec<f64> = k.inputs.iter().step_by(l).copied().collect();
        let (_, plain) = k.forward(PLAIN, &vals);
        assert!(plain.iter().zip(got.iter().step_by(l)).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    eprintln!("worst relative error {w:e}");
}

/// `ōut·(∂out/∂in·d) = (∂out/∂in'·ōut)·d` for every lane of every layout, the left side from the
/// forward along a tangent.
/// Mutations: a seed of one power not added up; `X̄ += C̄·X'` without `X'·C̄`; `Q̄`'s sign; a lane
/// table's run with the wrong index standing still.
#[test]
fn the_reverse_is_the_transpose_of_the_forward_over_every_layout() {
    let mut w = 0.0_f64;
    for layout in [PLAIN, FIRST, SECOND, ALONG, Layout { tan: 2, ..FIRST }] {
        let l = layout.lanes();
        // A direction beside every lane: the layout's tangents along one more tangent block.
        let (lb, tan) = (layout.base_lanes(), layout.tan as usize);
        if tan > 0 {
            // Two tangent blocks have no layout of their own; the next test covers them.
            continue;
        }
        let lt = Layout { tan: 1, ..layout };
        let mut seed = 77;
        for k in cases(l) {
            let d: Vec<f64> = (0..k.inputs.len())
                .map(|x| {
                    // A gap that stands still has no direction.
                    let fixed = x >= k.inputs.len() - GAPS.len() * l && !k.spec.moving[0];
                    if fixed {
                        0.0
                    } else {
                        next(&mut seed) - 0.5
                    }
                })
                .collect();
            let both: Vec<f64> = (0..k.inputs.len() / l)
                .flat_map(|e| [&k.inputs[e * l..][..l], &d[e * l..][..l]].concat())
                .collect();
            let (_, y) = k.forward(lt, &both);
            let ob: Vec<f64> = (0..k.spec.n_out() * l).map(|_| next(&mut seed) - 0.5).collect();
            let left: Vec<f64> = (0..k.spec.n_out())
                .flat_map(|o| (0..lb).map(move |x| (o, x)))
                .map(|(o, x)| ob[o * l + x] * y[o * 2 * l + lb + x])
                .collect();
            let ib = k.back(layout, Sweep::Reverse, &k.inputs, &ob);
            let right: Vec<f64> = ib.iter().zip(&d).map(|(a, b)| a * b).collect();
            let size: f64 = left.iter().chain(&right).map(|x| x.abs()).sum();
            let e = (left.iter().sum::<f64>() - right.iter().sum::<f64>()).abs() / size;
            assert!(e < 1e-13, "{layout:?}: {e:e}");
            w = w.max(e); // nan-ok: a NaN fails the bound above
        }
    }
    eprintln!("worst {w:e}");
}

/// Forward over reverse gives in its tangent block `t` what reverse over forward gives when the
/// seed sits on the output's tangent `t`; and the curvature sweep of a first-order forward is
/// forward over reverse of the values. A reverse at a layout's leading lanes reads the wider
/// forward.
/// Mutations: the product rule's second half dropped in `entries`; a kept matrix read at the
/// reverse's stride.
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
                    // A gap that stands still has no adjoint a reader wants.
                    let ins = v.len() / l - if k.spec.moving[0] { 0 } else { GAPS.len() };
                    (0..ins * lb).map(|x| v[x / lb * l + at(x % lb)]).collect()
                };
                let e = worst(&pick(&got, &|x| lb + x * 2 + t), &pick(&want, &|x| x), lb);
                assert!(e < 1e-12, "{base:?}, tangent {t}: {e:e}");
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
        let (store, xs) = k.forward(SECOND, &k.inputs);
        for lo in [PLAIN, FIRST] {
            let l = lo.lanes();
            let (x, xs) = (compact(&k.inputs, hi, l), compact(&xs, hi, l));
            let ob: Vec<f64> = xs.iter().map(|x| 1.0 / (1.0 + x.abs())).collect();
            let (mut ib, mut back) = (vec![0.0; x.len()], Back::default());
            assert!(k.spec.run_rev(
                lo,
                &[Sweep::Reverse],
                &store,
                &mut back,
                0,
                &x,
                &xs,
                &ob,
                &mut ib
            ));
            let e = worst(&ib, &k.back(lo, Sweep::Reverse, &x, &ob), l);
            assert!(e < 1e-13, "{lo:?} of a wider forward: {e:e}");
        }
    }
    eprintln!("worst {w:e}");
}

/// Gaps that scale to one matrix share its approximant and its squarings, across calls, and the
/// reverse goes back through each once: twice the observations at the same gaps cost their own
/// matrix-vector products and nothing else. Counted.
/// Mutations: `Store::fam` never finds one; a group per gap.
#[test]
fn exponentials_and_their_adjoints_are_shared() {
    let mut seed = 5;
    let mut k = case(&mut seed, 5, true, false, 1);
    // Long enough that every one of them scales (the diagonal is at least 0.3).
    let at = k.inputs.len() - GAPS.len();
    k.inputs[at..].iter_mut().for_each(|h| *h *= 40.0);
    let ob = vec![1.0; k.spec.n_out()];
    let count = |calls: usize| {
        MADDS.with(|c| c.set(0));
        let (mut store, mut xs) = (Store::default(), Vec::new());
        for c in 0..calls {
            let mut out = vec![0.0; ob.len()];
            let at = k.spec.run(PLAIN, &k.args(), &k.inputs, &mut store, true, &mut out);
            assert_eq!(at, Some(c));
            xs.push(out);
        }
        let fwd = MADDS.with(|c| c.replace(0));
        let (mut back, mut ib) = (Back::default(), vec![0.0; k.inputs.len()]);
        for c in (0..calls).rev() {
            let s = [Sweep::Reverse];
            assert!(k
                .spec
                .run_rev(PLAIN, &s, &store, &mut back, c, &k.inputs, &xs[c], &ob, &mut ib));
        }
        // 20·2ᵏ and 30·2ᵏ.
        assert_eq!(store.shared(), (2, 2));
        (fwd, MADDS.with(|c| c.get()), ib)
    };
    let ((f1, r1, g1), (f2, r2, g2)) = (count(1), count(2));
    let apply = (k.spec.sys.shape.apply[FWD].t.len() * GAPS.len()) as u64;
    assert_eq!((f2 - f1, r2 - r1), (apply, 2 * apply));
    assert!(f1 > 5 * apply && r1 > 5 * apply, "{f1} and {r1} of {apply}");
    assert!(worst(&g2, &g1.iter().map(|x| 2.0 * x).collect::<Vec<_>>(), 1) < 1e-14);
}

/// Two calls on matrices equal as numbers but not as functions of the inputs (two occasions whose
/// κ are both 0) share the forward's matrices, and each gets the adjoint of its own.
/// Mutation: a group matched on `twin` instead of the slots → the first call takes both.
#[test]
fn equal_numbers_from_different_slots_keep_their_adjoints_apart() {
    let mut seed = 5;
    let k = case(&mut seed, 3, false, false, 1);
    let n = k.inputs.len() as u32;
    let slots: [Vec<u32>; 2] = [(0..n).collect(), (n..2 * n).collect()];
    let mut store = Store::default();
    let mut out = vec![0.0; k.spec.n_out()];
    let alone = k.forward(PLAIN, &k.inputs).0.shared();
    for s in &slots {
        k.spec.run(PLAIN, s, &k.inputs, &mut store, true, &mut out).expect("runs");
    }
    assert_eq!(store.shared(), (alone.0, 2 * alone.1));
    let mut back = Back::default();
    let mut run = |call: usize, ob: f64| {
        let mut ib = vec![0.0; k.inputs.len()];
        let ob = vec![ob; out.len()];
        let s = [Sweep::Reverse];
        assert!(k.spec.run_rev(PLAIN, &s, &store, &mut back, call, &k.inputs, &out, &ob, &mut ib));
        ib
    };
    let (second, first) = (run(1, 1.0), run(0, 0.0));
    assert!(first.iter().all(|x| *x == 0.0), "the second call's seeds reached the first");
    assert!(second[..k.spec.sys.src.len()].iter().all(|x| *x != 0.0));
}

/// Two systems that read one set of slots into different entries are two systems: the coupling
/// feeds state 1 from state 0 in the first and state 0 from state 1 in the second.
/// Mutation: a generator matched on its slots alone → the second call repeats the first.
#[test]
fn one_set_of_slots_in_two_patterns_is_two_systems() {
    // `[A | b]`, two rows of three: the diagonal and one coupling, in an order of its own each.
    let held = [[true, false, false, true, true, false], [true, true, false, false, true, false]];
    // The entries in row order: `(a₀₀, a₁₀, a₁₁)` and `(a₀₀, a₀₁, a₁₁)`.
    let inputs = [-1.0, 0.5, -1.0, 1.0, 1.0, 1.0];
    let args: Vec<u32> = (0..6).collect();
    let mut store = Store::default();
    let e = (-1.0_f64).exp();
    for (h, want) in held.iter().zip([[e, 1.5 * e], [1.5 * e, e]]) {
        let spec = LinSpec {
            sys: Arc::new(System::of(2, h)),
            from: vec![Some(0)],
            starts: 1,
            moving: vec![false],
        };
        let mut out = [0.0; 2];
        spec.run(PLAIN, &args, &inputs, &mut store, true, &mut out).expect("runs");
        assert!(worst(&out, &want, 1) < 1e-15, "{out:?} against {want:?}");
    }
}

/// The zeros of a system cost nothing (#3003: a sparse chain at dense cost was 3 to 10 times
/// slower): a six-state chain takes under half of the multiply-adds of the full system of its
/// size, forward and reverse. Counted.
/// Mutation: `System::of` on an all-true pattern -> equal counts.
#[test]
fn a_sparse_system_costs_its_own_entries() {
    let n = 6;
    let cost = |full: bool| {
        let held: Vec<bool> = (0..n * (n + 1))
            .map(|x| full || x % (n + 1) == x / (n + 1) || x % (n + 1) + 1 == x / (n + 1))
            .collect();
        let sys = Arc::new(System::of(n, &held));
        let entry = |&e: &usize| if sys.shape.ent[e].0 == sys.shape.ent[e].1 { -0.9 } else { 0.1 };
        let mut inputs: Vec<f64> = sys.src.iter().map(entry).collect();
        inputs.extend((0..n).map(|i| 1.0 + i as f64));
        inputs.push(3.0);
        let spec = LinSpec { sys, from: vec![Some(0)], starts: 1, moving: vec![false] };
        let args: Vec<u32> = (0..inputs.len() as u32).collect();
        MADDS.with(|c| c.set(0));
        let (mut store, mut xs) = (Store::default(), vec![0.0; n]);
        assert!(spec.run(PLAIN, &args, &inputs, &mut store, true, &mut xs).is_some());
        let (mut back, mut ib) = (Back::default(), vec![0.0; inputs.len()]);
        let s = [Sweep::Reverse];
        assert!(spec.run_rev(PLAIN, &s, &store, &mut back, 0, &inputs, &xs, &[1.0; 6], &mut ib));
        MADDS.with(|c| c.get())
    };
    let (chain, full) = (cost(false), cost(true));
    eprintln!("multiply-adds: chain {chain}, full {full}");
    assert!(chain > 0 && 2 * chain < full, "{chain} of {full}");
}

/// Where no exponential exists the call says so: a value that is not finite, a negative gap, a
/// norm past every squaring, a state that overflows.
#[test]
fn a_call_without_an_exponential_declines() {
    let flow = |a: f64, b: f64, x: f64, h: f64| flow_f64(&[a], &[b], &[x], &[Some(0)], &[h]);
    assert_eq!(flow(0.0, 0.0, 3.0, 2.0), Some(vec![3.0]));
    let y = flow(-0.5, 2.0, 3.0, 2.0).expect("exists")[0];
    assert!((y - (3.0 * (-1.0_f64).exp() + 4.0 * (1.0 - (-1.0_f64).exp()))).abs() < 1e-15 * 8.0);
    for (a, b, x, h) in [
        (f64::NAN, 0.0, 1.0, 1.0),
        (-1.0, f64::INFINITY, 1.0, 1.0),
        (-1.0, 0.0, 1.0, -1.0),
        (-1e30, 0.0, 1.0, 1.0),
        (700.0, 0.0, 1e300, 1.0),
    ] {
        assert_eq!(flow(a, b, x, h), None, "{a} {b} {x} {h}");
    }
}

/// A kept forward mapped to fewer lanes reverses as the wider one does at those lanes, with a
/// forcing and moving gaps, whose generators the reverse reads too.
/// Mutation: `Store::map` keeps no generators (it did: every projected rows pass of a linear
/// model panicked).
#[test]
fn a_mapped_forward_reverses_as_the_wider_one() {
    let mut seed = 0x51ED_270B;
    let (hi, lo) = (SECOND.lanes(), FIRST.lanes());
    for c in 0..12 {
        let k = case(&mut seed, 2 + c % 4, c % 2 == 0, c % 3 != 0, hi);
        let (store, xs) = k.forward(SECOND, &k.inputs);
        let narrow = |v: &[f64]| compact(v, hi, lo);
        let (x, xs) = (narrow(&k.inputs), narrow(&xs));
        let ob: Vec<f64> = (0..xs.len()).map(|_| next(&mut seed) - 0.5).collect();
        let back = |store: &Store| {
            let mut ib = vec![0.0; x.len()];
            let (sw, mut bk) = ([Sweep::Reverse], Back::default());
            assert!(k.spec.run_rev(FIRST, &sw, store, &mut bk, 0, &x, &xs, &ob, &mut ib));
            ib
        };
        let (want, got) = (back(&store), back(&store.map(lo, &narrow)));
        assert!(want.iter().any(|v| *v != 0.0));
        assert!(want.iter().zip(&got).all(|(a, b)| a == b), "case {c}");
    }
}

/// A table's runs and levels, found in passes over its entries, are those of the plain searches: per
/// entry through all runs so far, and per level from the first entry again at each change. (Those are
/// quadratic in the lanes: a covariance step with 50 effects took 16 times as long, #3735.)
#[test]
fn a_tables_runs_and_levels_are_those_of_the_plain_searches() {
    let plain_runs = |list: &[(usize, usize, usize)]| {
        let mut out: Vec<Run> = Vec::new();
        for &(o, u, v) in list {
            let fits = |r: &Run| {
                let e = r.len;
                [Still::V, Still::U, Still::O].into_iter().find(|&s| {
                    let at = |i: usize, still: bool| if still { i } else { i + e };
                    let to =
                        (at(r.o, s == Still::O), at(r.u, s == Still::U), at(r.v, s == Still::V));
                    (e == 1 || s == r.still) && (o, u, v) == to
                })
            };
            let best = (0..out.len()).filter(|&i| fits(&out[i]).is_some());
            match best.max_by_key(|&i| out[i].len) {
                Some(i) => {
                    out[i].still = fits(&out[i]).unwrap();
                    out[i].len += 1;
                }
                None => out.push(Run { still: Still::V, o, u, v, len: 1 }),
            }
        }
        out
    };
    let packed = |n: u16, tan: u8| Layout { n, m: n * (n + 1) / 2, th: false, wide: false, tan };
    let first = |n: u16, tan: u8| Layout { n, m: 0, th: false, wide: false, tan };
    let along = |n: u16, tan: u8| Layout { n, m: 1, th: true, wide: false, tan };
    for layout in [packed(4, 0), packed(3, 2), packed(9, 1), first(6, 3), along(5, 0), along(4, 1)]
    {
        for sweep in [Sweep::Forward, Sweep::Reverse] {
            let l = layout.lanes();
            let all = entries(layout, sweep);
            let table = build(layout, sweep, Closed::No, &full(l), &full(l));
            assert_eq!(table.runs, plain_runs(&all), "{layout:?} {sweep:?}");
            let fwd = sweep == Sweep::Forward;
            let split = |&(_, u, v): &(usize, usize, usize)| if fwd { (u, v) } else { (v, u) };
            let rest: Vec<_> = all.iter().copied().filter(|e| split(e) != (0, e.0)).collect();
            let mut level = vec![0; l];
            while rest.iter().any(|e| {
                let need = level[split(e).1] + 1;
                let up = level[e.0] < need;
                level[e.0] = level[e.0].max(need); // nan-ok: whole numbers
                up
            }) {}
            assert_eq!(table.levels.len(), level.iter().max().unwrap() + 1, "{layout:?} {sweep:?}");
            for (k, (own, sub)) in table.levels.iter().enumerate() {
                let lanes: Vec<_> = (0..l).filter(|&i| level[i] == k).map(|i| (i, i, 0)).collect();
                let of: Vec<_> = rest.iter().copied().filter(|e| level[e.0] == k).collect();
                assert_eq!((own, sub), (&plain_runs(&lanes), &plain_runs(&of)), "{layout:?} {k}");
            }
        }
    }
}
