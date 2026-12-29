//! Closed-form predictions against a reference that shares nothing with them: the records walked
//! one by one, the amounts carried by matrix exponentials, over dosing designs drawn at random.
//!
//! The value and the gradient of a closed form are one function, and so are the plan's value and
//! the native one up to the event order, so a wrong state passes every parity check between them.
//! The designs put samples on doses, on lagged arrivals and on infusion ends, doses of every kind
//! into every compartment, steady states, resets, covariates that change, and rates of 0.

use crate::parser::model_parser::parse_model_string;
use crate::types::CompiledModel;

/// `[CL, V, Q, V2, Q3, V3, KA, F, LAG, D]`, one per record.
type Pars = [f64; 10];
const NAMES: [&str; 10] = ["CL", "V", "Q", "V2", "Q3", "V3", "KA", "F", "LAG", "D"];
const CL: usize = 0;
const V: usize = 1;
const Q: usize = 2;
const V2: usize = 3;
const Q3: usize = 4;
const V3: usize = 5;
const KA: usize = 6;
const F: usize = 7;
const LAG: usize = 8;
const D: usize = 9;

#[derive(Clone, Copy, Debug)]
struct Row {
    t: f64,
    evid: u8,
    amt: f64,
    /// 1-based.
    cmt: usize,
    /// As a data set's: 0 a bolus, `-2` a modelled duration, else the rate.
    rate: f64,
    ii: f64,
    ss: bool,
    p: Pars,
}

/// The `evid` of a readout: no record, it has the parameters of the next one.
const READ: u8 = 9;

type Mat = Vec<Vec<f64>>;

fn mul(a: &Mat, b: &Mat) -> Mat {
    let n = a.len();
    let cell = |i: usize, j: usize| (0..n).map(|k| a[i][k] * b[k][j]).sum();
    (0..n).map(|i| (0..n).map(|j| cell(i, j)).collect()).collect()
}

/// `e^A` by its series after halvings.
fn expm(a: &Mat) -> Mat {
    let n = a.len();
    let norm = a.iter().map(|r| r.iter().map(|x| x.abs()).sum::<f64>()).fold(0.0, f64::max); // nan-ok: every entry comes from finite rates, and an infinite norm is asserted below
    assert!(norm.is_finite());
    let s = (norm * 8.0).log2().ceil().max(0.0) as i32;
    let small: Mat = a.iter().map(|r| r.iter().map(|x| x / 2f64.powi(s)).collect()).collect();
    let unit = |i: usize, j: usize| f64::from(u8::from(i == j));
    let mut e: Mat = (0..n).map(|i| (0..n).map(|j| unit(i, j)).collect()).collect();
    for k in (1..=14).rev() {
        e = mul(&small, &e);
        for (i, r) in e.iter_mut().enumerate() {
            r.iter_mut().for_each(|x| *x /= f64::from(k));
            r[i] += 1.0;
        }
    }
    (0..s).fold(e, |e, _| mul(&e, &e))
}

fn solve(mut a: Mat, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    for i in (0..n).rev() {
        let known: f64 = (i + 1..n).map(|k| a[i][k] * b[k]).sum();
        b[i] = (b[i] - known) / a[i][i];
    }
    b
}

/// A disposition: `nc` compartments, with a depot first where `oral`.
#[derive(Clone, Copy)]
struct Shape {
    nc: usize,
    oral: bool,
}

impl Shape {
    fn n(self) -> usize {
        self.nc + usize::from(self.oral)
    }
    fn matrix(self, p: &Pars) -> Mat {
        let (n, c) = (self.n(), usize::from(self.oral));
        let mut a = vec![vec![0.0; n]; n];
        let mut from_to = |i: usize, j: usize, k: f64| {
            a[i][i] -= k;
            a[j][i] += k;
        };
        if self.oral {
            from_to(0, 1, p[KA]);
        }
        for (j, (q, v)) in [(p[Q], p[V2]), (p[Q3], p[V3])].into_iter().take(self.nc - 1).enumerate()
        {
            from_to(c, c + 1 + j, q / p[V]);
            from_to(c + 1 + j, c, q / v);
        }
        a[c][c] -= p[CL] / p[V];
        a
    }
    /// The amounts `t` after `x` under the inputs `r`.
    fn flow(self, x: &[f64], p: &Pars, r: &[f64], t: f64) -> Vec<f64> {
        let n = self.n();
        let mut a = self.matrix(p);
        for (row, &r) in a.iter_mut().zip(r) {
            row.push(r);
        }
        a.push(vec![0.0; n + 1]);
        a.iter_mut().flatten().for_each(|x| *x *= t);
        let e = expm(&a);
        (0..n).map(|i| (0..n).map(|j| e[i][j] * x[j]).sum::<f64>() + e[i][n]).collect()
    }
    /// The amounts `phase` after the start of the newest of infinitely many doses, one every
    /// `ii`, that one's own input aside where it still runs: zeros where the dose reaches a
    /// compartment that never empties.
    fn steady(self, p: &Pars, d: &Dose, ii: f64, phase: f64) -> Vec<f64> {
        let n = self.n();
        let a = self.matrix(p);
        // What the dose reaches, each of which must empty.
        let mut seen = vec![false; n];
        seen[d.slot] = true;
        for _ in 0..n {
            for j in 0..n {
                if (0..n).any(|i| seen[i] && a[j][i] != 0.0) {
                    seen[j] = true;
                }
            }
        }
        if (0..n).any(|i| seen[i] && a[i][i] == 0.0) {
            return vec![0.0; n];
        }
        let zero = vec![0.0; n];
        // One dose's amounts `t` after its start, input included.
        let one = |t: f64| -> Vec<f64> {
            let mut x = zero.clone();
            if d.window == 0.0 {
                x[d.slot] = d.amt;
                return self.flow(&x, p, &zero, t);
            }
            let mut r = zero.clone();
            r[d.slot] = d.amt / d.window;
            let x = self.flow(&x, p, &r, t.min(d.window));
            self.flow(&x, p, &zero, (t - d.window).max(0.0))
        };
        // Those whose input is over are a geometric series.
        let mut k = 0;
        let mut x = zero.clone();
        while phase + ii * f64::from(k) < d.window {
            let more = one(phase + ii * f64::from(k));
            x.iter_mut().zip(more).for_each(|(x, y)| *x += y);
            k += 1;
        }
        let at: Mat = a.iter().map(|r| r.iter().map(|x| x * ii).collect()).collect();
        let mut m = expm(&at);
        for (i, r) in m.iter_mut().enumerate() {
            r.iter_mut().enumerate().for_each(|(j, x)| {
                let off = !seen[i] || !seen[j];
                *x = f64::from(u8::from(i == j)) - if off { 0.0 } else { *x };
            });
        }
        let rest = solve(m, one(phase + ii * f64::from(k)));
        x.iter().zip(rest).map(|(a, b)| a + b).collect()
    }
    /// The central concentration at every `EVID=0` record (and at every [`READ`]).
    fn walk(self, rows: &[Row]) -> Vec<f64> {
        let n = self.n();
        let mut x = vec![0.0; n];
        let mut now = rows[0].t;
        // Boluses to come, and inputs `[from, to)`.
        let mut due: Vec<(f64, usize, f64)> = Vec::new();
        let mut on: Vec<(f64, f64, usize, f64)> = Vec::new();
        let mut out = Vec::new();
        for r in rows {
            // An interval has the parameters of the record that ends it.
            loop {
                let ends = on.iter().flat_map(|w| [w.0, w.1]).chain(due.iter().map(|d| d.0));
                let next = ends.filter(|&t| t > now && t < r.t).fold(r.t, f64::min); // nan-ok: record and dose times, finite by construction
                let mid = 0.5 * (now + next);
                let mut rates = vec![0.0; n];
                on.iter().filter(|w| w.0 < mid && mid < w.1).for_each(|w| rates[w.2] += w.3);
                if next > now {
                    x = self.flow(&x, &r.p, &rates, next - now);
                    now = next;
                }
                due.retain(|&(t, slot, amt)| {
                    if t <= now {
                        x[slot] += amt;
                    }
                    t > now
                });
                if now >= r.t {
                    break;
                }
            }
            if matches!(r.evid, 3 | 4) {
                x = vec![0.0; n];
                due.clear();
                on.clear();
            }
            if matches!(r.evid, 1 | 4) {
                let d = Dose::of(r);
                let rate = if d.window > 0.0 { d.amt / d.window } else { 0.0 };
                if r.ss {
                    due.clear();
                    on.clear();
                    let phase = if d.lag > 0.0 { r.ii - d.lag } else { 0.0 };
                    x = self.steady(&r.p, &d, r.ii, phase);
                    // At its own arrival the train ends with this dose, which comes below.
                    if d.lag == 0.0 && d.window == 0.0 && x[d.slot] != 0.0 {
                        x[d.slot] -= d.amt;
                    }
                    let mut left = d.window - phase - if d.lag > 0.0 { 0.0 } else { r.ii };
                    while left > 0.0 {
                        on.push((r.t, r.t + left, d.slot, rate));
                        left -= r.ii;
                    }
                }
                if d.window > 0.0 {
                    on.push((r.t + d.lag, r.t + d.lag + d.window, d.slot, rate));
                } else if d.lag > 0.0 {
                    due.push((r.t + d.lag, d.slot, d.amt));
                } else {
                    x[d.slot] += d.amt;
                }
            }
            if matches!(r.evid, 0 | READ) {
                out.push(x[usize::from(self.oral)] / r.p[V]);
            }
        }
        out
    }
}

struct Dose {
    slot: usize,
    amt: f64,
    lag: f64,
    window: f64,
}

impl Dose {
    /// A bare `F` and lag are the first compartment's.
    fn of(r: &Row) -> Dose {
        let first = r.cmt == 1;
        let amt = if first { r.p[F] * r.amt } else { r.amt };
        let window = match r.rate {
            0.0 => 0.0,
            -2.0 => r.p[D],
            rate => amt / rate,
        };
        Dose { slot: r.cmt - 1, amt, lag: if first { r.p[LAG] } else { 0.0 }, window }
    }
}

/// The model of `shape` with the parameters `used` read from the data, a random effect on each.
fn model(shape: Shape, used: &[usize]) -> CompiledModel {
    let mut pk = match shape.nc {
        1 => "cl=CL, v=V".to_string(),
        2 => "cl=CL, v1=V, q=Q, v2=V2".to_string(),
        _ => "cl=CL, v1=V, q2=Q, v2=V2, q3=Q3, v3=V3".to_string(),
    };
    let central = 1 + usize::from(shape.oral);
    let name = |k: usize| if k == D { format!("D{central}") } else { NAMES[k].to_string() };
    for (k, arg) in [(KA, ", ka=KA"), (F, ", f=F"), (LAG, ", lagtime=LAG")] {
        pk += if used.contains(&k) { arg } else { "" };
    }
    let lines = |f: &dyn Fn(usize) -> String| used.iter().map(|&k| f(k)).collect::<String>();
    parse_model_string(&format!(
        "[parameters]\n  theta ONE(1.0, 0.1, 10.0)\n{}  sigma ADD ~ 0.01\n[individual_parameters]\n{}\
         [structural_model]\n  pk {}_cpt_{}({pk})\n[covariates]\n{}[error_model]\n  DV ~ additive(ADD)\n",
        lines(&|k| format!("  omega ETA_{0} ~ 0.09\n", NAMES[k])),
        lines(&|k| format!("  {0} = ONE * X{1} * exp(ETA_{1})\n", name(k), NAMES[k])),
        ["one", "two", "three"][shape.nc - 1],
        if shape.oral { "oral" } else { "iv" },
        lines(&|k| format!("  X{0} continuous\n", NAMES[k])),
    ))
    .expect("the model parses")
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
    fn of<T: Copy>(&mut self, x: &[T]) -> T {
        x[self.below(x.len())]
    }
}

/// A subject's records, in the reader's order at equal times.
fn design(g: &mut Rng, shape: Shape, used: &[usize]) -> Vec<Row> {
    let central = 1 + usize::from(shape.oral);
    let mut p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 2.5];
    for k in [F, LAG] {
        if used.contains(&k) {
            p[k] = if k == F { 0.8 } else { g.of(&[0.5, 0.5, 0.25]) };
        }
    }
    // One of the exchanges, or the absorption, is none in some.
    for k in [Q, Q3, KA] {
        if g.below(6) == 0 {
            p[k] = 0.0;
        }
    }
    let moves = g.below(2) == 1;
    let resets = g.below(3) == 0;
    let mut rows: Vec<Row> = Vec::new();
    let blank =
        |t: f64, evid: u8| Row { t, evid, amt: 0.0, cmt: 1, rate: 0.0, ii: 0.0, ss: false, p };
    let mut t = 0.0;
    for k in 0..3 + g.below(3) {
        let mut r = Row {
            evid: if k > 0 && resets && g.below(3) == 0 { 4 } else { 1 },
            amt: g.of(&[100.0, 60.0]),
            cmt: 1 + g.below(shape.n()),
            rate: g.of(&[0.0, 0.0, 20.0, 40.0]),
            ..blank(t, 1)
        };
        if used.contains(&D) && r.cmt == central && g.below(2) == 0 {
            r.rate = -2.0;
        }
        if g.below(4) == 0 {
            (r.ss, r.ii) = (true, g.of(&[2.0, 6.0, 12.0]));
        }
        rows.push(r);
        // Samples where something happens, and between.
        let d = Dose::of(&r);
        for at in [0.0, d.lag, d.window, d.lag + d.window, 0.25, 1.5, 4.0] {
            if g.below(2) == 0 {
                rows.push(blank(t + at, 0));
            }
        }
        if g.below(4) == 0 {
            rows.push(blank(t + 1.0, 2));
        }
        if resets && g.below(4) == 0 {
            rows.push(blank(t + 2.0, 3));
        }
        t += g.of(&[0.5, 2.0, 6.0, 12.0]);
    }
    rows.push(blank(t + 5.0, 0));
    let order = |r: &Row| [3, 1, 2, 0, 0][usize::from(r.evid)];
    rows.sort_by(|a, b| a.t.total_cmp(&b.t).then(order(a).cmp(&order(b))));
    rows.dedup_by(|a, b| a.evid == 0 && b.evid == 0 && a.t == b.t);
    // A reset between a dose and a sample at one time would make the order the reader's own.
    if moves {
        // Parameters that change with the records, a rate of 0 coming and going among them.
        let mut f = [1.0; 10];
        let mut last = f64::NAN;
        for r in &mut rows {
            if r.t != last {
                last = r.t;
                for k in [CL, V, Q, V2, Q3, V3, KA] {
                    f[k] = g.of(&[1.0, 0.7, 1.3]);
                }
                let k = g.of(&[Q, Q3, KA]);
                f[k] = if g.below(4) == 0 { 0.0 } else { f[k] };
            }
            r.p.iter_mut().zip(f).for_each(|(p, f)| *p *= f);
        }
    }
    rows
}

fn subject(rows: &[Row], used: &[usize], m: &CompiledModel) -> crate::types::Subject {
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,SS");
    used.iter().for_each(|&k| csv += &format!(",X{}", NAMES[k]));
    for r in rows {
        let dose = matches!(r.evid, 1 | 4);
        let (dv, mdv) = if r.evid == 0 { ("1", 0) } else { (".", 1) };
        let amt = if dose { r.amt.to_string() } else { ".".into() };
        csv += &format!(
            "\n1,{:?},{dv},{},{amt},{},{:?},{mdv},{:?},{}",
            r.t,
            r.evid,
            r.cmt,
            r.rate,
            r.ii,
            u8::from(r.ss)
        );
        used.iter().for_each(|&k| csv += &format!(",{:?}", r.p[k]));
    }
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("ferx_walk_{}_{k}.csv", std::process::id()));
    std::fs::write(&path, csv + "\n").expect("written");
    let covs: Vec<&str> = m.referenced_covariates.iter().map(String::as_str).collect();
    let pop = crate::io::datareader::read_nonmem_csv(&path, Some(&covs), None).expect("read");
    let _ = std::fs::remove_file(&path);
    pop.subjects.into_iter().next().expect("a subject")
}

const SHAPES: [Shape; 6] = [
    Shape { nc: 1, oral: false },
    Shape { nc: 1, oral: true },
    Shape { nc: 2, oral: false },
    Shape { nc: 2, oral: true },
    Shape { nc: 3, oral: false },
    Shape { nc: 3, oral: true },
];

/// The structural parameters of `shape`, with `more`.
fn used(shape: Shape, more: &[usize]) -> Vec<usize> {
    let mut u: Vec<usize> = (0..2 * shape.nc).collect();
    u.extend(shape.oral.then_some(KA));
    u.extend(more);
    u
}

/// The native value and the plan's against the reference, the gradient against its differences,
/// and readouts between the records: the worst of each relative to the subject's largest prediction.
fn gaps(shape: Shape, used: &[usize], m: &CompiledModel, rows: &[Row]) -> [f64; 4] {
    let s = subject(rows, used, m);
    let theta = &m.default_params.theta;
    let eta = vec![0.0; used.len()];
    let want = shape.walk(rows);
    let size = want.iter().fold(1e-3, |a: f64, b| a.max(b.abs())); // nan-ok: a NaN in `want` fails each comparison with it below
    let far = |got: &[f64]| {
        assert_eq!(got.len(), want.len());
        let each = got.iter().zip(&want).map(|(a, b)| (a - b).abs() / size);
        each.fold(0.0, |w: f64, x| if x > w || x.is_nan() { x } else { w })
    };
    let native = far(&crate::pk::compute_predictions_with_tv(m, &s, theta, &eta));
    let mut plan = Vec::new();
    let served =
        crate::sens::ode_provider::adjoint::plan_values(m, &s, None, theta, &eta, &mut plan);
    let plan = if served { far(&plan) } else { 0.0 };
    // Readouts between the records, which leave the walk where it is. (Not in a stretch a reset
    // ends, which has the record's before it: `readouts::governing_records`.)
    let mut with = Vec::new();
    let mut at = Vec::new();
    for w in rows.windows(2) {
        with.push(w[0]);
        for part in [0.25, 0.7] {
            let t = w[0].t + part * (w[1].t - w[0].t);
            if t > w[0].t && !matches!(w[1].evid, 3 | 4) {
                at.push(crate::pk::readouts::Readout::after(t));
                with.push(Row { t, evid: READ, ..w[1] });
            }
        }
    }
    with.extend(rows.last());
    let read = crate::pk::readouts::individual_predictions_at::<Vec<f64>>(
        m,
        &s,
        theta,
        &eta,
        &[],
        None,
        &at,
    )
    .expect("readouts");
    let kinds = with.iter().filter(|r| matches!(r.evid, 0 | READ)).map(|r| r.evid);
    let want_read = shape.walk(&with).into_iter().zip(kinds).filter(|x| x.1 == READ);
    let readout = want_read.zip(&read).fold(0.0f64, |w, ((a, _), b)| {
        let e = (a - b).abs() / size;
        if e > w || e.is_nan() {
            e
        } else {
            w
        }
    });
    let grads = crate::sens::provider::subject_eta_grad(m, &s, theta, &eta).expect("a gradient");
    let value = far(&grads.iter().map(|g| g.f).collect::<Vec<_>>());
    // Samples where an event is: the derivative there is one side's.
    let mut events = Vec::new();
    for r in rows.iter().filter(|r| matches!(r.evid, 1 | 4)) {
        let d = Dose::of(r);
        for k in 0..if r.ss { 60 } else { 1 } {
            let back = f64::from(k) * r.ii;
            events.extend([r.t + d.lag, r.t + d.lag + d.window - back]);
        }
    }
    // An end or an arrival that moves onto another record (any, where the parameters change with
    // the records) changes which side of it it is on: the subject has no derivative there.
    let lagged = used.contains(&LAG);
    let varies = rows.iter().any(|r| r.p != rows[0].p);
    let onto = |e: f64| rows.iter().any(|r| (varies || r.evid != 0) && (e - r.t).abs() < 1e-3);
    let mut moving = Vec::new();
    for r in rows.iter().filter(|r| matches!(r.evid, 1 | 4)) {
        let d = Dose::of(r);
        moving.extend((lagged && d.lag > 0.0).then_some(r.t + d.lag));
        for k in 0..if d.window > 0.0 {
            if r.ss {
                60
            } else {
                1
            }
        } else {
            0
        } {
            moving.push(r.t + d.lag + d.window - f64::from(k) * r.ii);
        }
    }
    let kink = moving.iter().any(|&e| onto(e));
    let samples: Vec<f64> = rows.iter().filter(|r| r.evid == 0).map(|r| r.t).collect();
    let mut worst = 0.0f64;
    for (j, &k) in used.iter().enumerate() {
        // Off 0 by a step the reference does not see the rates vanish in.
        let at = |h: f64| {
            let mut rows = rows.to_vec();
            rows.iter_mut().for_each(|r| r.p[k] *= h.exp());
            shape.walk(&rows)
        };
        let h = 1e-4;
        let (a, b, c, d) = (at(h), at(-h), at(2.0 * h), at(-2.0 * h));
        for (i, t) in samples.iter().enumerate() {
            if matches!(k, F | LAG | D) && kink {
                continue;
            }
            if matches!(k, F | LAG | D) && events.iter().any(|e| (e - t).abs() < 1e-3) {
                continue;
            }
            let want = (8.0 * (a[i] - b[i]) - (c[i] - d[i])) / (12.0 * h);
            let e = (grads[i].df_deta[j] - want).abs() / size;
            if e > worst || e.is_nan() {
                worst = e;
            }
        }
    }
    [native, plan.max(value), worst, readout]
}

/// See the module. 720 designs; the worst is 1.8e-13 for the values, 3.6e-9 for the gradient (its
/// differences' own error) and 6e-11 for the readouts, which is the reader's `RESET_TIE_GAP`: it
/// moves a dose listed after a reset at its time by 1e-10 h.
///
/// Mutations, each red here: an edit in place after a branch; a compartment without exchange
/// standing still with the rest; the dose of a steady state that does not exist dropped.
#[test]
fn closed_forms_agree_with_a_walk_by_matrix_exponentials() {
    let mut worst = [0.0f64; 4];
    let mut bad = Vec::new();
    for (i, &shape) in SHAPES.iter().enumerate() {
        for (j, more) in [&[][..], &[F, LAG], &[D]].into_iter().enumerate() {
            let used = used(shape, more);
            let m = model(shape, &used);
            let mut g = Rng(100 * i as u64 + j as u64);
            for n in 0..40 {
                let rows = design(&mut g, shape, &used);
                let e = gaps(shape, &used, &m, &rows);
                if !(e[0] < 1e-10 && e[1] < 1e-10 && e[2] < 1e-7 && e[3] < 5e-10) {
                    bad.push(format!("{} cpt oral {} {more:?} #{n}: {e:?}", shape.nc, shape.oral));
                    if bad.len() == 1 {
                        eprintln!("{rows:#?}\nwant {:?}", shape.walk(&rows));
                    }
                }
                worst.iter_mut().zip(e).for_each(|(w, e)| *w = if e > *w { e } else { *w });
                // nan-ok: listed above
            }
        }
    }
    eprintln!("worst value, plan, gradient, readout {worst:?}");
    assert!(bad.is_empty(), "{} of 720:\n{}", bad.len(), bad.join("\n"));
}

/// A sample exactly on the lagged arrival of an infusion into the depot, with drug left from the
/// dose before: the state it corrects for itself was the walk's own, changed in place, and the
/// infusion was added to it twice (0.5665 at 14 instead of 0.8499).
#[test]
fn a_sample_on_the_arrival_of_a_depot_infusion_leaves_the_walk_alone() {
    let shape = Shape { nc: 1, oral: true };
    let used = used(shape, &[LAG]);
    let p = [5.0, 50.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.0];
    let row = |t: f64, evid: u8, rate: f64| Row {
        t,
        evid,
        amt: 100.0,
        cmt: 1,
        rate,
        ii: 0.0,
        ss: false,
        p,
    };
    let mut rows = vec![row(0.0, 1, 0.0), row(6.0, 0, 0.0), row(12.0, 1, 20.0)];
    rows.extend([12.5, 14.0, 18.0, 24.0].map(|t| row(t, 0, 0.0)));
    assert!((shape.walk(&rows)[2] - 0.8499).abs() < 1e-4, "the reference");
    let e = gaps(shape, &used, &model(shape, &used), &rows);
    assert!(e[0] < 1e-12 && e[1] < 1e-12 && e[2] < 1e-8, "{e:?}");
}

/// Every combination of `Q`, `Q3` and `KA` of 0, superposed and (with a reset) walked: single and
/// steady-state doses into the depot and the central compartment. The random designs reach a
/// static subject with both exchanges 0 too seldom. Mutation: the three rate constants' own
/// formula where both are -> 0 for the one compartment left.
#[test]
fn rates_of_zero_superposed_and_walked() {
    let mut worst = 0.0f64;
    for shape in SHAPES {
        let used = used(shape, &[]);
        let m = model(shape, &used);
        for off in 0..8usize {
            let mut p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 0.0];
            for (bit, k) in [Q, Q3, KA].into_iter().enumerate() {
                p[k] *= f64::from(u8::from(off >> bit & 1 == 0));
            }
            for (cmt, ii) in [(1, 0.0), (1, 12.0), (2, 0.0), (2, 12.0)] {
                if cmt > 1 + usize::from(shape.oral) {
                    continue;
                }
                let row = |t: f64, evid: u8| Row {
                    t,
                    evid,
                    amt: 100.0,
                    cmt,
                    rate: 0.0,
                    ii,
                    ss: evid == 1 && ii > 0.0,
                    p,
                };
                let mut rows = vec![row(0.0, 1), row(3.0, 0), row(6.0, 0)];
                for walked in [false, true] {
                    if walked {
                        rows.extend([row(7.0, 3), row(8.0, 1), row(9.0, 0)]);
                    }
                    let e = gaps(shape, &used, &m, &rows);
                    let fine = e[0] < 1e-12 && e[1] < 1e-12 && e[2] < 1e-8 && e[3] < 1e-12;
                    assert!(
                        fine,
                        "{} oral {} {:?} cmt {cmt} ii {ii}: {e:?}",
                        shape.nc, shape.oral, p
                    );
                    worst = e.into_iter().fold(worst, f64::max); // nan-ok: a NaN fails the bound
                }
            }
        }
    }
    eprintln!("worst {worst:e}");
}

/// An infusion that ends as the next dose arrives, the two times equal or an ULP apart by how they
/// round: the walk crossed both breaks once at each of two bounds. Every start in tenths of an
/// hour is the same subject later, so its gradient is that of the first. Not at the sample on the
/// tie: it is on a kink, one ULP to either side of it or on it by the rounding, and has that
/// side's derivative, which `a_moving_break_on_a_record_has_a_one_sided_derivative` checks.
#[test]
fn a_tie_up_to_rounding_is_a_tie() {
    /// The sample on the tie.
    const TIE: usize = 1;
    let mut worst = [0.0f64; 5];
    let mut signs = [0usize; 3];
    let mut early = 0;
    let mut bad = Vec::new();
    for shape in SHAPES {
        let central = 1 + usize::from(shape.oral);
        for (more, cmt, rate) in [(&[F, LAG][..], 1, 100.0), (&[D], central, -2.0)] {
            let used = used(shape, more);
            let m = model(shape, &used);
            let mut p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 0.9];
            p[LAG] = if used.contains(&LAG) { 0.3 } else { 0.0 };
            for next in [100.0, 0.0] {
                let mut first: Option<Vec<Vec<f64>>> = None;
                for start in [101, 103, 104, 152, 159, 310, 319] {
                    let at = |tenths: i32| f64::from(start + tenths) / 10.0;
                    let row = |t: f64, evid: u8, rate: f64| Row {
                        t,
                        evid,
                        amt: 90.0,
                        cmt,
                        rate,
                        ii: 0.0,
                        ss: false,
                        p,
                    };
                    // On the arrival, or for an infusion as its time in tenths reads.
                    let on_tie = at(9) + p[LAG];
                    let read = at(9 + (10.0 * p[LAG]) as i32);
                    let sample = if next > 0.0 { read } else { on_tie };
                    early += usize::from(sample < on_tie);
                    // The reset keeps a modeled end a break of the walk (`may_walk_ends`).
                    let rows = [
                        row(at(-60), 1, 0.0),
                        row(at(-40), 4, 0.0),
                        row(at(-10), 0, 0.0),
                        row(at(0), 1, rate),
                        row(at(9), 1, next),
                        row(sample, 0, 0.0),
                        row(at(24), 0, 0.0),
                        row(at(60), 0, 0.0),
                    ];
                    let gap = (at(0) + p[LAG] + 0.9) - (at(9) + p[LAG]);
                    assert!(gap.abs() < 1e-13);
                    signs[if gap < 0.0 { 0 } else { 1 + usize::from(gap > 0.0) }] += 1;
                    let e = gaps(shape, &used, &m, &rows);
                    let s = subject(&rows, &used, &m);
                    let eta = vec![0.0; used.len()];
                    let theta = &m.default_params.theta;
                    let grads = crate::sens::provider::subject_eta_grad(&m, &s, theta, &eta);
                    let grads: Vec<Vec<f64>> =
                        grads.expect("a gradient").into_iter().map(|g| g.df_deta).collect();
                    let first = first.get_or_insert_with(|| grads.clone());
                    let moved = grads.iter().zip(first).enumerate().filter(|(i, _)| *i != TIE);
                    let moved = moved.flat_map(|(_, (a, b))| a.iter().zip(b.iter()));
                    let moved = moved.fold(0.0, |w: f64, (a, b)| {
                        let e = (a - b).abs();
                        if e > w || e.is_nan() {
                            e
                        } else {
                            w
                        }
                    });
                    let e = [e[0], e[1], e[2], e[3], moved];
                    let fine = e[0] < 1e-11 && e[1] < 1e-11 && e[2] < 1e-7 && e[3] < 1e-11;
                    if !(fine && moved < 1e-11) {
                        let of = format!("{} cpt oral {} {more:?}", shape.nc, shape.oral);
                        bad.push(format!("{of}, next at {next}, from {}: {gap:e} {e:?}", at(0)));
                    }
                    worst.iter_mut().zip(e).for_each(|(w, e)| *w = if e > *w { e } else { *w });
                    // nan-ok: listed above
                }
            }
        }
    }
    eprintln!("worst value, plan, gradient, readout, shift {worst:?}; before, at, after {signs:?}");
    assert!(signs.iter().all(|&n| n > 0) && early > 0, "one rounding only: {signs:?} {early}");
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad.join("\n"));
}

/// More breaks an ULP or the reader's `RESET_TIE_GAP` apart. A sample on the end of a steady
/// state's earlier pulse, which rounds to above it, onto it and below it. And two resets at one
/// time, each with a modeled infusion, whose ends tie with a fixed one's.
#[test]
fn a_pulse_end_and_two_resets_that_tie_up_to_rounding() {
    let mut worst = [0.0f64; 4];
    for shape in SHAPES {
        let central = 1 + usize::from(shape.oral);
        let p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 2.5];
        let row = |t: f64, evid: u8, cmt: usize, rate: f64| {
            let (amt, ii, ss) = (100.0, 0.0, false);
            Row { t, evid, amt, cmt, rate, ii, ss, p }
        };
        let mut check = |more: &[usize], rows: &[Row]| {
            let used = used(shape, more);
            let e = gaps(shape, &used, &model(shape, &used), rows);
            let fine = e[0] < 1e-11 && e[1] < 1e-11 && e[2] < 1e-7 && e[3] < 5e-10;
            assert!(fine, "{} cpt oral {} {more:?} {rows:?}: {e:?}", shape.nc, shape.oral);
            worst.iter_mut().zip(e).for_each(|(w, e)| *w = w.max(e)); // nan-ok: a NaN fails above
        };
        // 1.8 h every 1.2 h, 0.3 h late: the earlier pulse ends 0.9 h after the record.
        for start in [30, 40, 152] {
            let at = |tenths: i32| f64::from(start + tenths) / 10.0;
            let mut rows = [
                Row { amt: 90.0, ii: 1.2, ss: true, ..row(at(0), 1, 1, 50.0) },
                row(at(9), 0, 1, 0.0),
                row(at(28), 0, 1, 0.0),
                row(at(50), 0, 1, 0.0),
            ];
            rows.iter_mut().for_each(|r| r.p[LAG] = 0.3);
            check(&[F, LAG], &rows);
        }
        check(
            &[D],
            &[
                row(0.0, 1, central, 0.0),
                row(5.0, 4, central, -2.0),
                row(5.0, 4, central, -2.0),
                row(5.0, 1, central, 40.0),
                row(6.0, 0, 1, 0.0),
                row(8.25, 0, 1, 0.0),
            ],
        );
    }
    eprintln!("worst value, plan, gradient, readout {worst:?}");
}

/// The largest gap between `∂f/∂η` and the derivative of the reference from the nearer side,
/// relative to the largest prediction: a sample on a moving break has either one.
fn one_sided_gap(shape: Shape, used: &[usize], m: &CompiledModel, rows: &[Row]) -> f64 {
    let s = subject(rows, used, m);
    let eta = vec![0.0; used.len()];
    let grads = crate::sens::provider::subject_eta_grad(m, &s, &m.default_params.theta, &eta);
    let grads = grads.expect("a gradient");
    let size = shape.walk(rows).iter().fold(1e-3, |a: f64, b| a.max(b.abs())); // nan-ok: a NaN fails below, where the walk is differenced
    let mut worst = 0.0f64;
    for (j, &k) in used.iter().enumerate() {
        let side = |h: f64| {
            let at = |h: f64| {
                let mut rows = rows.to_vec();
                rows.iter_mut().for_each(|r| r.p[k] *= h.exp());
                shape.walk(&rows)
            };
            let (a, b, c, d) = (at(h), at(2.0 * h), at(3.0 * h), at(4.0 * h));
            let d3 = |i: usize| -13.0 / 3.0 * a[i] + 9.5 * b[i] - 7.0 * c[i] + 11.0 / 6.0 * d[i];
            (0..a.len()).map(|i| d3(i) / h).collect::<Vec<_>>()
        };
        for ((g, r), l) in grads.iter().zip(side(1e-4)).zip(side(-1e-4)) {
            let (r, l) = ((g.df_deta[j] - r).abs() / size, (g.df_deta[j] - l).abs() / size);
            assert!(r.is_finite() && l.is_finite());
            worst = worst.max(r.min(l));
        }
    }
    worst
}

/// A moving infusion end, an earlier steady-state pulse's end or an arrival at the time of a
/// record, equal or up to rounding, with covariates that change at every record and without. The
/// parameters switch at the record's own time, which does not move. The walk held the end there
/// for `EVID=2` records only, so after any other it went on from the end's position and moved the
/// switch with it: `∂f/∂F` 4 % off at a later sample (#3764).
///
/// Mutation, red here: `rec_right` or `on_record` for `PkOnly` records only.
#[test]
fn a_moving_break_on_a_record_has_a_one_sided_derivative() {
    let mut worst = 0.0f64;
    let mut bad = Vec::new();
    for shape in SHAPES {
        let central = 1 + usize::from(shape.oral);
        for (more, varies) in
            [(&[F, LAG][..], false), (&[F, LAG], true), (&[F], false), (&[D], false), (&[D], true)]
        {
            let used = used(shape, more);
            let m = model(shape, &used);
            let lagged = more.contains(&LAG);
            let (cmt, rate) = if more.contains(&D) { (central, -2.0) } else { (1, 100.0) };
            let late = if lagged { 3 } else { 0 };
            // The end at an ULP before the record, on it and after it.
            for start in [100, 101, 152] {
                let mut p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 0.9];
                p[LAG] = if lagged { 0.3 } else { 0.0 };
                let row = |x: i32, evid: u8, rate: f64| Row {
                    t: f64::from(start + x) / 10.0,
                    evid,
                    amt: 90.0,
                    cmt,
                    rate,
                    ii: 0.0,
                    ss: false,
                    p,
                };
                let end = 9 + late;
                let mut cases = vec![
                    ("sample, record", vec![row(end, 0, 0.0), row(end, 2, 0.0)]),
                    ("record, sample", vec![row(end, 2, 0.0), row(end, 0, 0.0)]),
                ];
                for next in [0.0, 100.0] {
                    cases.push(("record, dose", vec![row(end, 2, 0.0), row(end, 1, next)]));
                    cases.push(("sample, dose", vec![row(end, 0, 0.0), row(end, 1, next)]));
                    cases.push(("arrival, record", vec![row(9, 1, next), row(end, 2, 0.0)]));
                }
                let twice = vec![row(end, 1, rate), row(end + 12, 0, 0.0)];
                cases.push(("no reset, dose", twice.clone()));
                cases.push(("no reset, record, dose", [vec![row(end, 2, 0.0)], twice].concat()));
                // A pulse as long as its interval, with `F` alone: the next commit.
                let trains = if more == [F] { &[1.2][..] } else { &[1.2, 0.9 + p[LAG], 0.9] };
                for &ii in trains {
                    let train = Row { ii, ss: true, ..row(20, 1, rate) };
                    cases.push(("train first", vec![train]));
                    cases.push(("trough, train", vec![row(end, 0, 0.0), row(20, 0, 0.0), train]));
                }
                for (label, tie) in cases {
                    let mut rows =
                        vec![row(-60, 1, 0.0), row(-40, 4, 0.0), row(-10, 0, 0.0), row(0, 1, rate)];
                    if label == "train first" {
                        rows.clear();
                    }
                    if label.starts_with("no reset") {
                        // A subject with no reset, no lag and no steady state carries a moving end
                        // without a break of its own (`walked_ends`).
                        rows[1].evid = 1;
                    }
                    rows.extend(tie);
                    rows.extend([row(24, 0, 0.0), row(60, 0, 0.0)]);
                    if varies {
                        for (i, r) in rows.iter_mut().enumerate() {
                            r.p[CL] *= [1.0, 0.7, 1.3][i % 3];
                            r.p[V] *= [1.0, 1.3, 0.8][i % 3];
                        }
                    }
                    let gap = one_sided_gap(shape, &used, &m, &rows);
                    assert!(gap.is_finite(), "{label} from {start}, varies {varies}");
                    worst = worst.max(gap);
                    if gap > 1e-7 {
                        let of = format!("{} cpt oral {} {more:?}", shape.nc, shape.oral);
                        bad.push(format!("{of} {label} from {start}, varies {varies}: {gap:e}"));
                    }
                }
            }
        }
    }
    eprintln!("worst {worst:e}");
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad.join("\n"));
}

/// A lag that is 0 here and moves: the arrival is at the dose's own record, where the state is
/// set by the start, a reset or a steady state and not by an interval that ends there. Alone,
/// after an earlier dose, and with a second dose at the same time; read at the dose and later.
#[test]
fn a_lag_of_zero_that_moves_has_its_derivative() {
    let src = "[parameters]\n  theta ONE(1.0, 0.1, 50)\n  omega E1 ~ 0.1\n  omega E2 ~ 0.1\n  \
               sigma ADD ~ 0.01\n[individual_parameters]\n  CL = ONE*XCL*exp(E1)\n  V = 50\n  \
               LAGTIME = XLAG + E2\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V, lagtime=LAGTIME)\n\
               [covariates]\n  XCL continuous\n  XLAG continuous\n[error_model]\n  DV ~ additive(ADD)\n";
    let m = parse_model_string(src).expect("the model parses");
    let p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 0.9];
    let row = |t: f64, evid: u8, rate: f64, ii: f64| Row {
        t,
        evid,
        amt: 100.0,
        cmt: 1,
        rate,
        ii,
        ss: ii > 0.0,
        p,
    };
    // Bolus and a 2 h infusion: single, at steady state, as long as its interval, and with its
    // pulses overlapping.
    let doses = [(0.0, 0.0), (50.0, 0.0), (0.0, 3.0), (50.0, 3.0), (50.0, 2.0), (50.0, 1.5)];
    // The first dose's own lag: past 0, a steady state is set at its record and the second dose
    // arrives there at once.
    let cases = doses.iter().flat_map(|&(rate, ii)| {
        let changes = [[5.0, 5.0], [10.0, 10.0], [0.0, 5.0]];
        [(rate, ii, 0.5, changes[0])].into_iter().chain(changes.map(|cl| (rate, ii, 0.0, cl)))
    });
    // The clearances of the sample at the doses and of the later ones. Where they differ from the
    // doses' own the derivative has two sides; one of 0 empties the system, at an instant here.
    let (mut bad, mut worst, mut moved) = (Vec::new(), 0.0_f64, 0);
    for (rate, ii, lag, [first, later]) in cases {
        let changes = [first, later] != [5.0, 5.0];
        for before in ["nothing", "a dose", "a reset"] {
            for second in [None, Some(0.0), Some(50.0)] {
                let mut rows = vec![row(5.0, if before == "a reset" { 4 } else { 1 }, rate, ii)];
                rows[0].p[LAG] = lag;
                rows.extend(second.map(|rate| row(5.0, 1, rate, 0.0)));
                rows.extend([5.0, 9.0, 12.0].map(|t| row(t, 0, 0.0, 0.0)));
                if before != "nothing" {
                    rows.insert(0, row(1.0, 1, 0.0, 0.0));
                }
                // The clearance changes, so the subject is walked.
                rows.last_mut().unwrap().p[CL] = 7.0;
                if changes {
                    rows.iter_mut().filter(|r| r.evid == 0).for_each(|r| {
                        r.p[CL] = if r.t == 5.0 { first } else { later };
                    });
                    rows.last_mut().unwrap().p[CL] = 7.0;
                }
                let s = subject(&rows, &[CL, LAG], &m);
                let g = crate::sens::provider::subject_eta_grad(&m, &s, &[1.0], &[0.0, 0.0])
                    .expect("a gradient");
                // The doses earlier by `h`: at a sample at their time, the side where they have
                // arrived, which is the value's. Where the clearance changes, the lag longer by
                // `h`: the doses arrive under the next record's.
                let at = |h: f64| {
                    let mut rows = rows.clone();
                    for r in rows.iter_mut().filter(|r| matches!(r.evid, 1 | 4)) {
                        if changes {
                            r.p[LAG] += h;
                        } else {
                            r.t -= h;
                        }
                    }
                    Shape { nc: 1, oral: false }.walk(&rows)
                };
                let (here, one, two) = (at(0.0), at(1e-4), at(2e-4));
                assert_eq!(g.len(), 3);
                for (i, g) in g.iter().enumerate() {
                    let slope = (3.0 * here[i] - 4.0 * one[i] + two[i]) / 2e-4;
                    let want = if changes { -slope } else { slope };
                    // From that side the first sample comes before the dose.
                    if changes && i == 0 {
                        continue;
                    }
                    let gap = (g.df_deta[1] - want).abs().max((g.f - here[i]).abs());
                    assert!(gap.is_finite());
                    moved += usize::from(want.abs() > 1e-3);
                    worst = worst.max(gap);
                    if gap > 1e-7 {
                        bad.push(format!(
                            "rate {rate} ii {ii} lag {lag} clearances {first} {later} after {before}, with {second:?}, sample {i}: {} {want}",
                            g.df_deta[1]
                        ));
                    }
                }
            }
        }
    }
    eprintln!("worst {worst:e}, moved {moved}");
    // 530 of the 540 samples have a derivative to lose.
    assert!(moved > 520, "{moved}");
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad.join("\n"));
}

/// Doses whose state the walk sets at their own time, in rarer settings: next to parameters that
/// empty the system, at a negative lag, and an infusion as long as its steady-state interval:
/// where another infusion's moving end stops on it, without a lag, or with one on the depot only.
/// The gradient's and the plan's values are the native ones, and the derivative by the last
/// parameter is one of the native value's one-sided ones.
#[test]
fn a_state_set_at_a_dose_agrees_with_the_native_value() {
    let iv = Shape { nc: 1, oral: false };
    let row = |t: f64, evid: u8, rate: f64, ii: f64, lag: f64, cl: f64| {
        let mut p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 0.9];
        (p[LAG], p[CL]) = (lag, cl);
        Row { t, evid, amt: 100.0, cmt: 1, rate, ii, ss: ii > 0.0, p }
    };
    let see = |t: f64, cl: f64| row(t, 0, 0.0, 0.0, 0.0, cl);
    let mut cases = Vec::new();
    for (rate, ii) in [(0.0, 0.0), (50.0, 0.0), (0.0, 3.0), (50.0, 3.0), (50.0, 1.3)] {
        for early in [false, true] {
            let mut add = |what: &str, dose: Row, next: Row| {
                let mut rows = vec![dose, next, see(5.5, 5.0), see(9.0, 7.0)];
                if early {
                    rows.insert(0, row(1.0, 1, 0.0, 0.0, 0.0, 5.0));
                }
                cases.push((format!("{what}: rate {rate} ii {ii} early {early}"), 0, rows));
            };
            let dose = |lag: f64, cl: f64| row(5.0, 1, rate, ii, lag, cl);
            for cl in [0.0, -1.0] {
                add("a sample at the dose without clearance", dose(0.0, 5.0), see(5.0, cl));
                add("a dose without clearance", dose(0.0, cl), see(5.0, 5.0));
                add("both without clearance", dose(0.0, cl), see(5.0, cl));
            }
            add("a negative lag", dose(-0.3, 5.0), see(5.0, 5.0));
            add("a negative lag, a sample between", dose(-0.3, 5.0), see(5.2, 6.0));
            // The arrival is at a record before the dose's own, under other parameters.
            let mut rows = vec![see(4.5, 20.0), dose(-0.5, 40.0), see(5.5, 10.0), see(9.0, 7.0)];
            if early {
                // An infusion that runs across the arrival, and one that arrives with it.
                rows.insert(0, row(3.0, 1, 50.0, 0.0, 0.0, 5.0));
                rows.insert(3, row(5.0, 1, 80.0, 0.0, -0.5, 40.0));
            }
            cases.push((
                format!("arrives on a sample: rate {rate} ii {ii} early {early}"),
                0,
                rows,
            ));
        }
    }
    for (rate, ii) in [(50.0, 2.0), (100.0, 2.0), (50.0, 0.0), (0.0, 2.0)] {
        let rows = vec![
            row(4.0, 1, 100.0, 0.0, 0.0, 5.0),
            row(5.0, 1, rate, ii, 0.0, 5.0),
            see(5.5, 5.0),
            see(9.0, 7.0),
        ];
        cases.push((format!("an infusion ends on it: rate {rate} ii {ii}"), 1, rows));
    }
    // An estimated duration of 0.9 h into the central compartment.
    for ii in [0.9, 1.8, 0.0] {
        let mut dose = row(5.0, 1, -2.0, ii, 0.3, 5.0);
        dose.cmt = 2;
        let rows = vec![row(1.0, 1, 0.0, 0.0, 0.3, 5.0), dose, see(5.4, 5.0), see(9.0, 7.0)];
        cases.push((format!("a lag on the depot only: ii {ii}"), 2, rows));
    }
    let models = [
        (iv, vec![CL, V, LAG]),
        (iv, vec![CL, V, F]),
        (Shape { nc: 1, oral: true }, vec![CL, V, KA, LAG, D]),
    ]
    .map(|(shape, used)| (model(shape, &used), used));
    let mut bad = Vec::new();
    for (what, which, rows) in &cases {
        let (m, used) = &models[*which];
        let last = used.len() - 1;
        let eta = |h: f64| {
            let mut eta = vec![0.0; used.len()];
            eta[last] = h;
            eta
        };
        let s = subject(rows, used, m);
        let theta = &m.default_params.theta;
        let at = |h: f64| crate::pk::compute_predictions_with_tv(m, &s, theta, &eta(h));
        let g = crate::sens::provider::subject_eta_grad(m, &s, theta, &eta(0.0)).expect("served");
        let mut plan = Vec::new();
        let served = crate::sens::ode_provider::adjoint::plan_values(
            m,
            &s,
            None,
            theta,
            &eta(0.0),
            &mut plan,
        );
        assert!(served, "{what}: no plan");
        let (f, up, up2, down, down2) = (at(0.0), at(1e-5), at(2e-5), at(-1e-5), at(-2e-5));
        for i in 0..f.len() {
            let same = |x: f64| x == f[i] || (x - f[i]).abs() < 1e-10 * (1.0 + f[i].abs());
            let right = (4.0 * up[i] - 3.0 * f[i] - up2[i]) / 2e-5;
            let left = (3.0 * f[i] - 4.0 * down[i] + down2[i]) / 2e-5;
            let d = g[i].df_deta[last];
            let near = |x: f64| (d - x).abs() < 1e-5 * (1.0 + f[i].abs());
            if !(same(g[i].f) && same(plan[i]) && (near(right) || near(left))) {
                bad.push(format!(
                    "{what}, sample {i}: value {} {} native {}, slope {d} right {right} left {left}",
                    g[i].f, plan[i], f[i]
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{} of {}:\n{}", bad.len(), cases.len(), bad.join("\n"));
}

/// Two compartments whose modes nearly coincide: the discriminant as `s² − 4d` left the gradient
/// 1e-3 to 1.8 off here. And three compartments with roots as close.
#[test]
fn close_modes_keep_the_gradient() {
    let at = |p: Pars, nc: usize, oral: bool, tol: f64| {
        let shape = Shape { nc, oral };
        let used = used(shape, &[]);
        let row = |t: f64, evid: u8, cmt: usize, rate: f64| Row {
            t,
            evid,
            amt: 100.0,
            cmt,
            rate,
            ii: 0.0,
            ss: false,
            p,
        };
        // On the walk (a record without a dose or a sample), and superposed.
        for walked in [false, true] {
            let mut rows = vec![row(0.0, 1, 1, 0.0), row(0.5, 0, 1, 0.0), row(1.0, 1, 1, 50.0)];
            rows.extend([1.5, 3.0, 4.0].map(|t| row(t, 0, 1, 0.0)));
            if walked {
                rows.insert(4, row(2.0, 3, 1, 0.0));
                rows.insert(5, row(2.0, 1, 1, 0.0));
            }
            let e = gaps(shape, &used, &model(shape, &used), &rows);
            eprintln!("{nc} oral {oral} walked {walked} {:?}: {e:?}", &p[..6]);
            assert!(e[0] < 1e-9 && e[1] < 1e-9 && e[2] < tol, "{nc} {oral} {walked}: {e:?}");
        }
    };
    for oral in [false, true] {
        for (q, v2) in [(1e-3, 1.0000001e-3), (1e-5, 1e-5), (1e-7, 1e-7)] {
            let p = [50.0, 50.0, q, v2, 0.0, 0.0, 1.7, 1.0, 0.0, 0.0];
            at(p, 2, oral, 5e-9);
        }
        for (q, v2, q3, v3) in [(1e-4, 1e-4, 1e-2, 0.5), (1e-4, 1e-4, 1e-4, 2e-4)] {
            let p = [50.0, 50.0, q, v2, q3, v3, 1.7, 1.0, 0.0, 0.0];
            at(p, 3, oral, 5e-9);
        }
    }
}

/// Initial amounts decay in the smaller disposition where a compartment has no exchange or the
/// depot no way out: they stood still.
#[test]
fn initial_amounts_decay_without_exchange() {
    use crate::sens::propagate::PkDual;
    let zero = |k: usize| {
        let mut p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 0.0];
        p[k] = 0.0;
        p
    };
    use crate::types::PkModel as M;
    let models =
        [M::OneCptIv, M::OneCptOral, M::TwoCptIv, M::TwoCptOral, M::ThreeCptIv, M::ThreeCptOral];
    for (shape, pk_model) in SHAPES.into_iter().zip(models) {
        let central = 1 + usize::from(shape.oral);
        for k in [Q, Q3, KA] {
            let p = zero(k);
            let pk = PkDual {
                cl: p[CL],
                v: p[V],
                q: p[Q],
                v2: p[V2],
                ka: p[KA],
                q3: p[Q3],
                v3: p[V3],
                f: 1.0,
            };
            let reads = [(0, 6.0, pk), (0, 12.0, pk)];
            let got = crate::pk::init_concentrations_g(
                pk_model,
                &[central, 1],
                &[vec![100.0, 30.0]],
                &reads,
            );
            let mut x = vec![0.0; shape.n()];
            x[central - 1] += 100.0;
            // On a model without a depot both amounts are the central compartment's.
            x[0] += 30.0;
            for (got, t) in got.into_iter().zip([6.0, 12.0]) {
                let zeros = vec![0.0; shape.n()];
                let want = shape.flow(&x, &p, &zeros, t)[central - 1] / p[V];
                assert!(
                    (got - want).abs() < 1e-12 * want,
                    "{pk_model:?} {}: {got} {want}",
                    NAMES[k]
                );
            }
        }
    }
}

/// Two dose events at one time with no sample between them and a reset (#3760): the walk took their
/// position across the reset, and moved a bolus there by the time since them. A bolus at the reset
/// into the depot and the central compartment of every disposition, and into one compartment with
/// a depot every other way to dose there. 228 designs; the worst is 3e-14 for the values, 3e-10 for
/// the gradient and 3e-13 for the readouts.
///
/// Mutation: `edge` kept in the walk's reset branch, 73 of them red. After the steady state, whose
/// own windows tie, the value is wrong too; elsewhere only the plan and the gradient are, under a
/// lag or a modeled end.
#[test]
fn a_tie_before_a_reset_leaves_the_next_period_alone() {
    let mut worst = [0.0f64; 4];
    let mut bad = Vec::new();
    for shape in SHAPES {
        let central = 1 + usize::from(shape.oral);
        for more in [&[][..], &[F, LAG], &[D]] {
            let used = used(shape, more);
            let m = model(shape, &used);
            let mut p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 1.0, 0.0, 2.5];
            if used.contains(&LAG) {
                (p[F], p[LAG]) = (0.8, 0.5);
            }
            let row = |t: f64, evid: u8, cmt: usize, rate: f64, ii: f64| {
                let (amt, ss) = (100.0, ii > 0.0);
                Row { t, evid, amt, cmt, rate, ii, ss, p }
            };
            let (rate, end) = if used.contains(&D) { (-2.0, 8.5) } else { (20.0, 11.0) };
            // Into the central compartment: the time and rate of each, `II` of the first.
            let ties = [
                ("a bolus and an infusion", [(6.0, 0.0), (6.0, 20.0)], 0.0),
                ("an infusion that ends as the next starts", [(6.0, 20.0), (11.0, 20.0)], 0.0),
                ("an infusion that ends at a bolus", [(6.0, rate), (end, 0.0)], 0.0),
                ("a steady state of overlapping infusions", [(6.0, 10.0), (11.0, 10.0)], 5.0),
            ];
            let mut check = |tie: &str, before: &[Row], period: &str, after: &[Row]| {
                let mut rows = vec![row(0.0, 1, 1, 0.0, 0.0), row(1.0, 0, 1, 0.0, 0.0)];
                rows.extend(before.iter().chain(after));
                rows.extend([41.0, 44.0, 52.0].map(|t| row(t, 0, 1, 0.0, 0.0)));
                let e = gaps(shape, &used, &m, &rows);
                if !(e[0] < 1e-11 && e[1] < 1e-11 && e[2] < 1e-7 && e[3] < 1e-11) {
                    let of = format!("{} cpt oral {} {more:?}", shape.nc, shape.oral);
                    bad.push(format!("{of}: {tie}, then {period}: {e:?}"));
                }
                worst.iter_mut().zip(e).for_each(|(w, e)| *w = if e > *w { e } else { *w });
                // nan-ok: listed above
            };
            for (tie, [a, b], ii) in ties {
                let before = [row(a.0, 1, central, a.1, ii), row(b.0, 1, central, b.1, 0.0)];
                for cmt in 1..=central {
                    check(tie, &before, "a bolus", &[row(40.0, 4, cmt, 0.0, 0.0)]);
                    if shape.nc > 1 || !shape.oral {
                        continue;
                    }
                    for (period, after) in [
                        ("a steady bolus", vec![row(40.0, 4, cmt, 0.0, 12.0)]),
                        ("an infusion", vec![row(40.0, 4, cmt, 20.0, 0.0)]),
                        ("a steady infusion", vec![row(40.0, 4, cmt, 20.0, 4.0)]),
                        (
                            "EVID 3 and a bolus",
                            vec![row(40.0, 3, 1, 0.0, 0.0), row(40.0, 1, cmt, 0.0, 0.0)],
                        ),
                        (
                            "two boluses",
                            vec![row(40.0, 4, cmt, 0.0, 0.0), row(40.0, 1, central, 0.0, 0.0)],
                        ),
                    ] {
                        check(tie, &before, period, &after);
                    }
                }
            }
        }
    }
    eprintln!("worst value, plan, gradient, readout {worst:?}");
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad.join("\n"));
}

/// Two infusions with a fixed end, over together while a third runs. An `F` of the depot gives
/// each a window of its own and none of them an end that moves, so the third is walked without a
/// break (`walked_ends`) through the instant the other two share, which left it out.
#[test]
fn a_walked_infusion_runs_through_two_ends_at_one_instant() {
    for shape in SHAPES.into_iter().filter(|s| s.oral) {
        let used = used(shape, &[F]);
        let m = model(shape, &used);
        let p: Pars = [5.0, 50.0, 8.0, 90.0, 1.5, 200.0, 1.1, 0.8, 0.0, 0.0];
        let row = |t, evid, cmt, rate| Row { t, evid, amt: 90.0, cmt, rate, ii: 0.0, ss: false, p };
        let rows = [
            row(0.0, 1, 1, 0.0),
            row(1.0, 1, 2, 100.0),
            row(1.0, 1, 2, 100.0),
            row(1.3, 1, 2, 100.0),
            row(1.6, 0, 1, 0.0),
            row(2.0, 0, 1, 0.0),
            row(5.0, 0, 1, 0.0),
        ];
        let e = gaps(shape, &used, &m, &rows);
        assert!(e[0] < 1e-10 && e[1] < 1e-10 && e[2] < 1e-7, "{} cpt: {e:?}", shape.nc);
    }
}
