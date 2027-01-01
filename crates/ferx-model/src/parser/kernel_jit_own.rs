//! The row sweeps ([`Plan::forward_rows`], [`Plan::reverse_rows`]) composed call by call.
//!
//! A call is a map `y = f(v)` of a few inputs, however many effects the subject has: a segment
//! reads its states and its parameters, a parameter its typical value and its own effects. So it
//! runs once along its **own** inputs, one unit direction each, and the chain rule at its
//! boundary gives the effects' lanes. Its kernels then depend neither on the number of effects
//! nor on which of them it sees: a `κ` per occasion leaves every occasion the same ones.
//!
//! With `z` the lanes of `v` (`l, k` effects, `b` a seed), `a, d, e` own inputs, and sums over
//! repeated letters:
//!
//! ```text
//! y_l = f_a·z_al              y_kl = f_a·z_a,kl + z_ak·U_al             U_al = f_ad·z_dl
//! y_b = f_e·z_eb              g_ab = f_ae·z_eb        T_ad = f_ade·z_eb     V_al = T_ad·z_dl
//! y_lb  = g_ab·z_al + f_a·z_a,lb
//! y_klb = f_a·z_a,klb + g_ab·z_a,kl + z_a,kb·U_al + U_ak·z_a,lb + z_ak·V_al
//! ```
//!
//! and back, from an output's weights `w, w_l, W_kl` (symmetric: half a packed weight off the
//! diagonal) and their tangents along `b` (dotted), with `H_dk = W_kl·z_dl`:
//!
//! ```text
//! r_a = w_l·z_al + W_kl·z_a,kl     R_ad = z_ak·H_dk     own reverse of (w, r, R): v̄_e, K_ee' = ∂v̄_e/∂v_e'
//! z̄_e = v̄_e      z̄_al = w_l·f_a + 2·f_ad·H_dl      z̄_a,kl = W_kl·f_a
//! ż̄_e    = K_ee'·z_e'b + ẇ·f_e + ṙ_a·f_ae + Ṙ_ad·f_ade
//! ż̄_al   = ẇ_l·f_a + w_l·g_ab + 2·(f_ad·Ḣ_dl + T_ad·H_dl)
//! ż̄_a,kl = Ẇ_kl·f_a + W_kl·g_ab
//! ```
//!
//! Exact: the own derivatives are the ones the call's kernels compute of the steps they take.

use super::*;

/// A piece of a call, as a plan of that one call: its inputs are the plan's effects.
struct Piece {
    plan: Plan,
    /// The outer plan's slots of its inputs and outputs.
    ins: Vec<u32>,
    outs: Vec<u32>,
    /// The inputs that carry derivatives: direction `a` is input `dirs[a]`.
    dirs: Vec<u32>,
}

/// The pieces of every call.
pub(super) struct Pieces {
    calls: Vec<Vec<Piece>>,
    /// Per piece its operations and its directions.
    work: Vec<(usize, usize)>,
}

/// What a piece costs besides its operations, in operations on a lane: its own forward and reverse
/// set up, and the chain rule at its boundary. From instruction counts of covariance steps: a piece
/// of a few operations costs some 25,000 a subject with 1 to 3 effects; an operation on a lane 18 a
/// subject and about 1,000 once, to compile. With the compiling shared by 30 subjects that is
/// `25000 / (18 + 33)`. More subjects would make it larger, and so would more effects, of which the
/// chain rule has products to form: from some number of subjects on, some closed forms with 6
/// or more effects are composed although that costs more.
const BOUNDARY: usize = 500;

impl Pieces {
    /// Whether the pieces' own directions are the shorter basis for `n` effects: a sweep computes
    /// every operation on every lane, once for the values and once per seed, and there are as
    /// many seeds as directions (at least: the axes are the effects and what no effect carries).
    /// Composed, each piece costs its [`BOUNDARY`] too: a small closed form goes along its effects.
    fn shorter(&self, n: usize, second: bool) -> bool {
        let lanes = |d: usize| 1 + d + if second { d * (d + 1) / 2 } else { 0 };
        let all = |d: usize| lanes(d) * (1 + d);
        let own: usize = self.work.iter().map(|&(w, d)| w * all(d) + BOUNDARY).sum();
        own <= self.work.iter().map(|&(w, _)| w * all(n)).sum()
    }
}

/// A part of a chunk: some of its results, with all they are made of ([`parts`]).
pub(super) struct Part {
    prog: Arc<ChunkProgram>,
    /// Positions among the chunk's inputs, outputs and literals.
    ins: Vec<u32>,
    outs: Vec<u32>,
    lits: Vec<u32>,
    dirs: Vec<u32>,
}

/// One gap of a linear call as a call of its own.
pub(super) struct GapCall<S> {
    pub(super) spec: S,
    /// Where its inputs are among the whole call's inputs, then outputs.
    pub(super) ins: Vec<u32>,
    /// Those of its own inputs that can carry derivatives.
    pub(super) dirs: Vec<u32>,
    /// Where its results start among the whole call's.
    pub(super) at: usize,
}

/// What a composed forward keeps for its reverse.
pub(super) struct Runs {
    calls: Vec<Vec<RowsFwd>>,
    /// Per slot the effects its lanes can carry.
    live: Vec<Vec<u64>>,
}

/// `p` in parts, each over its own inputs' directions. `None` for a chunk
/// with an effect the split would not see.
fn parts(p: &ChunkProgram) -> Option<Vec<Part>> {
    let n = p.n_regs;
    let mut input = vec![u32::MAX; n];
    // A register no derivative goes through: a literal's, a comparison's.
    let mut flat = vec![false; n];
    let mut defs = vec![usize::MAX; n];
    let mut outs = Vec::new();
    for (i, f) in p.code.iter().enumerate() {
        match *f {
            // An analysis of values: its results carry no derivative ([`Flat::HostOut`]).
            Flat::HostArg { .. } | Flat::Host { .. } => {
                continue;
            }
            Flat::Loop { .. }
            | Flat::LoopArg { .. }
            | Flat::LoopOut { .. }
            | Flat::Branch { .. }
            | Flat::Jump { .. }
            | Flat::Move { .. } => return None,
            Flat::Deriv { state, a } => {
                outs.push((a, state));
                continue;
            }
            Flat::LoadState { d, i: at } => {
                input[d as usize] = at;
                continue;
            }
            _ => {}
        }
        let d = def(f)? as usize;
        defs[d] = i;
        let reads = || uses(f).into_iter().flatten();
        let constant = |r: u32| input[r as usize] == u32::MAX && flat[r as usize];
        let logic = matches!(f, Flat::Cmp { .. } | Flat::And { .. } | Flat::Or { .. });
        flat[d] = logic
            || matches!(f, Flat::Not { .. } | Flat::Present { .. } | Flat::HostOut { .. })
            || reads().all(constant);
    }
    let moves = |i: u32| {
        let m = &p.spec[i as usize].0;
        *m != DirMask::NONE && *m != DirMask::HELD
    };
    // Per result what it is made of, a bit a register, and its inputs that carry derivatives.
    let words = n.div_ceil(64);
    let cone = |r: u32| {
        let (mut all, mut next) = (vec![0u64; words], vec![r]);
        while let Some(r) = next.pop() {
            let (w, bit) = (r as usize / 64, 1 << (r % 64));
            if all[w] & bit == 0 {
                all[w] |= bit;
                if defs[r as usize] != usize::MAX && !flat[r as usize] {
                    next.extend(uses(&p.code[defs[r as usize]]).into_iter().flatten());
                }
            }
        }
        all
    };
    let mut carried = vec![0u64; words];
    for (r, &i) in input.iter().enumerate().filter(|x| *x.1 != u32::MAX) {
        carried[r / 64] |= u64::from(moves(i)) << (r % 64);
    }
    // A part's work: its operations on the lanes its directions need, for as many seeds
    // ([`Pieces::shorter`]).
    let work = |c: &dyn Fn(usize) -> u64| {
        let of = |mask: &dyn Fn(usize) -> u64| {
            (0..words).map(|w| (c(w) & mask(w)).count_ones() as usize).sum::<usize>()
        };
        let d = of(&|w| carried[w]);
        of(&|_| !0) * (1 + d + d * (d + 1) / 2) * (1 + d)
    };
    // Every result a part of its own; it joins the one before it that shares a value with it
    // where the two cost less as one than with that value computed in each. So what occasions have in
    // common does not make them one part.
    let mut parts: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut cones: Vec<(Vec<u64>, usize)> = Vec::new();
    for (r, state) in outs.into_iter().filter(|&(r, _)| !flat[r as usize]) {
        let new = cone(r);
        let alone = work(&|w| new[w]);
        let gain = |(at, (have, cost)): (usize, &(Vec<u64>, usize))| {
            let both = work(&|w| have[w] | new[w]);
            (both <= cost + alone).then(|| (cost + alone - both, at, both))
        };
        let shares = |c: &(usize, &(Vec<u64>, usize))| (0..words).any(|w| c.1 .0[w] & new[w] != 0);
        match cones.iter().enumerate().filter(shares).filter_map(gain).max() {
            Some((_, at, both)) => {
                parts[at].push((r, state));
                cones[at].0.iter_mut().zip(&new).for_each(|(x, y)| *x |= y);
                cones[at].1 = both;
            }
            None => {
                parts.push(vec![(r, state)]);
                cones.push((new, alone));
            }
        }
    }
    // What a part has read, `through` it a derivative: marked with the part's number, so that a
    // part costs its own length and not the chunk's.
    let (mut need, mut through) = (vec![0u32; n], vec![0u32; n]);
    let mut cache = chunk_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let build = |(at, outs): (usize, Vec<(u32, u32)>)| {
        let me = at as u32 + 1;
        let (mut kept, mut regs): (Vec<usize>, Vec<u32>) = Default::default();
        let mut next: Vec<(u32, bool)> = outs.iter().map(|&(r, _)| (r, true)).collect();
        while let Some((r, on)) = next.pop() {
            let at = r as usize;
            let first = need[at] != me;
            if !first && (!on || through[at] == me) {
                continue;
            }
            need[at] = me;
            if on {
                through[at] = me;
            }
            if input[at] != u32::MAX {
                if first {
                    regs.push(r);
                }
                continue;
            }
            let i = defs[at];
            let on = on && !flat[at];
            next.extend(uses(&p.code[i]).into_iter().flatten().map(|r| (r, on)));
            if !first {
                continue;
            }
            kept.push(i);
            // An analysis goes whole: its arguments, itself, then its results.
            if let Flat::HostOut { .. } = p.code[i] {
                let of = |k: &usize| !matches!(p.code[*k], Flat::Host { .. });
                let mut k = (0..i).rev().find(|k| !of(k)).expect("a result has its analysis");
                kept.push(k);
                while k > 0 && matches!(p.code[k - 1], Flat::HostArg { .. }) {
                    k -= 1;
                    kept.push(k);
                    next.extend(uses(&p.code[k]).into_iter().flatten().map(|r| (r, false)));
                }
            }
        }
        kept.sort_unstable();
        kept.dedup();
        regs.sort_unstable();
        let ins: Vec<u32> = regs.iter().map(|&r| input[r as usize]).collect();
        let carries = |i: u32| through[regs[i as usize] as usize] == me && moves(ins[i as usize]);
        let dirs: Vec<u32> = (0..ins.len() as u32).filter(|&i| carries(i)).collect();
        let own = |i: usize| match dirs.iter().position(|&d| d as usize == i) {
            Some(a) => (DirMask::eta(a), a as u16),
            None => (DirMask::NONE, u16::MAX),
        };
        let body: Vec<Flat> = kept.iter().map(|&i| p.code[i]).collect();
        let out_regs: Vec<u32> = outs.iter().map(|o| o.0).collect();
        let spec = (0..ins.len()).map(own).collect();
        let (prog, lits) = build_chunk(&body, &regs, regs.len(), &out_regs, spec, &mut cache);
        Part { prog, ins, outs: outs.iter().map(|o| o.1).collect(), lits, dirs }
    };
    // (A part nothing moves is its values, which the chunk's value kernel gives.)
    Some(parts.into_iter().enumerate().map(build).filter(|p| !p.dirs.is_empty()).collect())
}

/// Per part of `p` its instructions and its directions.
#[cfg(test)]
pub(super) fn parts_of(p: &ChunkProgram) -> Option<Vec<(usize, usize)>> {
    Some(parts(p)?.iter().map(|p| (p.prog.code.len(), p.dirs.len())).collect())
}

/// The lanes of slot `s`'s first `K` and packed `K × K` derivatives into `one` and `two`: whether
/// each holds anything.
fn gather(from: &[f64], n: usize, k: &[usize], one: &mut [f64], two: &mut [f64]) -> (bool, bool) {
    one.iter_mut().zip(k).for_each(|(o, &k)| *o = from[1 + k]);
    let h = &from[1 + n..];
    if two.is_empty() {
    } else if k.len() == n {
        two.copy_from_slice(&h[..two.len()]);
    } else {
        let mut t = 0;
        for (i, &a) in k.iter().enumerate() {
            let row = &h[a * (a + 1) / 2..];
            for &b in &k[..=i] {
                two[t] = row[b];
                t += 1;
            }
        }
    }
    (one.iter().any(|x| *x != 0.0), two.iter().any(|x| *x != 0.0))
}

/// The transpose of [`gather`], added.
fn scatter(one: &[f64], two: &[f64], n: usize, k: &[usize], to: &mut [f64]) {
    one.iter().zip(k).for_each(|(o, &k)| to[1 + k] += o);
    let h = &mut to[1 + n..];
    if two.is_empty() {
    } else if k.len() == n {
        h.iter_mut().zip(two).for_each(|(h, t)| *h += t);
    } else {
        let mut t = 0;
        for (i, &a) in k.iter().enumerate() {
            let row = &mut h[a * (a + 1) / 2..];
            for &b in &k[..=i] {
                row[b] += two[t];
                t += 1;
            }
        }
    }
}

fn axpy(c: f64, x: &[f64], y: &mut [f64]) {
    if c != 0.0 {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += c * x);
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn tri(a: usize, b: usize) -> usize {
    let (a, b) = (a.max(b), a.min(b));
    a * (a + 1) / 2 + b
}

/// `to_a += s_ad·x_d` over the rows of `x`, `s` a packed symmetric triangle.
fn sym_rows(s: &[f64], x: &[f64], w: usize, d: usize, to: &mut [f64]) {
    for a in 0..d {
        for b in 0..d {
            axpy(s[tri(a, b)], &x[b * w..][..w], &mut to[a * w..][..w]);
        }
    }
}

/// `to_k += W_kl·x_l`, `W` the symmetric matrix of the packed weights `y`: half of one off the
/// diagonal.
fn weigh(y: &[f64], x: &[f64], to: &mut [f64]) {
    let mut row = y;
    for k in 0..x.len() {
        let (r, rest) = row.split_at(k + 1);
        row = rest;
        let (below, xk) = (&r[..k], 0.5 * x[k]);
        let mut sum = 0.0;
        for ((w, x), t) in below.iter().zip(x).zip(to.iter_mut()) {
            sum += w * x;
            *t += w * xk;
        }
        to[k] += 0.5 * sum + r[k] * x[k];
    }
}

/// A piece's inputs' lanes along the effects `k` they carry: per direction `[z_l]`, `[z_kl]`.
struct Lanes {
    one: Vec<f64>,
    two: Vec<f64>,
    has: Vec<(bool, bool)>,
}

impl Lanes {
    fn new(d: usize, nk: usize, second: bool) -> Self {
        let nt = if second { nk * (nk + 1) / 2 } else { 0 };
        Lanes { one: vec![0.0; d * nk], two: vec![0.0; d * nt], has: vec![(false, false); d] }
    }
    fn read(&mut self, from: impl Fn(usize) -> usize, buf: &[f64], n: usize, k: &[usize]) {
        let (nk, d) = (k.len(), self.has.len());
        let nt = self.two.len() / d.max(1);
        for a in 0..d {
            let (one, two) = (&mut self.one[a * nk..][..nk], &mut self.two[a * nt..][..nt]);
            self.has[a] = gather(&buf[from(a)..], n, k, one, two);
        }
    }
    fn any(&self) -> bool {
        self.has.iter().any(|h| h.0 || h.1)
    }
}

impl Piece {
    fn new(call: Call, ins: Vec<u32>, outs: Vec<u32>, dirs: Vec<u32>, of: &Plan) -> Piece {
        let (n_in, n_out) = (ins.len(), outs.len());
        let plan = Plan {
            exact: call.exact(),
            calls: vec![call],
            n_slots: n_in + n_out,
            consts: Vec::new(),
            const_vals: Vec::new(),
            layout: Layout::F64,
            lanes: 1,
            n_eta: n_in,
            n_theta: 0,
            slot_dirs: Vec::new().into(),
            outs: (n_in as u32..(n_in + n_out) as u32).collect(),
            guard: None,
            resolved: Default::default(),
            th_rank: OnceLock::new(),
            // Not to be split again.
            pieces: OnceLock::from(None),
            ode_override: of.ode_override,
            declined: 0,
            serial: next_serial(),
            subs: Mutex::new(Vec::new()),
            sub_of: None,
        };
        Piece { plan, ins, outs, dirs }
    }

    /// Its operations: a chunk's, a loop's step for each time it stops at (it takes at least one),
    /// a matrix's entries.
    fn work(&self) -> usize {
        match &self.plan.calls[0] {
            Call::Chunk { prog, .. } => prog.code.len(),
            Call::Loop { spec: CallKind::Ode(s), .. } => s.step_work(),
            Call::Loop { args, outs, .. } => args.len() * outs.len(),
        }
    }

    fn layout(&self, second: bool) -> Layout {
        let d = self.dirs.len();
        let m = if second { d * (d + 1) / 2 } else { 0 };
        Layout { n: d as u16, m: m as u16, ..Layout::F64 }
    }

    /// The outer slot of direction `a`.
    fn slot(&self, a: usize) -> usize {
        self.ins[self.dirs[a] as usize] as usize
    }

    /// The effects its outputs can carry.
    fn effects(&self, live: &[Vec<u64>]) -> Vec<usize> {
        let mut all = vec![0u64; live.first().map_or(0, Vec::len)];
        for a in 0..self.dirs.len() {
            all.iter_mut().zip(&live[self.slot(a)]).for_each(|(x, y)| *x |= y);
        }
        (0..all.len() * 64).filter(|&k| all[k / 64] >> (k % 64) & 1 == 1).collect()
    }

    fn forward(
        &self, layout: Layout, seeds: usize, buf: &mut [f64], tb: &mut [f64],
        live: &mut [Vec<u64>], auto: &mut crate::ode::solver::OdeAutoSwitchState,
    ) -> Option<RowsFwd> {
        let (n, l, second) = (layout.n as usize, layout.lanes(), layout.m > 0);
        let (stride, d) = (tb.len() / seeds.max(1), self.dirs.len());
        let own = self.layout(second);
        let lo = own.lanes();
        // (A segment nothing moves still has values: one direction, along which it stands still.)
        let dirs = d.max(1);
        let mut u = vec![0.0; self.ins.len() * lo];
        let mut tu = vec![0.0; dirs * u.len()];
        for (i, &s) in self.ins.iter().enumerate() {
            u[i * lo] = buf[s as usize * l];
        }
        for (a, &i) in self.dirs.iter().enumerate() {
            u[i as usize * lo + 1 + a] = 1.0;
            tu[a * u.len() + i as usize * lo] = 1.0;
        }
        let run = self.plan.forward_rows_from(own, &u, &[], &tu, dirs, auto)?;
        let k = self.effects(live);
        let (nk, nt) = (k.len(), if second { k.len() * (k.len() + 1) / 2 } else { 0 });
        let mut z = Lanes::new(d, nk, second);
        z.read(|a| self.slot(a) * l, buf, n, &k);
        let n_out = self.outs.len();
        // Per output `U`.
        let mut bend = vec![0.0; n_out * d * nk];
        let (mut y1, mut y2) = (vec![0.0; nk], vec![0.0; nt]);
        for (o, &so) in self.outs.iter().enumerate() {
            let so = so as usize;
            let y = self.plan.rows_out(&run, o, 0).0;
            for &k in &k {
                live[so][k / 64] |= 1 << (k % 64);
            }
            buf[so * l] = y[0];
            y1.fill(0.0);
            y2.fill(0.0);
            for a in 0..d {
                axpy(y[1 + a], &z.one[a * nk..][..nk], &mut y1);
                axpy(y[1 + a], &z.two[a * nt..][..nt], &mut y2);
            }
            if second {
                let u = &mut bend[o * d * nk..][..d * nk];
                sym_rows(&y[1 + d..], &z.one, nk, d, u);
                for a in (0..d).filter(|&a| z.has[a].0) {
                    for k in 0..nk {
                        axpy(z.one[a * nk + k], &u[a * nk..][..=k], &mut y2[k * (k + 1) / 2..]);
                    }
                }
            }
            scatter(&y1, &y2, n, &k, &mut buf[so * l..][..l]);
        }
        let mut zb = Lanes::new(d, nk, second);
        let (mut along, mut g) = (vec![0.0; d], vec![0.0; d]);
        let (mut t, mut v) = (vec![0.0; own.m as usize], vec![0.0; d * nk]);
        for b in 0..seeds {
            let tb = &mut tb[b * stride..][..stride];
            along.iter_mut().enumerate().for_each(|(e, x)| *x = tb[self.slot(e) * l]);
            zb.read(|a| self.slot(a) * l, tb, n, &k);
            if !zb.any() && along.iter().all(|x| *x == 0.0) {
                continue;
            }
            for (o, &so) in self.outs.iter().enumerate() {
                let y = self.plan.rows_out(&run, o, 0).0;
                let mut value = 0.0;
                (g.fill(0.0), t.fill(0.0));
                for (e, &x) in along.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    let ye = self.plan.rows_out(&run, o, e).1;
                    value += ye[0] * x;
                    axpy(x, &ye[1..], &mut g);
                    axpy(x, &ye[1 + d..], &mut t);
                }
                (y1.fill(0.0), y2.fill(0.0));
                for a in 0..d {
                    axpy(g[a], &z.one[a * nk..][..nk], &mut y1);
                    axpy(y[1 + a], &zb.one[a * nk..][..nk], &mut y1);
                }
                if second {
                    v.fill(0.0);
                    sym_rows(&t, &z.one, nk, d, &mut v);
                    let u = &bend[o * d * nk..][..d * nk];
                    for a in 0..d {
                        if zb.has[a].1 {
                            axpy(y[1 + a], &zb.two[a * nt..][..nt], &mut y2);
                        }
                        if z.has[a].1 {
                            axpy(g[a], &z.two[a * nt..][..nt], &mut y2);
                        }
                        let at = a * nk..(a + 1) * nk;
                        let (za, ba) = (&z.one[at.clone()], &zb.one[at.clone()]);
                        let (ua, va) = (&u[at.clone()], &v[at]);
                        for k in 0..nk {
                            let to = &mut y2[k * (k + 1) / 2..][..=k];
                            if zb.has[a].0 {
                                axpy(ba[k], ua, to);
                                axpy(ua[k], ba, to);
                            }
                            axpy(za[k], va, to);
                        }
                    }
                }
                let to = &mut tb[so as usize * l..][..l];
                to[0] = value;
                scatter(&y1, &y2, n, &k, to);
            }
        }
        Some(run)
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse(
        &self, run: &RowsFwd, layout: Layout, seeds: usize, live: &[Vec<u64>], sh: &mut [f64],
        ts: &mut [f64],
    ) -> bool {
        let (n, l, second) = (layout.n as usize, layout.lanes(), layout.m > 0);
        let (need, d, n_out) = (sh.len() / 2, self.dirs.len(), self.outs.len());
        let lo = run.layout.lanes();
        let k = self.effects(live);
        let (nk, nt) = (k.len(), if second { k.len() * (k.len() + 1) / 2 } else { 0 });
        let mut z = Lanes::new(d, nk, second);
        z.read(|a| self.slot(a) * l, sh, n, &k);
        // The weights, `H`, and the own reverse of `(w, r, R)`.
        let mut w = Lanes::new(n_out, nk, second);
        w.read(|o| need + self.outs[o] as usize * l, sh, n, &k);
        let mut h = vec![0.0; if second { n_out * d * nk } else { 0 }];
        let mut du = vec![0.0; n_out * lo];
        let twice = |a: usize, b: usize| if a == b { 1.0 } else { 2.0 };
        for o in 0..n_out {
            let (w1, w2) = (&w.one[o * nk..][..nk], &w.two[o * nt..][..nt]);
            let du = &mut du[o * lo..][..lo];
            du[0] = sh[need + self.outs[o] as usize * l];
            for a in 0..d {
                let za = &z.one[a * nk..][..nk];
                du[1 + a] = dot(w1, za) + dot(w2, &z.two[a * nt..][..nt]);
                if second && w.has[o].1 {
                    weigh(w2, za, &mut h[(o * d + a) * nk..][..nk]);
                    for b in 0..=a {
                        let hb = &h[(o * d + b) * nk..][..nk];
                        du[1 + d + tri(a, b)] = twice(a, b) * dot(za, hb);
                    }
                }
            }
        }
        let n_in = self.ins.len();
        let (mut ub, mut ut) = (vec![0.0; n_in * lo], vec![0.0; run.seeds * n_in * lo]);
        if !self.plan.reverse_rows(run, &du, None, &mut ub, &mut [], &mut ut, &mut []) {
            return false;
        }
        let (mut o1, mut o2) = (vec![0.0; nk], vec![0.0; nt]);
        for a in 0..d {
            (o1.fill(0.0), o2.fill(0.0));
            for o in 0..n_out {
                let y = self.plan.rows_out(run, o, 0).0;
                axpy(y[1 + a], &w.one[o * nk..][..nk], &mut o1);
                axpy(y[1 + a], &w.two[o * nt..][..nt], &mut o2);
                if second && w.has[o].1 {
                    for b in 0..d {
                        let hb = &h[(o * d + b) * nk..][..nk];
                        axpy(2.0 * y[1 + d + tri(a, b)], hb, &mut o1);
                    }
                }
            }
            let to = &mut sh[need + self.slot(a) * l..][..l];
            to[0] += ub[self.dirs[a] as usize * lo];
            scatter(&o1, &o2, n, &k, to);
        }
        // Each seed's tangents.
        let (mut zb, mut wb) = (Lanes::new(d, nk, second), Lanes::new(n_out, nk, second));
        let mut along = vec![0.0; d];
        let mut hb = vec![0.0; d * nk];
        let (mut g, mut t) = (vec![0.0; d], vec![0.0; run.layout.m as usize]);
        let (mut r, mut rr) = (vec![0.0; d], vec![0.0; run.layout.m as usize]);
        let (mut a0, mut a1, mut a2) = (vec![0.0; d], vec![0.0; d * nk], vec![0.0; d * nt]);
        for b in 0..seeds {
            let ts = &mut ts[b * 2 * need..][..2 * need];
            along.iter_mut().enumerate().for_each(|(e, x)| *x = ts[self.slot(e) * l]);
            zb.read(|a| self.slot(a) * l, ts, n, &k);
            wb.read(|o| need + self.outs[o] as usize * l, ts, n, &k);
            (a0.fill(0.0), a1.fill(0.0), a2.fill(0.0));
            for (e, &x) in along.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                for a in 0..d {
                    a0[a] += ut[(e * n_in + self.dirs[a] as usize) * lo] * x;
                }
            }
            for o in 0..n_out {
                let y = self.plan.rows_out(run, o, 0).0;
                (g.fill(0.0), t.fill(0.0));
                for (e, &x) in along.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    let ye = self.plan.rows_out(run, o, e).1;
                    axpy(x, &ye[1..], &mut g);
                    axpy(x, &ye[1 + d..], &mut t);
                }
                let (w1, w2) = (&w.one[o * nk..][..nk], &w.two[o * nt..][..nt]);
                let (b1, b2) = (&wb.one[o * nk..][..nk], &wb.two[o * nt..][..nt]);
                let own_h = if second { &h[o * d * nk..][..d * nk] } else { &h[..] };
                let bends = second && (w.has[o].1 || wb.has[o].1);
                if bends {
                    hb.fill(0.0);
                }
                for a in 0..d {
                    let (za, zba) = (&z.one[a * nk..][..nk], &zb.one[a * nk..][..nk]);
                    r[a] = dot(b1, za) + dot(w1, zba);
                    if z.has[a].1 && wb.has[o].1 {
                        r[a] += dot(b2, &z.two[a * nt..][..nt]);
                    }
                    if zb.has[a].1 && w.has[o].1 {
                        r[a] += dot(w2, &zb.two[a * nt..][..nt]);
                    }
                    if bends {
                        let to = &mut hb[a * nk..][..nk];
                        if wb.has[o].1 && z.has[a].0 {
                            weigh(b2, za, to);
                        }
                        if w.has[o].1 && zb.has[a].0 {
                            weigh(w2, zba, to);
                        }
                    }
                }
                if bends {
                    for a in 0..d {
                        for c in 0..=a {
                            // `z_a·Ḣ_c + z_a,b·H_c`.
                            rr[tri(a, c)] = twice(a, c)
                                * (dot(&z.one[a * nk..][..nk], &hb[c * nk..][..nk])
                                    + dot(&zb.one[a * nk..][..nk], &own_h[c * nk..][..nk]));
                        }
                    }
                }
                let wd = ts[need + self.outs[o] as usize * l];
                for a in 0..d {
                    let ya = self.plan.rows_out(run, o, a).1;
                    a0[a] += wd * ya[0] + dot(&r, &ya[1..]);
                    let to = &mut a1[a * nk..][..nk];
                    axpy(y[1 + a], b1, to);
                    axpy(g[a], w1, to);
                    if bends {
                        a0[a] += dot(&rr, &ya[1 + d..]);
                        for c in 0..d {
                            axpy(2.0 * y[1 + d + tri(a, c)], &hb[c * nk..][..nk], to);
                            axpy(2.0 * t[tri(a, c)], &own_h[c * nk..][..nk], to);
                        }
                        let to = &mut a2[a * nt..][..nt];
                        axpy(y[1 + a], b2, to);
                        axpy(g[a], w2, to);
                    }
                }
            }
            for a in 0..d {
                let to = &mut ts[need + self.slot(a) * l..][..l];
                to[0] += a0[a];
                scatter(&a1[a * nk..][..nk], &a2[a * nt..][..nt], n, &k, to);
            }
        }
        true
    }
}

impl Plan {
    /// This plan's calls in pieces, where the row sweeps at `layout` are composed of them; `None`
    /// where the effects are the shorter basis ([`Pieces::shorter`]).
    pub(super) fn pieces(&self, layout: Layout) -> Option<&Pieces> {
        let n = layout.n as usize;
        let packed = Layout { n: layout.n, m: (n * (n + 1) / 2) as u16, ..Layout::F64 };
        #[cfg(any(test, feature = "test-support"))]
        if PIECES_OFF.with(std::cell::Cell::get) {
            return None;
        }
        if n == 0 || (layout != packed && layout != (Layout { m: 0, ..packed })) {
            return None;
        }
        let pieces = self.pieces.get_or_init(|| self.in_pieces()).as_ref();
        #[cfg(any(test, feature = "test-support"))]
        if PIECES_ON.with(std::cell::Cell::get) {
            return pieces;
        }
        pieces.filter(|p| p.shorter(n, layout.m > 0))
    }

    fn in_pieces(&self) -> Option<Pieces> {
        let mut work = Vec::new();
        let mut calls = Vec::with_capacity(self.calls.len());
        for c in &self.calls {
            let at = |of: &[u32], i: &[u32]| i.iter().map(|&i| of[i as usize]).collect::<Vec<_>>();
            let pieces: Vec<Piece> = match c {
                Call::Chunk { prog, idx, lits, .. } => {
                    let (ins, outs) = idx.split_at(prog.n_in);
                    let of = |p: &Part| {
                        let call = Call::Chunk {
                            prog: p.prog.clone(),
                            idx: (0..(p.ins.len() + p.outs.len()) as u32).collect(),
                            lits: p.lits.iter().map(|&i| lits[i as usize]).collect(),
                            guard: None,
                        };
                        Piece::new(call, at(ins, &p.ins), at(outs, &p.outs), p.dirs.clone(), self)
                    };
                    prog.parts.get_or_init(|| parts(prog)).as_ref()?.iter().map(of).collect()
                }
                Call::Loop { spec, args, outs } => {
                    let whole = |spec: CallKind, dirs: Vec<u32>| {
                        let slots = |a: usize, b: usize| (a as u32..(a + b) as u32).collect();
                        let (ni, no) = (args.len(), outs.len());
                        let call = Call::Loop { spec, args: slots(0, ni), outs: slots(ni, no) };
                        Piece::new(call, args.to_vec(), outs.to_vec(), dirs, self)
                    };
                    match spec {
                        CallKind::Ode(s) => {
                            let (own, dirs) = s.along_inputs()?;
                            vec![whole(CallKind::Ode(own), dirs)]
                        }
                        CallKind::Fixed(_) => return None,
                        CallKind::Linear(s) => {
                            // A gap reads the arguments, or the state the gap before left.
                            let all = [&args[..], &outs[..]].concat();
                            let of = |spec: linear::Segment, ins: &[u32], dirs, to: usize| {
                                let (ni, no) = (ins.len() as u32, spec.n_out() as u32);
                                let call = Call::Loop {
                                    spec: CallKind::Linear(spec),
                                    args: (0..ni).collect(),
                                    outs: (ni..ni + no).collect(),
                                };
                                let outs = outs[to..to + no as usize].to_vec();
                                Piece::new(call, at(&all, ins), outs, dirs, self)
                            };
                            match s {
                                linear::Segment::Flow(f) => (f.gap_by_gap().into_iter())
                                    .map(|g| {
                                        let spec = linear::Segment::Flow(Arc::new(g.spec));
                                        of(spec, &g.ins, g.dirs, g.at)
                                    })
                                    .collect(),
                                linear::Segment::Modes(m) => (m.gap_by_gap().into_iter())
                                    .map(|g| {
                                        let spec = linear::Segment::Modes(Arc::new(g.spec));
                                        of(spec, &g.ins, g.dirs, g.at)
                                    })
                                    .collect(),
                            }
                        }
                    }
                }
            };
            work.extend(pieces.iter().map(|p| (p.work(), p.dirs.len())));
            calls.push(pieces);
        }
        // What [`Layout`] can say: its packed lanes are counted in 16 bits.
        let fits = |d: usize| d * (d + 1) / 2 <= usize::from(u16::MAX);
        work.iter().all(|&(_, d)| fits(d)).then_some(Pieces { calls, work })
    }

    /// [`Plan::forward_rows`]' slots composed of the pieces' runs.
    pub(super) fn forward_composed(
        &self, pieces: &Pieces, layout: Layout, seeds: usize, buf: &mut [f64], tb: &mut [f64],
        auto: &mut crate::ode::solver::OdeAutoSwitchState,
    ) -> Option<Runs> {
        if self.ode_override.is_some_and(|ov| crate::ode::solver::current_ode_override() != ov) {
            return None;
        }
        let (n, l) = (layout.n as usize, layout.lanes());
        self.lay_consts(buf, l);
        let mut live = vec![vec![0u64; n.div_ceil(64)]; self.n_slots];
        for (s, live) in live.iter_mut().enumerate().take(self.n_eta + self.n_theta) {
            let mut mark = |lanes: &[f64]| {
                for k in (0..n).filter(|&k| lanes[1 + k] != 0.0) {
                    live[k / 64] |= 1 << (k % 64);
                }
                // A second derivative without a first one.
                for a in 0..if layout.m > 0 { n } else { 0 } {
                    for b in (0..=a).filter(|&b| lanes[1 + n + tri(a, b)] != 0.0) {
                        live[a / 64] |= 1 << (a % 64);
                        live[b / 64] |= 1 << (b % 64);
                    }
                }
            };
            mark(&buf[s * l..][..l]);
            (0..seeds).for_each(|b| mark(&tb[b * self.n_slots * l + s * l..][..l]));
        }
        let mut values: Vec<f64> = (0..self.n_slots).map(|s| buf[s * l]).collect();
        let mut calls = Vec::with_capacity(self.calls.len());
        let value_kernels = self.fns(Layout::F64, Sweep::Forward)?;
        for ((c, k), ps) in self.calls.iter().zip(value_kernels.iter()).zip(&pieces.calls) {
            if let (Call::Chunk { prog, idx, lits, guard }, Kern::Chunk(k)) = (c, k) {
                // Every output's value, a comparison's and the guard's too.
                // SAFETY: as every chunk call: `values` holds a lane per slot.
                unsafe {
                    k.call(values.as_mut_ptr(), std::ptr::null_mut(), idx.as_ptr(), lits.as_ptr())
                };
                for &o in &idx[prog.n_in..] {
                    buf[o as usize * l] = values[o as usize];
                }
                if guard.is_some_and(|g| values[g as usize] != 1.0) {
                    calls.resize_with(self.calls.len(), Vec::new);
                    return Some(Runs { calls, live });
                }
            }
            let mut runs = Vec::with_capacity(ps.len());
            for p in ps {
                runs.push(p.forward(layout, seeds, buf, tb, &mut live, auto)?);
                p.outs.iter().for_each(|&o| values[o as usize] = buf[o as usize * l]);
            }
            calls.push(runs);
        }
        Some(Runs { calls, live })
    }

    /// [`Plan::reverse_rows`]' sweep over the slots `sh` and `ts`, composed as the forward was.
    pub(super) fn reverse_composed(
        &self, pieces: &Pieces, runs: &Runs, layout: Layout, seeds: usize, sh: &mut [f64],
        ts: &mut [f64],
    ) -> bool {
        pieces.calls.iter().zip(&runs.calls).rev().all(|(ps, rs)| {
            let mut each = ps.iter().zip(rs).rev();
            each.all(|(p, r)| p.reverse(r, layout, seeds, &runs.live, sh, ts))
        })
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: the row sweeps along the effects, the composed ones' oracle.
    pub static PIECES_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test switch: the row sweeps composed wherever the calls have pieces, the shorter or not.
    pub static PIECES_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Row forwards this thread composed.
    pub static COMPOSED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
