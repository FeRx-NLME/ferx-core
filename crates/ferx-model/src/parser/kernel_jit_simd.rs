//! Two-lane SIMD for a chunk's scalar function (#2786): the lane-parallel arithmetic of a
//! dual's tangent lanes, and the same arithmetic on neighbouring slots, as `f64x2` operations.
//!
//! A chunk's [`Func`] is scalar — one instruction per lane of every dual operation — and a
//! slot's lanes are contiguous in the buffer. So the same operation on two neighbouring lanes,
//! reading neighbouring lanes (or one shared scalar: a dual's value lane), is one vector
//! operation. [`packs`] finds them bottom-up from the slots' loads, the way an SLP vectorizer
//! does: a pair of loads of lanes `k`, `k + 1` of a slot is a pack; a pair of instructions of
//! the same operation whose operands are, position by position, a pack or one shared value is
//! a pack; a pair of stores of a pack's lanes to neighbouring lanes is one vector store. What
//! that leaves scalar, all of a value kernel, is paired top-down from the stores to
//! neighbouring slots ([`across`]): a system's states run the same operations. Each
//! lane computes exactly its scalar instruction — the same IEEE operation on the same operands,
//! nothing reassociated — so the vector code gives the scalar tier's bits.
//!
//! A pack is emitted where its later member was, so the nodes are rescheduled: a topological
//! order of the packs and the remaining scalars ([`Packs::order`]) that keeps every memory
//! access and host call in program order relative to the ones it could alias.
use super::ir::{self, Inst, Shim1, V};
use super::FxBuild;
use std::collections::{HashMap, HashSet};

/// One node of the vectorized function: a scalar instruction or a pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Node {
    Scalar(V),
    Pack(u32),
}

/// A function's packs and the order its nodes are emitted in.
pub(in super::super) struct Packs {
    /// Per instruction: its pack and lane, when packed.
    pub(super) of: Vec<Option<(u32, u8)>>,
    /// Each pack's members, lane 0 then lane 1.
    pub(in super::super) members: Vec<[V; 2]>,
    /// Every node, in an order that respects each node's operands and memory order; the
    /// nodes of a reverse's forward prefix all come before its seed loop's.
    pub(super) order: Vec<Node>,
}

/// An operation that can be a pack (beyond loads and stores).
fn vector_op(i: &Inst) -> bool {
    matches!(
        i,
        Inst::Add(..)
            | Inst::Sub(..)
            | Inst::Mul(..)
            | Inst::Div(..)
            | Inst::Neg(..)
            | Inst::Abs(..)
            | Inst::Call1(Shim1::Sqrt, _)
    )
}

/// Operand `j` of `i` ([`operands`]' order).
pub(super) fn operand(i: &Inst, j: usize) -> V {
    operands(i).0[j]
}

/// The value operands of `i` (a store's stored value included).
pub(super) fn operands(i: &Inst) -> ([V; 3], usize) {
    match *i {
        Inst::Add(a, b)
        | Inst::Sub(a, b)
        | Inst::Mul(a, b)
        | Inst::Div(a, b)
        | Inst::Powf(a, b)
        | Inst::Cmp(_, a, b)
        | Inst::And(a, b)
        | Inst::Or(a, b)
        | Inst::Gamma { a, x: b, .. } => ([a, b, 0], 2),
        Inst::Neg(a)
        | Inst::Abs(a)
        | Inst::Floor(a)
        | Inst::Ceil(a)
        | Inst::Call1(_, a)
        | Inst::StopGrad(a)
        | Inst::HostArg(a)
        | Inst::Store { v: a, .. } => ([a, 0, 0], 1),
        Inst::Select(c, a, b) => ([c, a, b], 3),
        Inst::Load { .. } | Inst::Const(_) | Inst::Host(_) | Inst::HostOut(_) => ([0; 3], 0),
    }
}

/// The two instructions are the same operation (operands aside).
fn same_op(a: &Inst, b: &Inst) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
        && match (a, b) {
            (Inst::Call1(x, _), Inst::Call1(y, _)) => x == y,
            _ => true,
        }
}

/// Which buffer a memory access reads or writes: the slots (`0`), the adjoints (`1`), or
/// none (the read-only literals).
fn mem_class(arg: u8) -> Option<u8> {
    match arg {
        0 | 3 => Some(0),
        4 | 7 => Some(1),
        // Written by a forward alone and read by a reverse alone: never both in one function.
        a if ir::tape_pair(a) => Some(2),
        _ => None,
    }
}

/// The packs being built.
struct Growing<'a> {
    insts: &'a [Inst],
    users: Vec<Vec<V>>,
    of: Vec<Option<(u32, u8)>>,
    members: Vec<[V; 2]>,
    /// Per instruction a depth: above its operands' and, in a pack, its partner's. Two of one
    /// depth depend on each other in no way, their packs' other members included.
    depth: Vec<u32>,
    /// [`Self::joins`]'s: the depths it changed, and the instructions whose users are to follow.
    raised: Vec<(V, u32)>,
    follow: Vec<V>,
}

impl<'a> Growing<'a> {
    fn new(insts: &'a [Inst]) -> Self {
        let n = insts.len();
        let (mut users, mut depth) = (vec![Vec::new(); n], vec![0; n]);
        for (at, i) in insts.iter().enumerate() {
            let (ops, k) = operands(i);
            for &o in &ops[..k] {
                users[o as usize].push(at as V);
                depth[at] = depth[at].max(depth[o as usize] + 1);
            }
        }
        let (of, members) = (vec![None; n], Vec::new());
        Growing { insts, users, of, members, depth, raised: Vec::new(), follow: Vec::new() }
    }

    fn add(&mut self, m: [V; 2]) -> u32 {
        let p = self.members.len() as u32;
        self.of[m[0] as usize] = Some((p, 0));
        self.of[m[1] as usize] = Some((p, 1));
        self.members.push(m);
        p
    }

    /// `(x, y)` is a pack, in this order.
    fn paired(&self, x: V, y: V) -> bool {
        self.of[x as usize].is_some_and(|(p, l)| l == 0 && self.members[p as usize][1] == y)
    }

    /// Whether `x` and `y` can be one pack beside the others: neither is computed from the
    /// other, a pack's members taken as one instruction. The shallower goes down to the
    /// deeper's depth and what reads it below that; where this comes back to the two, one is
    /// computed from the other. Refused too where it moves more than a bounded number.
    fn joins(&mut self, x: V, y: V) -> bool {
        let at = self.depth[x as usize].max(self.depth[y as usize]);
        self.raise([x, y], at);
        while let Some(i) = self.follow.pop() {
            let below = self.depth[i as usize] + 1;
            for k in 0..self.users[i as usize].len() {
                let u = self.users[i as usize][k];
                if self.depth[u as usize] >= below {
                    continue;
                }
                if u == x || u == y || self.raised.len() > 256 {
                    self.follow.clear();
                    while let Some((i, was)) = self.raised.pop() {
                        self.depth[i as usize] = was;
                    }
                    return false;
                }
                let both = self.of[u as usize].map_or([u, u], |(p, _)| self.members[p as usize]);
                self.raise(both, below);
            }
        }
        self.raised.clear();
        true
    }

    fn raise(&mut self, both: [V; 2], to: u32) {
        for i in both {
            let was = std::mem::replace(&mut self.depth[i as usize], to);
            if was != to {
                self.raised.push((i, was));
                self.follow.push(i);
            }
        }
    }
}

/// Packs across slots, of what the tangent lanes' packs leave (the values, an odd lane): a
/// system's states run the same operations on neighbouring slots (a step's stage sums, their
/// transposes). From each pair of stores to neighbouring slots up through the operands, two of
/// the same operation at a time; two values that do not pair are gathered into a vector for the
/// pack that reads them. A tree stays where it takes fewer instructions than its scalars, with
/// its gathers, its splats and the second lanes read out of it counted.
fn across(
    g: &mut Growing<'_>, lanes: usize, region: &dyn Fn(usize) -> u8,
    last_store: &[[Option<u32>; 3]],
) {
    let insts = g.insts;
    let mut stores: Vec<((u8, u32), V)> = (insts.iter())
        .filter_map(|i| match *i {
            Inst::Store { arg, off, v } => Some(((arg, off), v)),
            _ => None,
        })
        .collect();
    stores.sort_unstable();
    let at: HashMap<(u8, u32), V, FxBuild> = stores.iter().copied().collect();
    // The pairs in one register already: splats, gathers.
    let mut made: HashSet<(V, V), FxBuild> = HashSet::default();
    let mut work = Vec::new();
    for ((arg, off), x) in stores {
        let step = if ir::tape_pair(arg) { 1 } else { lanes as u32 };
        let Some(&y) = off.checked_add(step).and_then(|next| at.get(&(arg, next))) else {
            continue;
        };
        let first = g.members.len();
        let (mut cost, mut new) = (0isize, Vec::new());
        work.push((x, y));
        while let Some((x, y)) = work.pop() {
            if g.paired(x, y) || made.contains(&(x, y)) {
                continue;
            }
            let (i, j) = (&insts[x as usize], &insts[y as usize]);
            let alike = match (i, j) {
                (Inst::Load { arg: p, off: o }, Inst::Load { arg: q, off: r }) => {
                    ir::tape_pair(*p)
                        && p == q
                        && *r == o + 1
                        && last_store[x as usize] == last_store[y as usize]
                }
                _ => vector_op(i) && same_op(i, j),
            };
            let free = x != y && g.of[x as usize].is_none() && g.of[y as usize].is_none();
            if !(alike && free && region(x as usize) == region(y as usize) && g.joins(x, y)) {
                made.insert((x, y));
                new.push((x, y));
                cost += 1;
                continue;
            }
            g.add([x, y]);
            cost -= 1;
            let ((o0, k), (o1, _)) = (operands(i), operands(j));
            work.extend((0..k).map(|j| (o0[j], o1[j])));
        }
        for m in &g.members[first..] {
            cost += g.users[m[1] as usize].iter().any(|&u| g.of[u as usize].is_none()) as isize;
        }
        if cost >= 0 {
            for m in g.members.drain(first..).flatten() {
                g.of[m as usize] = None;
            }
            new.iter().for_each(|p| _ = made.remove(p));
        }
    }
}

/// The packs of `f`, and the order they are run in ([`pairs`]).
pub(in super::super) fn packs(
    f: &ir::Func, lanes: usize, rev: bool, prefix: usize,
) -> Option<Packs> {
    let (of, members) = pairs(f, lanes, rev, prefix)?;
    let order = schedule(&f.insts, &of, &members)?;
    Some(Packs { of, members, order })
}

/// Per instruction its pack and lane, and each pack's members.
type Pairs = (Vec<Option<(u32, u8)>>, Vec<[V; 2]>);

/// The packs of `f` (`lanes` lanes per slot; with `rev`, its first `prefix` instructions are
/// the reverse's forward, the rest its seed loop's body). `None` when nothing packs.
pub(in super::super) fn pairs(
    f: &ir::Func, lanes: usize, rev: bool, prefix: usize,
) -> Option<Pairs> {
    let insts = &f.insts;
    let n = insts.len();
    let region = |i: usize| (rev && i >= prefix) as u8;
    // The last store into each buffer before an instruction, to keep a pair of loads from
    // straddling one.
    let mut last_store: Vec<[Option<u32>; 3]> = Vec::with_capacity(n);
    {
        let mut cur = [None; 3];
        for (at, i) in insts.iter().enumerate() {
            last_store.push(cur);
            if let Inst::Store { arg, .. } = *i {
                if let Some(c) = mem_class(arg) {
                    cur[c as usize] = Some(at as u32);
                }
            }
        }
    }
    let mut g = Growing::new(insts);
    let mut work: Vec<u32> = Vec::new();
    // Seeds: the loads of neighbouring lanes of a slot, paired from lane 1 (lane 0, the value,
    // is computed apart from its tangents).
    let mut loads: HashMap<(u8, u32), V, FxBuild> = HashMap::default();
    for (at, i) in insts.iter().enumerate() {
        if let Inst::Load { arg, off } = *i {
            if mem_class(arg).is_some() {
                loads.insert((arg, off), at as V);
            }
        }
    }
    let mut keys: Vec<(u8, u32)> = loads.keys().copied().collect();
    keys.sort_unstable();
    for (arg, off) in keys {
        let lane = off as usize % lanes;
        let first = if ir::tape_pair(arg) {
            off % 2 == 0 && lanes >= 3
        } else {
            lane % 2 == 1 && lane + 1 < lanes
        };
        if !first {
            continue;
        }
        let (Some(&a), Some(&b)) = (loads.get(&(arg, off)), loads.get(&(arg, off + 1))) else {
            continue;
        };
        let c = mem_class(arg).expect("a buffer") as usize;
        if region(a as usize) != region(b as usize)
            || last_store[a as usize][c] != last_store[b as usize][c]
        {
            continue;
        }
        work.push(g.add([a, b]));
    }
    // Grow: the users of a pack's lanes that pair up.
    while let Some(p) = work.pop() {
        let [p0, p1] = g.members[p as usize];
        for rank in 0..g.users[p0 as usize].len() {
            let u0 = g.users[p0 as usize][rank];
            if g.of[u0 as usize].is_some() || !vector_op(&insts[u0 as usize]) {
                continue;
            }
            let (ops0, k) = operands(&insts[u0 as usize]);
            // The lanes were emitted alike: the partner is likeliest where its lane is.
            let len = g.users[p1 as usize].len();
            let found = (rank..len).chain(0..rank.min(len)).find_map(|at| {
                let u1 = g.users[p1 as usize][at];
                if u1 == u0
                    || g.of[u1 as usize].is_some()
                    || !same_op(&insts[u0 as usize], &insts[u1 as usize])
                    || region(u0 as usize) != region(u1 as usize)
                {
                    return None;
                }
                let (ops1, _) = operands(&insts[u1 as usize]);
                let fits = (0..k).all(|j| {
                    let (x0, x1) = (ops0[j], ops1[j]);
                    // A shared operand is a splat — unless it is one of the new pair.
                    (x0 == x1 && x0 != u0 && x0 != u1) || g.paired(x0, x1)
                });
                (fits && g.joins(u0, u1)).then_some(u1)
            });
            if let Some(u1) = found {
                work.push(g.add([u0, u1]));
            }
        }
    }
    across(&mut g, lanes, &region, &last_store);
    // Stores of a pack's lanes to neighbouring lanes of a slot.
    let mut stores: HashMap<(u8, u32), V, FxBuild> = HashMap::default();
    for (at, i) in insts.iter().enumerate() {
        if let Inst::Store { arg, off, .. } = *i {
            if ir::tape_pair(arg) || (arg == 3 && (!rev || prefix == 0)) || (arg == 4 && rev) {
                stores.insert((arg, off), at as V);
            }
        }
    }
    let mut keys: Vec<(u8, u32)> = stores.keys().copied().collect();
    keys.sort_unstable();
    for (arg, off) in keys {
        let straddles =
            if ir::tape_pair(arg) { off % 2 == 1 } else { off as usize % lanes + 1 >= lanes };
        if straddles {
            continue;
        }
        let (Some(&a), Some(&b)) = (stores.get(&(arg, off)), stores.get(&(arg, off + 1))) else {
            continue;
        };
        if g.of[a as usize].is_some() || g.of[b as usize].is_some() {
            continue;
        }
        let (Inst::Store { v: va, .. }, Inst::Store { v: vb, .. }) =
            (insts[a as usize], insts[b as usize])
        else {
            continue;
        };
        if !g.paired(va, vb) || region(a as usize) != region(b as usize) {
            continue;
        }
        // Nothing of the same buffer between them (an adjoint store reads back its slot).
        let (lo, hi) = (a.min(b) as usize, a.max(b) as usize);
        let c = mem_class(arg).expect("a buffer");
        if insts[lo + 1..hi].iter().any(|i| match *i {
            Inst::Load { arg, .. } | Inst::Store { arg, .. } => mem_class(arg) == Some(c),
            _ => false,
        }) {
            continue;
        }
        g.add([a, b]);
    }
    let Growing { of, members, .. } = g;
    (!members.is_empty()).then_some((of, members))
}

/// What waits for one argument's stores, or its loads: those since the last gate, and that gate.
#[derive(Default)]
struct Gate {
    since: Vec<usize>,
    at: Option<usize>,
}

/// An order of the nodes in which each follows what it reads and what it waits for in memory:
/// the program's, a pack where its later member was or where it is first read. `None` on a cycle
/// (a pack that would have to come before itself).
fn schedule(insts: &[Inst], of: &[Option<(u32, u8)>], members: &[[V; 2]]) -> Option<Vec<Node>> {
    let n = insts.len();
    let np = members.len();
    // Node ids: instructions `0..n` (a packed one stands for its pack), packs `n..n + np`, gates.
    let node = |i: usize| of[i].map_or(i, |(p, _)| n + p as usize);
    // Memory order. One argument's offsets are places apart (a call's table names each of its
    // slots once), so there only an access to the same offset waits; another argument's may be
    // any of them. What waits for all of an argument's accesses waits for a gate that does.
    let mut waits: Vec<Vec<usize>> = vec![Vec::new(); n + np];
    let mut places: HashMap<(u8, u32), Vec<(bool, usize)>, FxBuild> = HashMap::default();
    let mut args: Vec<(u8, [Gate; 2])> = Vec::new();
    // A host call runs on a queue its instructions fill and read in program order.
    let mut host = None;
    for (at, i) in insts.iter().enumerate() {
        let d = node(at);
        let (arg, off, store) = match *i {
            Inst::Load { arg, off } => (arg, off, false),
            Inst::Store { arg, off, .. } => (arg, off, true),
            Inst::Host(_) | Inst::HostArg(_) | Inst::HostOut(_) => {
                waits[d].extend(host.replace(d));
                continue;
            }
            _ => continue,
        };
        let Some(c) = mem_class(arg) else { continue };
        let place = places.entry((arg, off)).or_default();
        waits[d].extend(place.iter().filter(|&&(st, s)| (st || store) && s != d).map(|x| x.1));
        place.push((store, d));
        for (_, g) in args.iter_mut().filter(|(a, _)| *a != arg && mem_class(*a) == Some(c)) {
            // A load waits for the stores, a store for the loads too. The gate before this one
            // is waited for by what is new: whoever asked for it came in between.
            for g in &mut g[..1 + store as usize] {
                if !g.since.is_empty() {
                    g.at = Some(waits.len());
                    waits.push(std::mem::take(&mut g.since));
                }
                waits[d].extend(g.at);
            }
        }
        let a = args.iter().position(|(a, _)| *a == arg).unwrap_or_else(|| {
            args.push((arg, Default::default()));
            args.len() - 1
        });
        args[a].1[1 - store as usize].since.push(d);
    }
    // Node `d`'s `k`-th predecessor: its instructions' operands, then what it waits for.
    let before = |d: usize, mut k: usize| -> Option<usize> {
        let m =
            if d < n { [d as V, d as V] } else { members.get(d - n).copied().unwrap_or_default() };
        let own = if d < n {
            1
        } else if d < n + np {
            2
        } else {
            0
        };
        for &i in &m[..own] {
            let (ops, len) = operands(&insts[i as usize]);
            if k < len {
                return Some(node(ops[k] as usize));
            }
            k -= len;
        }
        waits[d].get(k).copied()
    };
    // Per node: not met, or its predecessors under way, or placed.
    let mut met = vec![0u8; waits.len()];
    let mut order = Vec::with_capacity(n - np);
    let mut open: Vec<(usize, usize)> = Vec::new();
    for at in 0..n {
        let d = node(at);
        // A pack's earlier member leaves it to the later one.
        if met[d] != 0 || d >= n && (at as V) < members[d - n][0].max(members[d - n][1]) {
            continue;
        }
        met[d] = 1;
        open.push((d, 0));
        while let Some((d, k)) = open.last_mut() {
            let d = *d;
            let Some(b) = before(d, *k) else {
                met[d] = 2;
                open.pop();
                if d < n {
                    order.push(Node::Scalar(d as V));
                } else if d < n + np {
                    order.push(Node::Pack((d - n) as u32));
                }
                continue;
            };
            *k += 1;
            match met[b] {
                0 => {
                    met[b] = 1;
                    open.push((b, 0));
                }
                1 => return None,
                _ => {}
            }
        }
    }
    Some(order)
}
