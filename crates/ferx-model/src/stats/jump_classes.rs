//! A likelihood that jumps in a random effect, as a sum of smooth ones.
//!
//! A lag crossing a record, an `if` or a `floor` on a random effect jumps where a combination
//! `s = dᵀη` of the effects, the quantity compared, passes a place `c`. The places cut the line
//! of `s` into intervals. Each is a *class*: with `η = M·z`, `z` standard normal and `z₁` the
//! score of `s`, `z₁` is mapped into the interval `(A, B)` from a standard normal `x` by
//! `Φ(z₁) = Φ(A) + (Φ(B) − Φ(A))·Φ(x)` (`interval_score`), the class has probability
//! `Φ(B) − Φ(A)`, and the subject's likelihood is the sum over the classes. The integrand of
//! each is smooth on the whole space. The coordinate and the map are those of preintegration
//! (Griewank, Kuo, Leövey and Sloan 2018, *Math. Comput.* 87:1855) and of Genz (1992,
//! *J. Comput. Graph. Stat.* 1:141) for a cut-off normal; several quantities are taken one
//! after the other, as there, each on the interval that those before it leave.
//!
//! An occasion's effects are effects of their own in the twin, one set per occasion, which it
//! reads by the record's occasion; the effects between subjects come first, so that given them
//! the occasions' quantities are independent. With many occasions not every choice of intervals
//! is summed: see `crate::estimation::jump_classes` of the engine.
//!
//! The parser compiles the model's *twin* beside it (`to_scores`): the effects read as `M·z`,
//! with `M` and the intervals' ends θs of the twin that every subject and class sets for itself
//! ([`JumpClasses::lower`]). Every derivative then goes through the twin's ordinary θ gradient.

use crate::estimation::parameterization::{theta_packs_log, PackedCoord};
use crate::math::PortableMath;
use crate::parser::eta_shape::{ShapeKind, ShapeOut};
use crate::parser::model_parser::{
    assigned_vars_in_order, for_each_condition_operand, parse_jump_twin, visit_expr_nodes,
    visit_stmt_nodes, BinOp, BlockOmegaSpec, CmpOp, Condition, Expression as E, IndivParamProgram,
    ModelTimeGuard, OmegaSpec, ParseBindings, ParsedKappas, Statement, ThetaSpec,
};
use crate::sens::jet::DualT;
use crate::sens::num::{vm::VmNum, BranchCmp as B, JetFn, PkNum};
use crate::stats::eta_density::{DensityKind, EtaDensity};
use crate::stats::likelihood::iov_group_labels;
use crate::stats::normal_scores::coords;
use crate::stats::stacked_layout::{block_diag_stack, kappa_group_count};
use crate::types::{
    CompiledModel, DoseEvent, ModelParameters, OmegaMatrix, PkModel, RateMode, Subject,
};
use nalgebra::{DMatrix, DVector};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

/// `Φ(±37)` is the last tail an `f64` holds: a score there is at infinity.
const REACH: f64 = 37.0;

/// Where a condition's places are looked for, in sd: beyond lies a prior mass of 1e-12.
const LOOK: f64 = 7.0;

/// The places of one compared quantity past which a likelihood is not split: each is a mode
/// search per evaluation.
pub const MAX_PLACES: usize = 1000;

/// `ln Φ(z)`.
fn ln_phi<T: PkNum>(z: T) -> T {
    z.jet_unary(JetFn::LogNormCdf)
}

/// `ln(Φ(B) − Φ(A))`, from the tail both lie in or the nearer one.
pub(crate) fn ln_mass<T: PkNum>(a: T, b: T) -> T {
    let (a, b) = if (a + b).br_cmp_c(B::Gt, 0.0) { (-b, -a) } else { (a, b) };
    let ratio = (ln_phi(a) - ln_phi(b)).exp();
    ln_phi(b) + (-ratio).jet_unary(JetFn::Ln1p)
}

/// `args = [x, A, B]`: the score in `(A, B)` at the standard normal `x`; `x` itself on the line.
/// A fourth argument shifts both ends ([`shifted`]).
///
/// `Φ(z) = Φ(B)·(Φ(x) + Φ(−x)·Φ(A)/Φ(B))`, and `Φ(−z)` likewise; the score is read off the
/// smaller of the two, in logs, so that a far or a narrow interval keeps its digits.
pub(crate) fn interval_score<T: PkNum>(args: &[T]) -> T {
    let (x, mut a, mut b) = (args[0], args[1], args[2]);
    if let Some(&shift) = args.get(3) {
        [a, b] = shifted(a, b, shift);
    }
    if a.br_cmp_c(B::Le, -REACH) && b.br_cmp_c(B::Ge, REACH) {
        return x;
    }
    let phi = |z: T| z.jet_unary(JetFn::Pnorm);
    let ln_share = |x: T, near: T, far: T| {
        let near = ln_phi(near);
        near + (phi(x) + phi(-x) * (ln_phi(far) - near).exp()).ln()
    };
    let (p, q) = (ln_share(x, b, a), ln_share(-x, -a, -b));
    let one = T::from_f64(1.0);
    let side = T::select_if(B::Le, p, q, one, -one);
    side * T::select_if(B::Le, p, q, p, q).jet_unary(JetFn::LogNormInvCdf)
}

/// The interval `p = [A, B, r…]` once the scores `z` it waits for are known:
/// `(A − Σ r·z, B − Σ r·z)`.
fn ends<T: PkNum>(p: &[T], z: &[T]) -> [T; 2] {
    let shift = z.iter().zip(&p[2..]).fold(T::from_f64(0.0), |s, (&z, &r)| s + r * z);
    shifted(p[0], p[1], shift)
}

/// `(A − shift, B − shift)`, an end at infinity left there.
fn shifted<T: PkNum>(a: T, b: T, shift: T) -> [T; 2] {
    let cut = |v: T, open: bool| if open { v } else { v - shift };
    [cut(a, a.br_cmp_c(B::Le, -REACH)), cut(b, b.br_cmp_c(B::Ge, REACH))]
}

/// `Σ ln P` over the intervals that wait for a score, at the standard normals `x` of the effects
/// between subjects, those marked in `cut` cut to intervals: the share of the class
/// probability that moves with `x`. `p` holds the parameters of [`ends`] of every interval.
pub(crate) fn ln_mass_given<T: PkNum>(x: &[T], cut: &[DensityKind], p: &[T]) -> T {
    let (mut z, mut sum, mut rest) = (Vec::with_capacity(x.len()), T::from_f64(0.0), p);
    for (o, &x) in x.iter().enumerate() {
        if cut[o] != DensityKind::Interval {
            z.push(x);
            continue;
        }
        let own;
        (own, rest) = rest.split_at(2 + o);
        let [a, b] = ends(own, &z);
        if o > 0 {
            sum = sum + ln_mass(a, b);
        }
        z.push(interval_score(&[x, a, b]));
    }
    for own in rest.chunks(2 + z.len()) {
        let [a, b] = ends(own, &z);
        sum = sum + ln_mass(a, b);
    }
    sum
}

/// One effect of the twin's that is read through scores.
#[derive(Debug, Clone, Copy)]
struct Member {
    /// Its slot among the twin's effects.
    slot: usize,
    /// The occasion it belongs to; `None` between subjects.
    occasion: Option<usize>,
    /// Whether its score can be cut to an interval: the θ its parameters start at.
    ends: Option<usize>,
    /// The θ its row of `M` starts at.
    row: usize,
}

/// The twin's reading of its effects: the members in the order of the scores, those between
/// subjects first.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    members: Vec<Member>,
    /// How many, the first, keep their own scale and `Ω`: the engine reads them by their slot (a
    /// FREM covariate's, the residual error's), and the others are taken given them.
    raw: usize,
    /// How many are between subjects.
    between: usize,
    /// The twin's own θs, `first..first + n`.
    first: usize,
    n: usize,
    n_eta: usize,
    n_kappa: usize,
    /// The occasions the twin has effects for, 0 where no κ moves a jump: it keeps its κ then.
    occasions: usize,
}

impl Layout {
    /// The scores member `i` reads: those between subjects, and those of its occasion.
    fn reads_of(&self, i: usize) -> Vec<usize> {
        let own = self.members[i].occasion;
        let seen = |j: &usize| *j < self.between || self.members[*j].occasion == own;
        (0..self.members.len())
            .filter(seen)
            .filter(|j| own.is_some() || *j < self.between)
            .collect()
    }

    /// The scores that the interval of member `i` waits for.
    fn waits_for(&self, i: usize) -> usize {
        i.min(self.between)
    }

    /// Its θs, from `at`: the rows of `M`, then the intervals' parameters.
    fn number(&mut self) {
        let mut at = self.first;
        for i in 0..self.members.len() {
            self.members[i].row = at;
            at += self.reads_of(i).len();
        }
        for i in 0..self.members.len() {
            if self.members[i].ends.is_some() {
                self.members[i].ends = Some(at);
                at += 2 + self.waits_for(i);
            }
        }
        self.n = at - self.first;
    }

    /// What the model reads where it names an effect. `shapes` holds the expressions of those
    /// it reads through a density, in the model's own effects, the κs after the etas.
    pub(crate) fn reads(
        &self, eta_names: &[String], kappa_names: &[String], shapes: &HashMap<usize, E>,
    ) -> HashMap<String, E> {
        let bin = |l: E, op: BinOp, r: E| E::BinOp(Box::new(l), op, Box::new(r));
        let sum = |terms: Vec<E>| terms.into_iter().reduce(|a, b| bin(a, BinOp::Add, b));
        let mut z: Vec<E> = Vec::new();
        for (i, m) in self.members.iter().enumerate() {
            let x = E::Eta(m.slot);
            let Some(t) = m.ends else {
                z.push(x);
                continue;
            };
            let weigh = |j: usize| bin(E::Theta(t + 2 + j), BinOp::Mul, z[j].clone());
            // The shift as one operand: the kernel leaves an end at infinity alone.
            let shift = sum((0..self.waits_for(i)).map(weigh).collect());
            let kind = ShapeKind::Interval { given: shift.is_some() };
            let list = [Some(E::Theta(t)), Some(E::Theta(t + 1)), shift];
            let list = list.into_iter().flatten().rev();
            let list = list.reduce(|rest, first| bin(first, BinOp::Args, rest)).expect("ends");
            z.push(bin(x, BinOp::Shape(kind, ShapeOut::Value), list));
        }
        let read = |slot: usize| match self.members.iter().position(|m| m.slot == slot) {
            None => E::Eta(slot),
            Some(i) if i < self.raw => E::Eta(slot),
            Some(i) => {
                let term = |(k, j): (usize, usize)| {
                    bin(E::Theta(self.members[i].row + k), BinOp::Mul, z[j].clone())
                };
                sum(self.reads_of(i).into_iter().enumerate().map(term).collect()).expect("a score")
            }
        };
        // The model's effect `k` in occasion `g`, its density's expression over the same.
        let in_occasion =
            |k: usize, g: usize| read(k + if k < self.n_eta { 0 } else { g * self.n_kappa });
        let read = |k: usize, g: usize| match shapes.get(&k) {
            Some(shape) => with_effects(shape, &|k| in_occasion(k, g)),
            None => in_occasion(k, g),
        };
        let etas = eta_names[..self.n_eta].iter().enumerate();
        let mut out: HashMap<String, E> = etas.map(|(k, n)| (n.clone(), read(k, 0))).collect();
        for (k, name) in kappa_names.iter().enumerate().filter(|_| self.occasions > 0) {
            // A record outside every occasion runs under κ = 0.
            let by_occasion = (0..self.occasions).rev().fold(E::Literal(0.0), |other, g| {
                let here = E::Covariate(OCCASION.to_string());
                let here = Condition::Compare(here, CmpOp::Eq, E::Literal((g + 1) as f64));
                let own = read(self.n_eta + k, g);
                E::Conditional(Box::new(here), Box::new(own), Box::new(other))
            });
            out.insert(name.clone(), by_occasion);
        }
        out
    }

    /// The prior's factor beside the standard normal ([`ln_mass_given`]), where an interval
    /// waits for a score.
    pub(crate) fn density(&self) -> Option<EtaDensity> {
        let cut = |i: &usize| self.members[*i].ends.is_some();
        let waiting = (0..self.members.len()).filter(cut).any(|i| self.waits_for(i) > 0);
        let start = self.members.iter().find_map(|m| m.ends);
        start.filter(|_| waiting).map(|start| EtaDensity {
            kind: DensityKind::Interval,
            etas: self.members[..self.between].iter().map(|m| m.slot).collect(),
            shape_thetas: (start..self.first + self.n).collect(),
            trunc: None,
            // Which of them are cut to an interval.
            margins: (0..self.between)
                .map(|i| if cut(&i) { DensityKind::Interval } else { DensityKind::Normal })
                .collect(),
            log_anchors: vec![None; self.between],
            family: None,
        })
    }
}

/// `e` with every random effect replaced by `read`'s expression for it.
fn with_effects(e: &E, read: &dyn Fn(usize) -> E) -> E {
    let of = |e: &E| Box::new(with_effects(e, read));
    match e {
        E::Eta(k) => read(*k),
        E::BinOp(l, op, r) => E::BinOp(of(l), *op, of(r)),
        E::UnaryFn(f, x) => E::UnaryFn(f.clone(), of(x)),
        // The rest of a density's expression: a θ, a number, or the variance of a class.
        other => other.clone(),
    }
}

/// The covariate a twin with occasions reads its κ by: the occasion's place among the subject's,
/// from 1.
const OCCASION: &str = "__ferx_occasion";

/// The twin a parse is asked for (`to_scores`).
#[derive(Debug, Clone, Default)]
pub struct JumpTwin {
    /// The random effects that move a jump, the κs after the etas.
    pub effects: Vec<usize>,
    /// The etas that the engine reads by their slot.
    pub raw: Vec<usize>,
    pub occasions: usize,
}

/// What the parser holds of the random effects, for [`to_scores`] to rewrite.
pub(crate) struct Declared<'a> {
    pub(crate) thetas: &'a mut Vec<ThetaSpec>,
    pub(crate) omegas: &'a mut Vec<OmegaSpec>,
    pub(crate) blocks: &'a mut Vec<BlockOmegaSpec>,
    pub(crate) kappas: &'a mut ParsedKappas,
    pub(crate) eta_names: &'a mut Vec<String>,
}

/// Rewrites the declarations into the twin's: with occasions each κ becomes one effect per
/// occasion, the effects that move a jump and those a block joins them to are standard normal,
/// but for the raw ones, and `M` and the intervals' ends are θs.
pub(crate) fn to_scores(d: Declared<'_>, asked: &JumpTwin) -> Layout {
    let JumpTwin { effects, raw, occasions } = asked;
    let occasions = *occasions;
    let (n_eta, n_kappa) = (d.eta_names.len(), d.kappas.names_ordered.len());
    let own = |name: &str, g: usize| format!("{name}@{}", g + 1);
    for g in 0..occasions {
        d.omegas.extend(d.kappas.diagonal.iter().map(|k| OmegaSpec {
            name: own(&k.name, g),
            variance: k.variance,
            fixed: k.fixed,
            init_as_sd: false,
        }));
        d.blocks.extend(d.kappas.block.iter().map(|b| BlockOmegaSpec {
            names: b.names.iter().map(|n| own(n, g)).collect(),
            lower_triangle: b.lower_triangle.clone(),
            fixed: b.fixed,
        }));
        d.eta_names.extend(d.kappas.names_ordered.iter().map(|n| own(n, g)));
    }
    if occasions > 0 {
        d.kappas.clear();
    }
    let names = &d.eta_names[..];
    // The slots a block joins to `k`, and `k`.
    let joined = |k: usize| -> Vec<usize> {
        let block = d.blocks.iter().find(|b| b.names.contains(&names[k]));
        let with = |i: &usize| *i == k || block.is_some_and(|b| b.names.contains(&names[*i]));
        (0..names.len()).filter(with).collect()
    };
    let mut members: Vec<Member> = Vec::new();
    let mut enter = |cut: Vec<usize>, occasion: Option<usize>| {
        let beside: Vec<usize> = cut.iter().flat_map(|&k| joined(k)).collect();
        let first = members.len();
        let first_raw = beside.iter().copied().filter(|k| raw.contains(k)).map(|k| (k, None));
        let cut = cut.iter().map(|&k| (k, Some(0)));
        for (slot, ends) in first_raw.chain(cut).chain(beside.iter().map(|&k| (k, None))) {
            if members[first..].iter().all(|m| m.slot != slot) {
                members.push(Member { slot, occasion, ends, row: 0 });
            }
        }
    };
    enter(effects.iter().copied().filter(|&k| k < n_eta).collect(), None);
    let kappas: Vec<usize> = effects.iter().filter_map(|&k| k.checked_sub(n_eta)).collect();
    for g in 0..occasions {
        enter(kappas.iter().map(|k| n_eta + g * n_kappa + k).collect(), Some(g));
    }
    let between = members.iter().filter(|m| m.occasion.is_none()).count();
    let taken = |name: &String| members.iter().any(|m| names[m.slot] == *name);
    for b in d.blocks.iter_mut().filter(|b| b.names.iter().any(taken)) {
        for (i, j) in (0..b.names.len()).flat_map(|i| (0..=i).map(move |j| (i, j))) {
            b.lower_triangle[i * (i + 1) / 2 + j] = f64::from(u8::from(i == j));
        }
        b.fixed = true;
    }
    for o in d.omegas.iter_mut().filter(|o| taken(&o.name)) {
        (o.variance, o.fixed) = (1.0, true);
    }
    let first = d.thetas.len();
    let raw = members.iter().filter(|m| raw.contains(&m.slot)).count();
    let mut layout = Layout { members, raw, between, first, n: 0, n_eta, n_kappa, occasions };
    layout.number();
    let mut init = vec![0.0; layout.n];
    for (i, m) in layout.members.iter().enumerate() {
        let diagonal = layout.reads_of(i).iter().position(|&j| j == i).expect("its own score");
        init[m.row + diagonal - first] = 1.0;
        if let Some(t) = m.ends {
            init[t - first..t - first + 2].copy_from_slice(&[-REACH, REACH]);
        }
    }
    d.thetas.extend(init.into_iter().enumerate().map(|(t, init)| ThetaSpec {
        name: format!("JUMP({t})"),
        init,
        // Set per subject and never searched: only wide enough for any value.
        lower: -1e15,
        upper: 1e15,
        fixed: false,
    }));
    layout
}

/// The outcome of a switch without a value.
const NOWHERE: i64 = i64::MIN;

/// A value whose sign, or whose integer part, decides a branch.
#[derive(Debug, Clone, Copy)]
struct Switch {
    slot: usize,
    integer: bool,
}

/// The program that computes every switch's argument from θ, η and the data.
#[derive(Debug, Clone)]
pub struct Switches {
    program: IndivParamProgram,
    /// The etas among its effects; the κs follow.
    n_eta: usize,
    switches: Vec<Switch>,
    /// What the value in each of the program's slots reads: the model's parameters, then the
    /// switches' arguments.
    reads: Vec<Reads>,
    /// The slots of the lag times.
    lags: Vec<usize>,
    /// A switch whose places the walk cannot give.
    pub unsettled: Option<&'static str>,
}

/// The random effects and θs that a value depends on, whatever branches are taken.
#[derive(Debug, Clone, Default)]
pub(crate) struct Reads {
    effects: BTreeSet<usize>,
    thetas: BTreeSet<usize>,
    names: BTreeSet<String>,
    /// Whether it has a step of its own, and whether it reads the clock.
    steps: bool,
    time: bool,
}

impl Reads {
    fn add(&mut self, e: &E) {
        visit_expr_nodes(e, &mut |n| match n {
            E::Eta(k) => self.effects.extend([*k]),
            E::Theta(k) => self.thetas.extend([*k]),
            E::Variable(v) => self.names.extend([v.clone()]),
            E::Time => self.time = true,
            _ => {
                let mut own = Vec::new();
                operands(n, &mut own);
                self.steps |= !own.is_empty();
            }
        });
    }

    fn join(&mut self, other: &Reads) {
        self.effects.extend(&other.effects);
        self.thetas.extend(&other.thetas);
        self.names.extend(other.names.iter().cloned());
        self.steps |= other.steps;
        self.time |= other.time;
    }
}

/// What every assigned name reads by itself, under the conditions it is assigned in.
fn table(stmts: &[Statement], under: &Reads, out: &mut HashMap<String, Reads>) {
    for s in stmts {
        match s {
            Statement::Assign(name, e) => {
                let own = out.entry(name.clone()).or_default();
                own.join(under);
                own.add(e);
            }
            Statement::If { branches, else_body } => {
                let mut under = under.clone();
                under.steps = true;
                for (c, _) in branches {
                    for_each_condition_operand(c, &mut |e| under.add(e));
                }
                for body in branches.iter().map(|b| &b.1).chain(else_body) {
                    table(body, &under, out);
                }
            }
            _ => {}
        }
    }
}

/// All that `name` reads, through every name of `table`; `names` are then those on the way.
fn closure(name: &str, table: &HashMap<String, Reads>) -> Reads {
    let mut out = Reads::default();
    out.names.insert(name.to_string());
    let mut done = BTreeSet::new();
    while let Some(next) = out.names.iter().find(|n| !done.contains(*n)).cloned() {
        if let Some(own) = table.get(&next) {
            out.join(own);
        }
        done.insert(next);
    }
    out
}

/// What [`with_switches`] makes of a model.
pub(crate) struct Walk {
    pub(crate) stmts: Vec<Statement>,
    /// The names of the switches' arguments, and which are cut at integers.
    pub(crate) found: Vec<(String, bool)>,
    pub(crate) unsettled: Option<&'static str>,
}

/// The least and greatest arguments of nested `min` and `max`, which the parser writes as
/// conditions.
fn leaves<'e>(e: &'e E, out: &mut Vec<&'e E>) {
    match e {
        E::Conditional(_, a, b) if bends(e) => {
            leaves(a, out);
            leaves(b, out);
        }
        _ => out.push(e),
    }
}

/// Whether both arms of the conditional `e` agree where its comparison changes: a `min`, a
/// `max` or a `clamp`.
fn bends(e: &E) -> bool {
    let E::Conditional(c, a, b) = e else { return false };
    let Condition::Compare(l, _, r) = &**c else { return false };
    let same = |x: &E, y: &E| format!("{x:?}") == format!("{y:?}");
    let mut rest = Vec::new();
    leaves(b, &mut rest);
    let holds = |x: &E| rest.iter().any(|y| same(x, y));
    (same(a, l) && holds(r)) || (same(a, r) && holds(l))
}

/// The arguments of the switches at the node `e` itself, and which are cut at integers.
fn operands(e: &E, out: &mut Vec<(E, bool)>) {
    let sub = |a: &E, b: E| E::BinOp(Box::new(a.clone()), BinOp::Sub, Box::new(b));
    match e {
        E::Conditional(c, _, _) if !bends(e) => comparisons(c, out),
        E::UnaryFn(f, a) if f == "floor" || f == "ceil" => out.push(((**a).clone(), true)),
        E::UnaryFn(f, a) if f == "round" => out.push((sub(a, E::Literal(0.5)), true)),
        E::BinOp(a, BinOp::Mod, b) => out.push((E::BinOp(a.clone(), BinOp::Div, b.clone()), true)),
        _ => {}
    }
}

fn comparisons(c: &Condition, out: &mut Vec<(E, bool)>) {
    match c {
        Condition::Compare(l, _, r) => {
            out.push((E::BinOp(Box::new(l.clone()), BinOp::Sub, Box::new(r.clone())), false))
        }
        Condition::And(a, b) | Condition::Or(a, b) => {
            comparisons(a, out);
            comparisons(b, out);
        }
        Condition::Not(a) => comparisons(a, out),
        Condition::Present(_) => {}
    }
}

/// `stmts` with every switch's argument assigned to a name of its own before the statement that
/// branches on it, and after them those of `odes`, of the initial states `inits` and of
/// `readouts`.
///
/// A condition of the right-hand side that reads a state or the clock moves the time at which
/// the derivative changes, and the state, its integral, only bends: it is left out, with what
/// is assigned under it. One of an initial state or a readout jumps, and is unsettled;
/// a readout names the `states` as it does a covariate.
pub(crate) fn with_switches(
    stmts: &[Statement], odes: &[Statement], inits: &[E], readouts: &[E], states: &[String],
) -> Walk {
    let mut found: Vec<(String, bool)> = Vec::new();
    let mut assign = |e: E, integer: bool| {
        let name = format!("__ferx_switch_{}", found.len());
        found.push((name.clone(), integer));
        Statement::Assign(name, e)
    };
    // The switches of an arm count whether or not it is taken: each arm is run for them ahead of
    // the `if`, and what it assigned put back.
    fn walk(stmts: &[Statement], assign: &mut dyn FnMut(E, bool) -> Statement) -> Vec<Statement> {
        let mut out = Vec::new();
        for s in stmts {
            let mut args = Vec::new();
            if let Statement::If { branches, else_body } = s {
                for (c, _) in branches {
                    comparisons(c, &mut args);
                    for_each_condition_operand(c, &mut |e| {
                        visit_expr_nodes(e, &mut |n| operands(n, &mut args))
                    });
                }
                for body in branches.iter().map(|b| &b.1).chain(else_body) {
                    let inner = walk(body, assign);
                    if inner.len() == body.len() {
                        continue;
                    }
                    let copy = |to: &str, from: &str, v: &String| {
                        let name = |p: &str| format!("{p}{v}");
                        Statement::Assign(name(to), E::Variable(name(from)))
                    };
                    let kept = format!("__ferx_kept_{}_", out.len());
                    let names = assigned_vars_in_order(body);
                    out.extend(names.iter().map(|v| copy(&kept, "", v)));
                    out.extend(inner);
                    out.extend(names.iter().map(|v| copy("", &kept, v)));
                }
            } else {
                visit_stmt_nodes(std::slice::from_ref(s), &mut |n| operands(n, &mut args));
            }
            out.extend(args.into_iter().map(|(e, integer)| assign(e, integer)));
            out.push(s.clone());
        }
        out
    }
    /// `stmts` without what assigns or reads a name that `out` holds, and without derivatives.
    fn without(stmts: Vec<Statement>, out: &dyn Fn(&str) -> bool) -> Vec<Statement> {
        let clean = |s: Statement| match s {
            Statement::Assign(name, e) => (!out(&name)).then_some(Statement::Assign(name, e)),
            Statement::If { branches, else_body } => {
                let mut read = Reads::default();
                for (c, _) in &branches {
                    for_each_condition_operand(c, &mut |e| read.add(e));
                }
                (!read.time && !read.names.iter().any(|n| out(n))).then(|| Statement::If {
                    branches: branches.into_iter().map(|(c, b)| (c, without(b, out))).collect(),
                    else_body: else_body.map(|b| without(b, out)),
                })
            }
            _ => None,
        };
        stmts.into_iter().filter_map(clean).collect()
    }
    let mut out = walk(stmts, &mut assign);
    let model = assigned_vars_in_order(&out);
    let ode = walk(odes, &mut assign);
    let mut last = |exprs: &[E]| {
        let mut args = Vec::new();
        for e in exprs {
            visit_expr_nodes(e, &mut |n| operands(n, &mut args));
        }
        args.into_iter().map(|(e, integer)| assign(e, integer)).collect::<Vec<_>>()
    };
    let (inits, readouts) = (last(inits), last(readouts));
    let mut unsettled = None;
    let mut own = HashMap::new();
    table(&ode, &Reads::default(), &mut own);
    // Outside what the program computes: a state, and in the right-hand side the clock.
    let known = |n: &String| own.contains_key(n) || model.contains(n);
    let moving = |n: &str| {
        let all = closure(n, &own);
        all.time || !all.names.iter().all(known)
    };
    let mut out_of_reach: Vec<String> = own.keys().filter(|n| moving(n)).cloned().collect();
    for n in &out_of_reach {
        // A step of a state's own under the switch: the switch can flip as a whole.
        let through = closure(n, &own).names;
        let step = |v: &String| v != n && own.get(v).is_some_and(|r| r.steps) && moving(v);
        if n.starts_with("__ferx_switch_") && (own[n].steps || through.iter().any(step)) {
            unsettled = Some("a condition in [odes] reads a value that steps with a state");
        }
    }
    if own.keys().any(|n| model.contains(n)) {
        unsettled = Some("[odes] assigns an individual parameter again");
    }
    out.extend(without(ode, &|n| out_of_reach.iter().any(|o| o == n)));
    for s in inits.into_iter().chain(readouts) {
        let Statement::Assign(name, e) = &s else { continue };
        let mut read = Reads::default();
        read.add(e);
        let mut state = false;
        visit_expr_nodes(e, &mut |n| {
            state |= matches!(n, E::Covariate(c) if states.contains(c));
        });
        if !state && read.names.iter().all(|n| model.contains(n)) {
            out.push(s);
        } else {
            unsettled = Some("a condition or a step function of a readout reads a model state");
            out_of_reach.push(name.clone());
        }
    }
    found.retain(|(n, _)| !out_of_reach.contains(n));
    Walk { stmts: out, found, unsettled }
}

impl Switches {
    /// `params`: the program's first names, the model's own parameters, and which are lag times.
    pub(crate) fn new(
        program: IndivParamProgram, n_eta: usize, walk: &Walk, params: &[(String, bool)],
    ) -> Self {
        let mut own = HashMap::new();
        table(&walk.stmts, &Reads::default(), &mut own);
        let names = params.iter().map(|p| &p.0).chain(walk.found.iter().map(|f| &f.0));
        let slot = |(i, &(_, integer)): (usize, &(String, bool))| Switch {
            slot: params.len() + i,
            integer,
        };
        Switches {
            program,
            n_eta,
            switches: walk.found.iter().enumerate().map(slot).collect(),
            reads: names.map(|n| closure(n, &own)).collect(),
            lags: (0..params.len()).filter(|&i| params[i].1).collect(),
            unsettled: walk.unsettled,
        }
    }

    /// The random effects that a switch or a lag time reads, the κs after the etas.
    pub(crate) fn effects(&self) -> Vec<usize> {
        let slots = self.switches.iter().map(|s| s.slot).chain(self.lags.iter().copied());
        let all: BTreeSet<usize> = slots.flat_map(|s| self.reads[s].effects.clone()).collect();
        all.into_iter().collect()
    }

    /// The slopes of the values behind the outcomes at `eta` along `direction`; 0 for an
    /// arrival's.
    fn along(&self, looks: &[Look<'_>], theta: &[f64], eta: &[f64], direction: &[f64]) -> Vec<f64> {
        let theta: Vec<_> = theta.iter().map(|&v| DualT::<1, f64> { v, g: [0.0] }).collect();
        let eta: Vec<_> = eta.iter().zip(direction).map(|(&v, &d)| DualT { v, g: [d] }).collect();
        let of = |l: &Look<'_>| {
            let slope = |(v, d): (DualT<1, f64>, &Decides)| match d {
                Decides::Arrival(_) => 0.0,
                _ => v.g[0],
            };
            self.values(l, &theta, &eta).into_iter().zip(&l.decides).map(slope).collect::<Vec<_>>()
        };
        looks.iter().flat_map(of).collect()
    }

    /// The program's values of `look` at the effects `b`, the etas and then each occasion's κ,
    /// or the etas alone where no κ moves a switch.
    fn values<T: VmNum>(&self, look: &Look<'_>, theta: &[T], b: &[T]) -> Vec<T> {
        let _time = ModelTimeGuard::enter_if(self.program.reads_time_builtin(), look.time);
        let mut eta = b[..self.n_eta].to_vec();
        let n_kappa = self.program.n_eta_axis() - self.n_eta;
        match look.occasion {
            Some(g) if b.len() > self.n_eta => {
                eta.extend_from_slice(&b[self.n_eta + g * n_kappa..][..n_kappa]);
            }
            _ => eta.resize(self.program.n_eta_axis(), T::from_f64(0.0)),
        }
        self.program.eval_var_slots_g(theta, &eta, look.covariates, &look.slots)
    }

    /// The look that outcome `k` belongs to, and its place there.
    fn look_of<'l, 'a>(looks: &'l [Look<'a>], k: usize) -> (&'l Look<'a>, usize) {
        let mut at = k;
        let look = looks.iter().find(|l| {
            let here = at < l.slots.len();
            at -= if here { 0 } else { l.slots.len() };
            here
        });
        (look.expect("an outcome belongs to a look"), at)
    }

    /// How far the value behind outcome `k` is beyond the place where the outcome goes from
    /// `from` to `to`, its neighbour.
    fn beyond(
        &self, looks: &[Look<'_>], subject: &Subject, (k, from, to): (usize, i64, i64),
        theta: &[f64], eta: &[f64],
    ) -> f64 {
        let (look, at) = Self::look_of(looks, k);
        let v = self.values(look, theta, eta)[at];
        v - match look.decides[at] {
            Decides::Sign => 0.0,
            Decides::Integer => from.max(to) as f64,
            Decides::Arrival(dose) => {
                // The records after the arrival: the earliest of the larger count is passed.
                let mut times = subject.obs_times.clone();
                times.sort_unstable_by(f64::total_cmp);
                times[times.len() - from.max(to) as usize] - dose
            }
        }
    }

    /// The gradient in `[θ, b]` of the value behind outcome `k`.
    fn slope(&self, looks: &[Look<'_>], k: usize, theta: &[f64], eta: &[f64]) -> Vec<f64> {
        let (look, at) = Self::look_of(looks, k);
        let x: Vec<f64> = theta.iter().chain(eta).copied().collect();
        let of = |p: usize| {
            let g = |i: usize| [f64::from(u8::from(i == p))];
            let x: Vec<_> = x.iter().enumerate().map(|(i, &v)| DualT { v, g: g(i) }).collect();
            self.values::<DualT<1, f64>>(look, &x[..theta.len()], &x[theta.len()..])[at].g[0]
        };
        (0..x.len()).map(of).collect()
    }

    /// The outcome of every switch at the effects `eta`, `near` for those that an effect can
    /// throw any number of times.
    fn outcomes(
        &self, looks: &[Look<'_>], subject: &Subject, theta: &[f64], eta: &[f64], near: &[f64],
    ) -> Vec<i64> {
        let outcome = |v: f64, d: Decides| match d {
            _ if v.is_nan() => NOWHERE,
            Decides::Sign => v.partial_cmp(&0.0).map_or(NOWHERE, |o| o as i64),
            Decides::Integer => v.floor() as i64,
            Decides::Arrival(at) => {
                subject.obs_times.iter().filter(|&&t| at + v <= t).count() as i64
            }
        };
        let of = |l: &Look<'_>| {
            let far = self.values(l, theta, eta);
            let near = if near == eta { far.clone() } else { self.values(l, theta, near) };
            let at = |(k, &d): (usize, &Decides)| match d {
                Decides::Arrival(_) => outcome(far[k], d),
                _ => outcome(near[k], d),
            };
            l.decides.iter().enumerate().map(at).collect::<Vec<_>>()
        };
        looks.iter().flat_map(of).collect()
    }

    /// The free θs that move a jump of `subject`'s likelihood which no random effect moves: it
    /// is a step function of them.
    pub fn steps_in_theta(
        &self, model: &CompiledModel, subject: &Subject, params: &ModelParameters,
    ) -> Vec<usize> {
        let looks = self.looks(model, subject);
        let n = params.theta.len();
        let n_kappa = self.program.n_eta_axis() - self.n_eta;
        let eta = vec![0.0; self.n_eta + n_kappa * kappa_group_count(model, subject)];
        let mut out = Vec::new();
        for k in 0..looks.iter().map(|l| l.slots.len()).sum() {
            let (look, at) = Self::look_of(&looks, k);
            let read = &self.reads[look.slots[at]];
            if read.effects.is_empty() {
                let slope = self.slope(&looks, k, &params.theta, &eta);
                let free = |k: &usize| *k < n && slope[*k] != 0.0 && !params.theta_fixed[*k];
                out.extend(read.thetas.iter().copied().filter(free));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The places of θ `j` within its bounds where a jump of `subject`'s likelihood that no
    /// random effect moves happens, each by its two sides.
    pub fn theta_places(
        &self, model: &CompiledModel, subject: &Subject, params: &ModelParameters, j: usize,
    ) -> Vec<(f64, f64)> {
        let looks = self.looks(model, subject);
        let slots = looks.iter().flat_map(|l| &l.slots);
        let own: Vec<bool> = slots
            .map(|&s| self.reads[s].effects.is_empty() && self.reads[s].thetas.contains(&j))
            .collect();
        let n_kappa = self.program.n_eta_axis() - self.n_eta;
        let eta = vec![0.0; self.n_eta + n_kappa * kappa_group_count(model, subject)];
        let log = params.theta_lower[j] > 0.0;
        let to = |s: f64| if log { s.pexp() } else { s };
        let theta = |s: f64| {
            let mut theta = params.theta.clone();
            theta[j] = to(s);
            theta
        };
        let at = |s: f64| {
            let all = self.outcomes(&looks, subject, &theta(s), &eta, &eta);
            all.iter().zip(&own).map(|(v, own)| if *own { *v } else { 0 }).collect::<Vec<_>>()
        };
        let beyond = |change: (usize, i64, i64), s: f64| {
            self.beyond(&looks, subject, change, &theta(s), &eta)
        };
        let ends = [params.theta_lower[j], params.theta_upper[j]];
        let [lo, hi] = ends.map(|v| if log { v.pln() } else { v });
        let grid = (0..=32).map(|i| lo + (hi - lo) * f64::from(i) / 32.0);
        let seen: Vec<(f64, Vec<i64>)> = grid.map(|s| (s, at(s))).collect();
        let mut places = Vec::new();
        for w in seen.windows(2) {
            let (a, b) = ((w[0].0, &w[0].1[..]), (w[1].0, &w[1].1[..]));
            split(&at, &beyond, f64::EPSILON * (hi - lo), a, b, &mut places);
        }
        places.iter().map(|p| (to(p.a), to(p.b))).collect()
    }

    /// Per entry of the stacked effects `[η, κ₁..κ_K]`, whether a switch or an arrival of
    /// `subject` reads it. It says nothing of what the walk did not settle.
    pub fn axes(&self, model: &CompiledModel, subject: &Subject) -> Vec<bool> {
        let n_kappa = self.program.n_eta_axis() - self.n_eta;
        let mut out = vec![false; self.n_eta + n_kappa * kappa_group_count(model, subject)];
        for look in self.looks(model, subject) {
            for &k in look.slots.iter().flat_map(|&s| &self.reads[s].effects) {
                match look.occasion {
                    _ if k < self.n_eta => out[k] = true,
                    Some(g) => out[k + g * n_kappa] = true,
                    None => {}
                }
            }
        }
        out
    }

    /// Whether some switch or arrival can make `subject`'s likelihood jump.
    pub fn concern(&self, model: &CompiledModel, subject: &Subject) -> bool {
        self.looks(model, subject).iter().any(|l| !l.slots.is_empty())
    }

    /// The runs of the switches' program that decide `subject`'s branches.
    fn looks<'a>(&self, model: &CompiledModel, subject: &'a Subject) -> Vec<Look<'a>> {
        let timed = self.program.reads_time_builtin();
        let look = |covariates, time, occasion| Look {
            covariates,
            time,
            occasion,
            slots: self.switches.iter().map(|s| s.slot).collect(),
            decides: (self.switches.iter())
                .map(|s| if s.integer { Decides::Integer } else { Decides::Sign })
                .collect(),
        };
        let labels = if model.n_kappa > 0 { iov_group_labels(subject) } else { Vec::new() };
        let place = |label: Option<&u32>| labels.iter().position(|l| Some(l) == label);
        let varies = timed || subject.has_tv_covariates();
        let mut looks: Vec<Look<'a>> = if varies {
            // Every record at which a parameter is evaluated; the doses follow.
            let (s, by) = (subject, |of: &'a [u32], j: usize| place(of.get(j)));
            let observed = (0..s.obs_times.len())
                .map(|j| look(s.obs_cov(j), s.param_time_obs(j), by(&s.occasions, j)));
            let others = (0..s.pk_only_times.len()).map(|j| {
                look(s.pk_only_cov(j), s.param_time_pk_only(j), by(&s.pk_only_occasions, j))
            });
            let resets = s.reset_times.iter().enumerate();
            let resets = resets
                .map(|(j, &t)| look(s.reset_cov(j), s.param_time_at(t), by(&s.reset_occasions, j)));
            observed.chain(others).chain(resets).collect()
        } else if labels.is_empty() {
            vec![look(&subject.covariates, 0.0, None)]
        } else {
            (0..labels.len()).map(|g| look(&subject.covariates, 0.0, Some(g))).collect()
        };
        let vars = model.indiv_param_partials.indiv_param_program.as_ref();
        let vars = vars.map_or(&[][..], |p| p.pk_var_slots());
        let map = model.active_dose_attr_map();
        for (j, d) in subject.doses.iter().enumerate() {
            let occasion = place(subject.dose_occasions.get(j));
            if varies || looks.iter().all(|l| l.occasion != occasion) {
                looks.push(look(subject.dose_cov(j), subject.param_time_at(d.time), occasion));
            }
            let lag = map.lag_slot_for_dose(d).filter(|_| arrival_jumps(model, d));
            if let Some(var) = lag.and_then(|s| vars.iter().find(|v| v.0 == s)) {
                let own = looks.iter_mut().rfind(|l| l.occasion == occasion).expect("just made");
                own.slots.push(var.1);
                own.decides.push(Decides::Arrival(d.time));
            }
        }
        looks
    }
}

/// Where the outcomes change on a line: its two sides, the first outcome that does, and what it
/// goes from and to.
#[derive(Debug, Clone, Copy)]
struct Place {
    a: f64,
    b: f64,
    k: usize,
    from: i64,
    to: i64,
}

/// The stretch of one compared quantity between two of its places.
#[derive(Debug, Clone, Copy)]
struct Stretch {
    lo: f64,
    hi: f64,
    /// Which outcome changes at each end; `None` for an end of the line.
    cuts: [Option<usize>; 2],
    /// Which stretch it is at any parameters: the changes at its ends. A place that comes into
    /// the range or leaves it renumbers the stretches, and does not rename them.
    id: u64,
}

/// The name of the stretch between the changes `lo` and `hi`: 52 bits, which an `f64` holds.
fn name_of(lo: Option<&Place>, hi: Option<&Place>, of_its_own: [f64; 2]) -> u64 {
    let ends = [lo.map(|p| (p.k, p.to)), hi.map(|p| (p.k, p.from))];
    let parts = ends.into_iter().flat_map(|e| match e {
        Some((k, outcome)) => [k as u64 + 1, outcome as u64],
        None => [0, 0],
    });
    let parts = parts.chain(of_its_own.map(f64::to_bits));
    // FNV-1a.
    let hash = parts.fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
        v.to_le_bytes().iter().fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
    });
    hash >> 12
}

/// The coordinates of a subject's effects: `b = M·z`, `M = D⁻ᵀL` with `L` the Cholesky factor of
/// `DᵀΩD`; the columns of `D` that belong to a compared quantity are its direction.
pub struct Coordinates {
    inverse: DMatrix<f64>,
    l: DMatrix<f64>,
    /// `L` per unit of the raw members, whose scores are themselves.
    by_raw: DMatrix<f64>,
    m: DMatrix<f64>,
    /// The stretches of the compared quantity of each score; one, the line, for a score of none.
    axes: Vec<Vec<Stretch>>,
    /// Whether several quantities are compared, one of them of an occasion.
    pub by_axis: bool,
}

/// One class of a subject: a stretch of each compared quantity.
pub struct Class {
    /// The stretch of each score.
    pub at: Vec<usize>,
    /// `ln P` of the stretches that wait for no score; the others' is in the twin's prior.
    pub ln_p: f64,
}

impl Class {
    /// The one class of a likelihood without a jump.
    pub fn whole() -> Self {
        Class { at: Vec::new(), ln_p: 0.0 }
    }
}

/// How a program's value decides: by its sign, by its integer part, or by which records a dose
/// given at this time has reached.
#[derive(Clone, Copy)]
enum Decides {
    Sign,
    Integer,
    Arrival(f64),
}

/// Whether the prediction jumps when a bolus of `d` arrives: some readout reads the compartment
/// it lands in, or some block a clock that the arrival restarts. Any other lag, and an infusion's,
/// only bends the prediction.
fn arrival_jumps(model: &CompiledModel, d: &DoseEvent) -> bool {
    if model.jump_sources.as_ref().is_none_or(|s| s.clock) {
        return true;
    }
    if d.rate > 0.0 || !matches!(d.rate_mode, RateMode::Fixed) {
        return false;
    }
    let k = d.cmt_1based() - 1;
    match (&model.ode_spec, &model.analytic_readout) {
        (Some(ode), _) => {
            model.has_non_gaussian() || ode.readout.reads_state(ode.readout_program.as_ref(), k)
        }
        (None, Some(r)) => r.readout.reads_state(r.program.as_ref(), k),
        (None, None) => match model.pk_model {
            PkModel::OneCptIv | PkModel::TwoCptIv | PkModel::ThreeCptIv => k == 0,
            PkModel::OneCptOral | PkModel::TwoCptOral | PkModel::ThreeCptOral => k == 1,
            _ => false,
        },
    }
}

/// One run of the program for a subject, and the values read off it.
struct Look<'a> {
    covariates: &'a HashMap<String, f64>,
    time: f64,
    /// Whose κ it runs under.
    occasion: Option<usize>,
    slots: Vec<usize>,
    decides: Vec<Decides>,
}

/// What a model whose likelihood can jump holds: its switches, the effects that move them, and
/// what the sum over their intervals needs, compiled when a stage first asks.
pub struct Jumps {
    pub switches: Switches,
    /// The effects that move a jump, the κs after the etas.
    pub(crate) effects: Vec<usize>,
    /// The model's text and what it was parsed with.
    source: (String, ParseBindings),
    twins: Mutex<Vec<(usize, Twin)>>,
}

type Twin = Result<Arc<JumpClasses>, String>;

impl std::fmt::Debug for Jumps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jumps").field("effects", &self.effects).finish_non_exhaustive()
    }
}

impl Jumps {
    pub(crate) fn new(switches: Switches, text: &str, bindings: &ParseBindings) -> Self {
        let source = (text.to_string(), bindings.clone());
        Jumps { effects: switches.effects(), switches, source, twins: Mutex::default() }
    }

    /// The classes for `population`, whose subjects set how many occasions the twin holds;
    /// `None` where no random effect moves a jump of theirs.
    pub fn classes(
        &self, model: &CompiledModel, population: &[Subject],
    ) -> Option<Result<Arc<JumpClasses>, String>> {
        if let Some(why) = self.switches.unsettled {
            return Some(Err(why.to_string()));
        }
        let concerned = || population.iter().any(|s| self.switches.concern(model, s));
        (!self.effects.is_empty() && concerned()).then_some(())?;
        let by_kappa = self.effects.iter().any(|&k| k >= model.n_eta);
        let occasions = population.iter().filter(|_| by_kappa).map(|s| kappa_group_count(model, s));
        let occasions = occasions.max().unwrap_or(0);
        let mut twins = self.twins.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, twin)) = twins.iter().find(|t| t.0 == occasions) {
            return Some(twin.clone());
        }
        let twin = self.compile(model, occasions).map(Arc::new);
        twins.push((occasions, twin.clone()));
        Some(twin)
    }

    /// Whether an effect that moves a jump has a density of its own.
    pub fn on_density(&self, model: &CompiledModel) -> bool {
        let etas = model.eta_densities.iter().map(|d| (d, 0));
        let mut all = etas.chain(model.kappa_densities.iter().map(|d| (d, model.n_eta)));
        all.any(|(d, off)| d.etas.iter().any(|k| self.effects.contains(&(off + k))))
    }

    /// Drop the twins: the model beside them has changed.
    pub(crate) fn forget(&mut self) {
        self.twins = Mutex::default();
    }

    fn compile(&self, model: &CompiledModel, occasions: usize) -> Result<JumpClasses, String> {
        let weighted = model.kappa_weights.iter().any(Option::is_some);
        let beside = [
            (model.has_nested_levels(), "a KAPPA moves the jump, in a model with nested levels"),
            (weighted, "a KAPPA moves the jump, in a model with a weighted KAPPA"),
        ];
        if let Some((_, why)) = beside.iter().find(|b| b.0 && occasions > 0) {
            return Err(why.to_string());
        }
        let frem = model.frem_config.iter().flat_map(|f| f.fremtype_to_indices.values());
        let mut raw: Vec<usize> = frem.map(|i| i.1).chain(model.residual_error_eta).collect();
        raw.sort_unstable();
        if self.effects.iter().any(|k| raw.contains(k)) {
            return Err(
                "the residual error or a FREM covariate reads the effect that moves it".into()
            );
        }
        let bindings = ParseBindings {
            jump_twin: Some(JumpTwin { effects: self.effects.clone(), raw, occasions }),
            ..self.source.1.clone()
        };
        let (mut twin, layout) = parse_jump_twin(&self.source.0, &bindings)?;
        let held = |k: usize| layout.members.iter().any(|m| m.slot == k);
        let mut own = twin.eta_densities.iter().filter(|d| d.kind != DensityKind::Interval);
        if own.any(|d| d.etas.iter().any(|&k| held(k))) || !twin.kappa_densities.is_empty() {
            return Err("a density joins one of its random effects to others".into());
        }
        if let (Some(own), Some(of)) = (twin.ode_spec.as_mut(), &model.ode_spec) {
            own.solver_opts = of.solver_opts.clone();
        }
        twin.gradient_method = model.gradient_method;
        Ok(JumpClasses { twin, layout, switches: self.switches.clone() })
    }
}

/// What a model needs for its classes.
#[derive(Debug)]
pub struct JumpClasses {
    pub twin: CompiledModel,
    layout: Layout,
    switches: Switches,
}

/// Why a likelihood is not summed over intervals: the places are not planes.
const SEVERAL: &str = "a jump moves with several random effects, and not with one sum of them";

impl JumpClasses {
    /// The twin's index of the model's θ `k`.
    fn theta(&self, k: usize) -> usize {
        k + if k < self.layout.first { 0 } else { self.layout.n }
    }

    fn members(&self) -> std::iter::Enumerate<std::slice::Iter<'_, Member>> {
        self.layout.members.iter().enumerate()
    }

    /// `subject` as the twin reads it, every record with its occasion's place; `None` where it
    /// reads the model's.
    pub fn subject(&self, subject: &Subject) -> Option<Subject> {
        (self.layout.occasions > 0).then_some(())?;
        let labels = iov_group_labels(subject);
        let mut own = subject.clone();
        let mark = |maps: &mut Vec<HashMap<String, f64>>, of: &[u32], n: usize| {
            maps.resize(n, subject.covariates.clone());
            for (j, map) in maps.iter_mut().enumerate() {
                let place = labels.iter().position(|l| Some(l) == of.get(j));
                map.insert(OCCASION.to_string(), place.map_or(0.0, |g| (g + 1) as f64));
            }
        };
        mark(&mut own.obs_covariates, &subject.occasions, subject.obs_times.len());
        mark(&mut own.dose_covariates, &subject.dose_occasions, subject.doses.len());
        mark(&mut own.pk_only_covariates, &subject.pk_only_occasions, subject.pk_only_times.len());
        mark(&mut own.reset_covariates, &subject.reset_occasions, subject.reset_times.len());
        own.covariates.insert(OCCASION.to_string(), 0.0);
        Some(own)
    }

    /// The parameters ([`ends`]) of member `i`'s interval in `class`.
    fn interval(&self, c: &Coordinates, class: &Class, i: usize) -> Vec<f64> {
        let (at, own) = (c.axes[i][class.at[i]], c.l[(i, i)]);
        let cut = c.axes[i].len() > 1;
        let ends = [at.lo, at.hi].map(|v| (v / own).clamp(-REACH, REACH));
        let weights =
            (0..self.layout.waits_for(i)).map(|j| if cut { c.by_raw[(i, j)] / own } else { 0.0 });
        ends.into_iter().chain(weights).collect()
    }

    /// The model's effects, the etas and then each occasion's κ, at the twin's `x` in `class`,
    /// and `∂b/∂x`.
    pub fn lift(
        &self, c: &Coordinates, class: &Class, x: &DVector<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let constant = |v: f64| DualT::<1, f64> { v, g: [0.0] };
        let (mut b, mut jac) = (x.clone(), DMatrix::identity(x.len(), x.len()));
        for (k, by) in self.members() {
            let mut z: Vec<DualT<1, f64>> = Vec::with_capacity(self.layout.members.len());
            for (i, m) in self.members() {
                let x = DualT { v: x[m.slot], g: [f64::from(u8::from(i == k))] };
                let score = m.ends.map(|_| {
                    let p: Vec<_> = self.interval(c, class, i).into_iter().map(constant).collect();
                    let [lo, hi] = ends(&p, &z[..self.layout.waits_for(i)]);
                    interval_score(&[x, lo, hi])
                });
                z.push(score.unwrap_or(x));
            }
            for (i, m) in self.members() {
                b[m.slot] = z.iter().enumerate().map(|(j, z)| c.m[(i, j)] * z.v).sum();
                jac[(m.slot, by.slot)] =
                    z.iter().enumerate().map(|(j, z)| c.m[(i, j)] * z.g[0]).sum();
            }
        }
        (b, jac)
    }

    /// `Ω` over the etas and each occasion's κ.
    fn stacked(
        &self, p: &ModelParameters, of: impl Fn(&OmegaMatrix) -> DMatrix<f64>,
    ) -> DMatrix<f64> {
        let between = of(&p.omega);
        match &p.omega_iov {
            Some(iov) if self.layout.occasions > 0 => {
                block_diag_stack(&between, &of(iov), self.layout.occasions)
            }
            _ => between,
        }
    }

    /// The twin's parameters, but for what [`Self::in_class`] sets.
    pub fn lower(&self, p: &ModelParameters) -> ModelParameters {
        let mut t = self.twin.default_params.clone();
        for k in 0..p.theta.len() {
            let i = self.theta(k);
            t.theta[i] = p.theta[k];
            t.theta_lower[i] = p.theta_lower[k];
            t.theta_upper[i] = p.theta_upper[k];
            t.theta_fixed[i] = p.theta_fixed[k];
        }
        t.mixture = None;
        t.sigma = p.sigma.clone();
        t.sigma_fixed.clone_from(&p.sigma_fixed);
        t.residual_correlations.clone_from(&p.residual_correlations);
        t.residual_correlation_fixed.clone_from(&p.residual_correlation_fixed);
        let mut omega = self.stacked(p, |m| m.matrix.clone());
        let mut free = self.stacked(p, |m| m.free_mask.map(|f| f64::from(u8::from(f))));
        for m in &self.layout.members[self.layout.raw..] {
            for k in 0..omega.nrows() {
                let own = f64::from(u8::from(k == m.slot));
                (omega[(m.slot, k)], omega[(k, m.slot)]) = (own, own);
                (free[(m.slot, k)], free[(k, m.slot)]) = (own, own);
            }
        }
        let diagonal = p.omega.diagonal && p.omega_iov.as_ref().is_none_or(|m| m.diagonal);
        let names = t.omega.eta_names.clone();
        t.omega =
            OmegaMatrix::from_matrix_with_mask(omega, names, diagonal, free.map(|f| f != 0.0));
        for k in 0..p.omega_fixed.len() {
            t.omega_fixed[k] = p.omega_fixed[k];
        }
        for (k, f) in t.omega_fixed[p.omega_fixed.len()..].iter_mut().enumerate() {
            *f = p.kappa_fixed[k % self.layout.n_kappa];
        }
        let own = &self.layout.members[self.layout.raw..];
        own.iter().for_each(|m| t.omega_fixed[m.slot] = true);
        if self.layout.occasions == 0 {
            t.omega_iov.clone_from(&p.omega_iov);
            t.kappa_fixed.clone_from(&p.kappa_fixed);
        }
        t
    }

    /// `lowered` in `class`.
    pub fn in_class(
        &self, lowered: &ModelParameters, c: &Coordinates, class: &Class,
    ) -> ModelParameters {
        let mut t = lowered.clone();
        for (i, m) in self.members() {
            for (k, j) in self.layout.reads_of(i).into_iter().enumerate() {
                t.theta[m.row + k] = c.m[(i, j)];
            }
            if let Some(at) = m.ends {
                let p = self.interval(c, class, i);
                t.theta[at..at + p.len()].copy_from_slice(&p);
            }
        }
        t
    }

    /// The members' effects `own` among all of the subject's, the others 0.
    fn among_all(&self, own: &[f64]) -> Vec<f64> {
        let mut all = vec![0.0; self.layout.n_eta + self.layout.occasions * self.layout.n_kappa];
        self.layout.members.iter().zip(own).for_each(|(m, &v)| all[m.slot] = v);
        all
    }

    /// The coordinates of `subject`'s effects at `params`, with every place on them; or why its
    /// likelihood cannot be summed over intervals.
    pub fn coordinates(
        &self, model: &CompiledModel, subject: &Subject, params: &ModelParameters,
    ) -> Result<Coordinates, String> {
        let members = &self.layout.members;
        let n = members.len();
        let theta = &params.theta;
        let looks = self.switches.looks(model, subject);
        let at = |eta: &[f64], near: &[f64]| {
            let (eta, near) = (self.among_all(eta), self.among_all(near));
            self.switches.outcomes(&looks, subject, theta, &eta, &near)
        };
        let all = self.stacked(params, |m| m.matrix.clone());
        let omega = DMatrix::from_fn(n, n, |i, j| all[(members[i].slot, members[j].slot)]);
        // By the look of 33 points out to `LOOK` sd. A dose passes each record once: its places
        // are found wherever they are, from the ends of the line.
        let line = |e: &DVector<f64>, sd: f64| {
            let grid = (0..=32).map(|i| (f64::from(i) / 16.0 - 1.0) * LOOK * sd);
            let grid: Vec<f64> =
                [-REACH * sd].into_iter().chain(grid).chain([REACH * sd]).collect();
            let on =
                |s: f64| at((e * s).as_slice(), (e * s.clamp(-LOOK * sd, LOOK * sd)).as_slice());
            let beyond = |change: (usize, i64, i64), s: f64| {
                let eta = self.among_all((e * s).as_slice());
                self.switches.beyond(&looks, subject, change, theta, &eta)
            };
            let mut seen: Vec<(f64, Vec<i64>)> = grid.iter().map(|&s| (s, on(s))).collect();
            // A density's quantile ends before 37 sd do: its last point is no place.
            seen.retain(|s| !s.1.contains(&NOWHERE));
            // A value that turns between two points can reach a place there and go back.
            if !self.switches.switches.is_empty() {
                let e = self.among_all(e.as_slice());
                let slopes = |s: f64| {
                    let eta: Vec<f64> = e.iter().map(|e| e * s).collect();
                    self.switches.along(&looks, theta, &eta, &e)
                };
                let near: Vec<(f64, Vec<f64>)> =
                    grid[1..grid.len() - 1].iter().map(|&s| (s, slopes(s))).collect();
                for w in near.windows(2) {
                    for k in (0..w[0].1.len()).filter(|&k| w[0].1[k] * w[1].1[k] < 0.0) {
                        let (mut a, mut b) = (w[0].0, w[1].0);
                        while b - a > 1e-9 * sd {
                            let c = 0.5 * (a + b);
                            *(if slopes(c)[k] * w[0].1[k] > 0.0 { &mut a } else { &mut b }) = c;
                        }
                        seen.push((a, on(a)));
                    }
                }
                seen.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            let mut places = Vec::new();
            for w in seen.windows(2) {
                let (a, b) = ((w[0].0, &w[0].1[..]), (w[1].0, &w[1].1[..]));
                split(&on, &beyond, f64::EPSILON * sd, a, b, &mut places);
            }
            if places.len() > MAX_PLACES {
                return Err(format!("a random effect moves more than {MAX_PLACES} jumps"));
            }
            // Two switches of one place, or a condition's equality on its way across: a stretch
            // this narrow holds nothing.
            places.dedup_by(|next, last| {
                let one = next.a - last.b < 1e-12 * sd;
                last.b = if one { next.b } else { last.b };
                one
            });
            Ok(places)
        };
        let unit = |i: usize| DVector::from_fn(n, |j, _| f64::from(u8::from(i == j)));
        // The directions of the compared quantities: a place's normal, where the axis of an
        // effect meets it. Those of an occasion's κ belong to it, the others lie between
        // subjects.
        let mut normals: Vec<(Option<usize>, DVector<f64>)> = Vec::new();
        // One effect alone has to reach the places of a sum.
        let together: f64 = (0..n).map(|i| omega[(i, i)].sqrt()).sum();
        for (o, m) in self.members().filter(|(_, m)| m.ends.is_some()) {
            for Place { a, k, .. } in line(&unit(o), together)? {
                let eta = self.among_all((unit(o) * a).as_slice());
                let slope = &self.switches.slope(&looks, k, theta, &eta)[theta.len()..];
                let normal =
                    DVector::from_fn(n, |i, _| slope.get(members[i].slot).copied().unwrap_or(0.0));
                let normal = &normal / normal[o];
                if !normal.iter().all(|v| v.is_finite()) {
                    return Err("a switch has no slope at its place".into());
                }
                let moves = |i: &usize| normal[*i] != 0.0;
                let mut in_occasions: Vec<usize> =
                    (0..n).filter(moves).filter_map(|i| members[i].occasion).collect();
                in_occasions.dedup();
                if in_occasions.len() > 1 {
                    return Err("a jump moves with the effects of several occasions".into());
                }
                let known = |(_, d): &(Option<usize>, DVector<f64>)| {
                    // Parallel: the same up to a factor.
                    (d * (d.dot(&normal) / d.norm_squared()) - &normal).amax()
                        < 1e-6 * normal.amax()
                };
                if !normals.iter().any(known) {
                    normals.push((in_occasions.first().copied().or(m.occasion), normal));
                }
            }
        }
        // `D`: per block of scores the normals that belong there, then the effects that
        // complete them.
        let mut d: Vec<DVector<f64>> = (0..self.layout.raw).map(unit).collect();
        let mut cut = vec![false; n];
        let mut start = 0;
        while start < n {
            let block = members[start].occasion;
            let end = start + members[start..].iter().take_while(|m| m.occasion == block).count();
            for (_, normal) in normals.iter().filter(|(b, _)| *b == block) {
                if d.len() == end || members[d.len()].ends.is_none() {
                    return Err(SEVERAL.into());
                }
                cut[d.len()] = true;
                d.push(normal.clone());
            }
            for i in (start..end).rev() {
                let with = DMatrix::from_columns(&[&d[..], &[unit(i)]].concat());
                if d.len() < end && with.svd(false, false).singular_values.min() > 1e-6 {
                    d.push(unit(i));
                }
            }
            if d.len() < end {
                return Err("the jumps' quantities are not independent of one another".into());
            }
            start = end;
        }
        let d = DMatrix::from_columns(&d);
        let Some(inverse) = d.clone().try_inverse() else {
            return Err("the jumps' quantities are not independent of one another".into());
        };
        let inverse = inverse.transpose();
        let Some(l) = (d.transpose() * omega * &d).cholesky() else {
            return Err("Omega is not positive definite".into());
        };
        let l = l.unpack();
        let mut axes = Vec::with_capacity(n);
        for o in 0..n {
            let whole =
                Stretch { lo: f64::NEG_INFINITY, hi: f64::INFINITY, cuts: [None; 2], id: 0 };
            if !cut[o] {
                axes.push(vec![whole]);
                continue;
            }
            let sd = l.row(o).norm();
            if (self.layout.waits_for(o)..o).any(|j| l[(o, j)].abs() > 1e-9 * sd) {
                return Err("two correlated KAPPAs of one occasion each move a jump".into());
            }
            let e = inverse.column(o).into_owned();
            let places = line(&e, sd)?;
            // A place is one of the sum alone: it stays when the other effects move.
            for &Place { a, b, k, .. } in &places {
                let near = 1e-6 * sd;
                let moved = (0..n).filter(|&j| j != o).flat_map(|j| {
                    let step = inverse.column(j) * l.row(j).norm();
                    [&e * a + &step, &e * a - step]
                });
                for eta in moved {
                    let side = |s: f64| {
                        let eta = &eta + &e * s;
                        at(eta.as_slice(), eta.as_slice())[k]
                    };
                    if side(-near) == side(b - a + near) {
                        return Err(SEVERAL.into());
                    }
                }
            }
            let ends = |i: usize| (i.checked_sub(1).map(|i| &places[i]), places.get(i));
            let mut out: Vec<Stretch> = (0..=places.len())
                .map(|i| {
                    let (lo, hi) = ends(i);
                    Stretch {
                        lo: lo.map_or(whole.lo, |p| p.b),
                        hi: hi.map_or(whole.hi, |p| p.a),
                        cuts: [lo.map(|p| p.k), hi.map(|p| p.k)],
                        id: name_of(lo, hi, [0.0; 2]),
                    }
                })
                .collect();
            // A value that turns passes one place several times: such stretches are known by
            // where they are, and not again at other parameters.
            let names: Vec<u64> = out.iter().map(|s| s.id).collect();
            for (i, s) in out.iter_mut().enumerate() {
                if names.iter().filter(|n| **n == s.id).count() > 1 {
                    let (lo, hi) = ends(i);
                    s.id = name_of(lo, hi, [s.lo, s.hi]);
                }
            }
            axes.push(out);
        }
        let by_axis =
            cut.iter().filter(|c| **c).count() > 1 && cut[self.layout.between..].contains(&true);
        let classes: f64 = axes.iter().map(|a: &Vec<Stretch>| a.len() as f64).product();
        if !by_axis && classes > MAX_PLACES as f64 {
            return Err(format!(
                "its jumps cut the random effects into more than {MAX_PLACES} parts"
            ));
        }
        let scale = self.scale(&l).try_inverse().expect("a Cholesky factor");
        let by_raw = &l * scale;
        Ok(Coordinates { axes, m: &inverse * &by_raw, by_raw, l, inverse, by_axis })
    }

    /// What takes the raw members from standard normals to their own scale, from the Cholesky
    /// factor `l` or a change of it.
    fn scale(&self, l: &DMatrix<f64>) -> DMatrix<f64> {
        let (n, raw) = (l.nrows(), self.layout.raw);
        let mut out = DMatrix::identity(n, n);
        out.view_mut((0, 0), (raw, raw)).copy_from(&l.view((0, 0), (raw, raw)));
        out
    }

    /// Whether every switch decides at draws of the prior as in the class each lies in: the check
    /// on what the search along the effects did not see. `draws` are places in one sequence, so
    /// that the subjects of a population look at different ones.
    pub fn settled(
        &self, model: &CompiledModel, subject: &Subject, params: &ModelParameters, c: &Coordinates,
        draws: std::ops::Range<usize>,
    ) -> bool {
        let looks = self.switches.looks(model, subject);
        let at = |b: DVector<f64>| {
            let eta = self.among_all(b.as_slice());
            self.switches.outcomes(&looks, subject, &params.theta, &eta, &eta)
        };
        let n = c.axes.len();
        // The additive sequence of the root of `x^{n+1} = x + 1`.
        let root = (0..64).fold(2.0_f64, |x, _| (1.0 + x).ppowf(1.0 / (n as f64 + 1.0)));
        let step: Vec<f64> = (0..n).map(|j| root.powi(-(j as i32) - 1)).collect();
        let whole = |o: usize| c.l.row(o).norm();
        let middle = |o: usize, a: &Stretch| match (a.lo.is_finite(), a.hi.is_finite()) {
            (true, true) => 0.5 * (a.lo + a.hi),
            (true, false) => a.lo + whole(o),
            (false, true) => a.hi - whole(o),
            (false, false) => 0.0,
        };
        let mut classes: HashMap<Vec<usize>, Vec<i64>> = HashMap::new();
        for i in draws {
            let u = |j: usize| (0.5 + (i + 1) as f64 * step[j]).fract().clamp(1e-12, 1.0 - 1e-12);
            let z = DVector::from_fn(n, |j, _| crate::stats::special::normal_inv_cdf(u(j)));
            let s = &c.l * z;
            let class: Vec<usize> =
                (0..n).map(|o| c.axes[o].iter().filter(|a| a.hi <= s[o]).count()).collect();
            let own = classes.entry(class).or_insert_with_key(|class| {
                at(&c.inverse * DVector::from_fn(n, |o, _| middle(o, &c.axes[o][class[o]])))
            });
            if at(&c.inverse * s) != *own {
                return false;
            }
        }
        true
    }

    /// The class of the stretches `at`.
    pub fn class(&self, c: &Coordinates, at: Vec<usize>) -> Class {
        let mut class = Class { at, ln_p: 0.0 };
        let free = |i: &usize| self.layout.waits_for(*i) == 0 && c.axes[*i].len() > 1;
        class.ln_p = (0..c.axes.len())
            .filter(free)
            .map(|i| {
                let p = self.interval(c, &class, i);
                ln_mass(p[0], p[1])
            })
            .sum();
        class
    }

    /// The gradient of `F − ln P` in the model's packed coordinates, from the twin's `g` of the
    /// subject term `F` in its own at the parameters `t` of `class`.
    #[allow(clippy::too_many_arguments)]
    pub fn pull_back(
        &self, model: &CompiledModel, subject: &Subject, params: &ModelParameters, c: &Coordinates,
        class: &Class, t: &ModelParameters, g: &[f64],
    ) -> Vec<f64> {
        let of = coords(t);
        let read = |c: PackedCoord| of.iter().position(|o| *o == c).map_or(0.0, |i| g[i]);
        let theta = |k: usize| read(PackedCoord::Theta(k));
        let members = &self.layout.members;
        let n = members.len();
        let mut by_m = DMatrix::zeros(n, n);
        for (i, m) in self.members() {
            for (k, j) in self.layout.reads_of(i).into_iter().enumerate() {
                by_m[(i, j)] = theta(m.row + k);
            }
        }
        // Each interval's parameters and the slopes in them. A place moves with θ alone, along
        // its axis.
        let looks = self.switches.looks(model, subject);
        let mut by_theta = vec![0.0; params.theta.len()];
        let mut intervals: Vec<(usize, Vec<f64>, Vec<f64>)> = Vec::new();
        for (o, m) in self.members().filter(|(o, _)| c.axes[*o].len() > 1) {
            let p = self.interval(c, class, o);
            let from = m.ends.expect("a cut score has ends");
            let mut by: Vec<f64> = (0..p.len()).map(|k| theta(from + k)).collect();
            if self.layout.waits_for(o) == 0 {
                // `∂ ln P/∂B = φ(B)/P`, `∂ ln P/∂A = −φ(A)/P`.
                let ln_p = ln_mass(p[0], p[1]);
                let density =
                    |z: f64| (-0.5 * z * z - 0.5 * std::f64::consts::TAU.pln() - ln_p).pexp();
                by[0] += density(p[0]);
                by[1] -= density(p[1]);
            }
            let at = c.axes[o][class.at[o]];
            let e = c.inverse.column(o);
            for (by, (place, cut)) in by.iter().zip([at.lo, at.hi].into_iter().zip(at.cuts)) {
                let Some(cut) = cut.filter(|_| *by != 0.0) else { continue };
                let eta = self.among_all((e * place).as_slice());
                let slope = self.switches.slope(&looks, cut, &params.theta, &eta);
                let (dt, de) = slope.split_at(params.theta.len());
                let along: f64 = members.iter().zip(e.iter()).map(|(m, e)| de[m.slot] * e).sum();
                let by = by / c.l[(o, o)];
                by_theta.iter_mut().zip(dt).for_each(|(o, d)| *o -= by * d / along);
            }
            intervals.push((o, p, by));
        }
        // `L⁻¹Dᵀ`.
        let back = (&c.inverse * &c.l).try_inverse().expect("a regular map");
        let unscale = self.scale(&c.l).try_inverse().expect("a Cholesky factor");
        // The slope in a coordinate that moves the members' `Ω` by `dw`.
        let through_omega = |dw: DMatrix<f64>| {
            // `dL = L·Φ(L⁻¹ dS L⁻ᵀ)`, `Φ` the lower triangle with half the diagonal.
            let mut s = &back * dw * back.transpose();
            s.fill_upper_triangle(0.0, 1);
            (0..n).for_each(|a| s[(a, a)] *= 0.5);
            let dl = &c.l * s;
            // The raw members' own `Ω` is the twin's, and the others' rows are per unit of them.
            let raw = self.layout.raw;
            let mut change = DMatrix::zeros(n, n);
            change.view_mut((0, 0), (raw, raw)).copy_from(&dl.view((0, 0), (raw, raw)));
            let mut sum = 0.0;
            for (i, j) in (0..raw).flat_map(|i| (0..=i).map(move |j| (i, j))) {
                let by = read(PackedCoord::Omega(members[i].slot, members[j].slot));
                sum += by * dl[(i, j)] / if i == j { c.l[(i, i)] } else { 1.0 };
            }
            let dl = (dl - &c.by_raw * change) * &unscale;
            sum += by_m.dot(&(&c.inverse * &dl));
            for (o, p, by) in &intervals {
                let own = c.l[(*o, *o)];
                for (k, (p, by)) in p.iter().zip(by).enumerate() {
                    let direct = k.checked_sub(2).map_or(0.0, |j| dl[(*o, j)]);
                    sum += by * (direct - p * dl[(*o, *o)]) / own;
                }
            }
            sum
        };
        // A Cholesky element of the `Ω` whose copies start at `starts`.
        let element = |omega: &OmegaMatrix, i: usize, j: usize, starts: &[usize]| {
            let own = |k: usize| members.iter().any(|m| m.slot == k);
            if !own(starts[0] + i) {
                return starts.iter().map(|s| read(PackedCoord::Omega(s + i, s + j))).sum();
            }
            let l = &omega.chol;
            let mut d = DMatrix::zeros(l.nrows(), l.ncols());
            d[(i, j)] = if i == j { l[(i, i)] } else { 1.0 };
            let d = &d * l.transpose();
            let at = |a: usize, b: usize| {
                let inside = |s: &&usize| {
                    let of = |k: usize| (**s..**s + l.nrows()).contains(&k);
                    of(members[a].slot) && of(members[b].slot)
                };
                starts.iter().find(inside).map_or(0.0, |s| {
                    let (a, b) = (members[a].slot - s, members[b].slot - s);
                    d[(a, b)] + d[(b, a)]
                })
            };
            through_omega(DMatrix::from_fn(n, n, at))
        };
        let occasions: Vec<usize> = (0..self.layout.occasions)
            .map(|g| self.layout.n_eta + g * self.layout.n_kappa)
            .collect();
        let one = |x: PackedCoord| match x {
            PackedCoord::Theta(k) => {
                let log = theta_packs_log(params.theta_lower[k]);
                theta(self.theta(k)) + by_theta[k] * if log { params.theta[k] } else { 1.0 }
            }
            PackedCoord::Omega(i, j) => element(&params.omega, i, j, &[0]),
            PackedCoord::Kappa(i, j) if !occasions.is_empty() => {
                let iov = params.omega_iov.as_ref().expect("a κ coordinate has its Ω");
                element(iov, i, j, &occasions)
            }
            x => read(x),
        };
        coords(params).into_iter().map(one).collect()
    }
}

impl Coordinates {
    /// How many stretches each score's quantity has.
    pub fn stretches(&self) -> Vec<usize> {
        self.axes.iter().map(Vec::len).collect()
    }

    /// The names of the stretches `at`, which hold at other parameters too.
    pub fn names(&self, at: &[usize]) -> Vec<f64> {
        self.axes.iter().zip(at).map(|(a, &k)| a[k].id as f64).collect()
    }

    /// The stretches of those `names`, where they are still there.
    pub fn named(&self, names: &[f64]) -> Option<Vec<usize>> {
        let of = |(a, n): (&Vec<Stretch>, &f64)| a.iter().position(|s| s.id as f64 == *n);
        self.axes.iter().zip(names).map(of).collect()
    }

    /// The stretch of each score that holds the middle of its line.
    pub fn middle(&self) -> Vec<usize> {
        let at = |a: &Vec<Stretch>| a.iter().position(|s| s.hi > 0.0).unwrap_or(0);
        self.axes.iter().map(at).collect()
    }
}

/// The places between two points of a line where the outcomes change, each as its two sides and
/// the first outcome that does; `tiny` is a width that no place needs beaten.
fn split(
    at: &dyn Fn(f64) -> Vec<i64>, beyond: &dyn Fn((usize, i64, i64), f64) -> f64, tiny: f64,
    (a, fa): (f64, &[i64]), (b, fb): (f64, &[i64]), places: &mut Vec<Place>,
) {
    let Some(k) = fa.iter().zip(fb).position(|(x, y)| x != y) else { return };
    if places.len() > MAX_PLACES {
        return;
    }
    let tiny = tiny.max(2.0 * f64::EPSILON * a.abs().max(b.abs()));
    if b - a <= tiny {
        places.push(Place { a, b, k, from: fa[k], to: fb[k] });
        return;
    }
    // One change by one step: where its value crosses.
    let steps: i64 = fa.iter().zip(fb).map(|(x, y)| (x - y).abs()).sum();
    let root = (steps == 1 && b - a > 64.0 * tiny)
        .then(|| crossing(&|s| beyond((k, fa[k], fb[k]), s), tiny, a, b))
        .flatten();
    if let Some(root) = root {
        let (lo, hi) = ((root - 4.0 * tiny).max(a), (root + 4.0 * tiny).min(b));
        let (below, above) = (at(lo), at(hi));
        if below == fa && above == fb {
            return split(at, beyond, tiny, (lo, fa), (hi, fb), places);
        }
    }
    let c = 0.5 * (a + b);
    let fc = at(c);
    split(at, beyond, tiny, (a, fa), (c, &fc), places);
    split(at, beyond, tiny, (c, &fc), (b, fb), places);
}

/// Where `f` crosses 0 between `a` and `b`, by secants that keep the crossing between their
/// ends (Illinois); `None` without a change of sign or when they do not settle.
fn crossing(f: &dyn Fn(f64) -> f64, tiny: f64, mut a: f64, mut b: f64) -> Option<f64> {
    let (mut fa, mut fb) = (f(a), f(b));
    if !(fa * fb < 0.0 && (fa - fb).is_finite()) {
        return None;
    }
    let mut last = f64::INFINITY;
    for _ in 0..64 {
        let c = (a * fb - b * fa) / (fb - fa);
        let fc = f(c);
        if fc == 0.0 || (c - last).abs() <= tiny.max(f64::EPSILON * c.abs()) {
            return Some(c);
        }
        last = c;
        if fc * fb < 0.0 {
            (a, fa) = (b, fb);
        } else {
            fa *= 0.5;
        }
        (b, fb) = (c, fc);
    }
    None
}

#[cfg(test)]
#[path = "jump_classes_tests.rs"]
mod tests;
