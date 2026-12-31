//! A likelihood that jumps in a random effect, as a sum of smooth ones.
//!
//! A lag crossing a record, an `if` or a `floor` on a random effect jumps where a combination
//! `s = dᵀη` of the effects, the quantity compared, passes a place `c`. The places cut the line
//! of `s` into intervals. Each is a *class*: with `η = M·z`, `z` standard normal and `z₁` the
//! score of `s`, `z₁` is mapped into the interval `(A, B)` from a standard normal `x` by
//! `Φ(z₁) = Φ(A) + (Φ(B) − Φ(A))·Φ(x)` ([`interval_score`]), the class has probability
//! `Φ(B) − Φ(A)`, and the subject's likelihood is the sum over the classes. The integrand of
//! each is smooth on the whole space. The coordinate and the map are those of preintegration
//! (Griewank, Kuo, Leövey and Sloan 2018, *Math. Comput.* 87:1855) and of Genz (1992,
//! *J. Comput. Graph. Stat.* 1:141) for a cut-off normal; several quantities are taken one
//! after the other, as there, each on the interval that those before it leave.
//!
//! The parser compiles the model's *twin* beside it ([`to_scores`]): the effects read as `M·z`,
//! with `M` and the intervals' ends θs of the twin that every subject and class sets for itself
//! ([`JumpClasses::lower`]). Every derivative then goes through the twin's ordinary θ gradient.

use crate::estimation::parameterization::{theta_packs_log, PackedCoord};
use crate::math::PortableMath;
use crate::parser::eta_shape::{ShapeKind, ShapeOut};
use crate::parser::model_parser::{
    assigned_vars_in_order, for_each_condition_operand, visit_expr_nodes, visit_stmt_nodes, BinOp,
    BlockOmegaSpec, Condition, Expression as E, IndivParamProgram, ModelTimeGuard, OmegaSpec,
    Statement, ThetaSpec,
};
use crate::sens::jet::DualT;
use crate::sens::num::{vm::VmNum, BranchCmp as B, JetFn, PkNum};
use crate::stats::eta_density::{DensityKind, EtaDensity};
use crate::stats::normal_scores::coords;
use crate::types::{
    CompiledModel, DoseEvent, ModelParameters, OmegaMatrix, PkModel, RateMode, Subject,
};
use nalgebra::{DMatrix, DVector};
use std::collections::HashMap;

/// `Φ(±37)` is the last tail an `f64` holds: a score there is at infinity.
const REACH: f64 = 37.0;

/// Where a condition's places are looked for, in sd: beyond lies a prior mass of 1e-12.
const LOOK: f64 = 7.0;

/// The places of one compared quantity past which a likelihood is not split: each is a mode
/// search per evaluation.
const MAX_PLACES: usize = 1000;

/// Why a likelihood is not summed over intervals: the places are not planes.
const SEVERAL: &str = "a jump moves with several random effects, and not with one sum of them";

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

/// The interval of axis `o` once the scores `z` before it are known. `p` holds, per axis, its
/// ends `A, B` and then the `o` weights of the earlier scores: `(A − Σ r·z, B − Σ r·z)`.
fn ends<T: PkNum>(p: &[T], o: usize, z: &[T]) -> [T; 2] {
    let at = axis_offset(o);
    let shift = z.iter().zip(&p[at + 2..]).fold(T::from_f64(0.0), |s, (&z, &r)| s + r * z);
    shifted(p[at], p[at + 1], shift)
}

/// `(A − shift, B − shift)`, an end at infinity left there.
fn shifted<T: PkNum>(a: T, b: T, shift: T) -> [T; 2] {
    let cut = |v: T, open: bool| if open { v } else { v - shift };
    [cut(a, a.br_cmp_c(B::Le, -REACH)), cut(b, b.br_cmp_c(B::Ge, REACH))]
}

/// Where axis `o`'s parameters start.
fn axis_offset(o: usize) -> usize {
    2 * o + o * o.saturating_sub(1) / 2
}

/// `Σ ln P_o` of the axes after the first at the standard normals `x`: the share of the class
/// probability that moves with the scores before each.
pub(crate) fn ln_mass_given<T: PkNum>(x: &[T], p: &[T]) -> T {
    let (mut z, mut sum) = (Vec::with_capacity(x.len()), T::from_f64(0.0));
    for (o, &x) in x.iter().enumerate() {
        let [a, b] = ends(p, o, &z);
        if o > 0 {
            sum = sum + ln_mass(a, b);
        }
        z.push(interval_score(&[x, a, b]));
    }
    sum
}

/// The twin's reading of the effects `group`, the first `n_axes` of them mapped.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    group: Vec<usize>,
    n_axes: usize,
    /// The twin's own θs: `M` by rows, then the axes' parameters ([`ends`]).
    first: usize,
}

impl Layout {
    fn m(&self, i: usize, j: usize) -> usize {
        self.first + i * self.group.len() + j
    }

    /// The θs of the axes' parameters.
    fn axes(&self) -> std::ops::Range<usize> {
        self.first + self.group.len().pow(2)..self.first + self.n()
    }

    fn n(&self) -> usize {
        self.group.len().pow(2) + axis_offset(self.n_axes)
    }

    /// What the model reads where it names an effect, by the effect's slot.
    pub(crate) fn reads(&self) -> HashMap<usize, E> {
        let bin = |l: E, op: BinOp, r: E| E::BinOp(Box::new(l), op, Box::new(r));
        let sum = |terms: Vec<E>| terms.into_iter().reduce(|a, b| bin(a, BinOp::Add, b));
        let mut z: Vec<E> = Vec::new();
        for (o, &k) in self.group.iter().enumerate() {
            let at = self.axes().start + axis_offset(o);
            z.push(if o < self.n_axes {
                let weigh = |(j, z): (usize, &E)| bin(E::Theta(at + 2 + j), BinOp::Mul, z.clone());
                // The shift as one operand: the kernel leaves an end at infinity alone.
                let shift = sum(z.iter().enumerate().map(weigh).collect());
                let list = [Some(E::Theta(at)), Some(E::Theta(at + 1)), shift];
                let list = list.into_iter().flatten().rev();
                let list = list.reduce(|rest, first| bin(first, BinOp::Args, rest)).expect("ends");
                let kind = ShapeKind::Interval { given: o > 0 };
                bin(E::Eta(k), BinOp::Shape(kind, ShapeOut::Value), list)
            } else {
                E::Eta(k)
            });
        }
        let row = |i: usize| {
            let term = |(j, z): (usize, &E)| bin(E::Theta(self.m(i, j)), BinOp::Mul, z.clone());
            sum(z.iter().enumerate().map(term).collect()).expect("a group has an effect")
        };
        self.group.iter().enumerate().map(|(i, &k)| (k, row(i))).collect()
    }

    /// The prior's factor beside the standard normal: [`ln_mass_given`], with several axes.
    pub(crate) fn density(&self) -> Option<EtaDensity> {
        (self.n_axes > 1).then(|| EtaDensity {
            kind: DensityKind::Interval,
            etas: self.group[..self.n_axes].to_vec(),
            shape_thetas: self.axes().collect(),
            trunc: None,
            margins: Vec::new(),
            log_anchors: vec![None; self.n_axes],
            family: None,
        })
    }
}

/// Rewrites the declarations into the twin's: `effects`, and those a block joins them to, are
/// standard normal, and `M`, `A`, `B` are θs.
pub(crate) fn to_scores(
    thetas: &mut Vec<ThetaSpec>, omegas: &mut [OmegaSpec], blocks: &mut [BlockOmegaSpec],
    eta_names: &[String], effects: &[usize],
) -> Layout {
    let mut group = effects.to_vec();
    for b in blocks.iter_mut() {
        let slots: Vec<usize> =
            (0..eta_names.len()).filter(|&k| b.names.contains(&eta_names[k])).collect();
        if slots.iter().any(|k| effects.contains(k)) {
            group.extend(slots.into_iter().filter(|k| !effects.contains(k)));
            let n = b.names.len();
            for (i, j) in (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))) {
                b.lower_triangle[i * (i + 1) / 2 + j] = f64::from(u8::from(i == j));
            }
            b.fixed = true;
        }
    }
    for o in omegas.iter_mut().filter(|o| effects.iter().any(|&k| eta_names[k] == o.name)) {
        (o.variance, o.fixed) = (1.0, true);
    }
    let layout = Layout { group, n_axes: effects.len(), first: thetas.len() };
    let n = layout.group.len();
    for t in 0..layout.n() {
        let end = |o: usize| [-REACH, REACH].get((t - n * n).wrapping_sub(axis_offset(o)));
        let init = if t < n * n {
            f64::from(u8::from(t % (n + 1) == 0))
        } else {
            (0..layout.n_axes).find_map(end).copied().unwrap_or(0.0)
        };
        thetas.push(ThetaSpec {
            name: format!("JUMP({t})"),
            init,
            lower: -1e20,
            upper: 1e20,
            fixed: false,
        });
    }
    layout
}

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
    switches: Vec<Switch>,
}

/// `stmts` with every switch's argument assigned to a name of its own before the statement that
/// branches on it, and those of `readouts` after them; the names, and which are cut at integers.
pub(crate) fn with_switches(
    stmts: &[Statement], readouts: &[E],
) -> (Vec<Statement>, Vec<(String, bool)>) {
    let mut found: Vec<(String, bool)> = Vec::new();
    let mut assign = |e: E, integer: bool| {
        let name = format!("__ferx_switch_{}", found.len());
        found.push((name.clone(), integer));
        Statement::Assign(name, e)
    };
    fn operands(e: &E, out: &mut Vec<(E, bool)>) {
        let sub = |a: &E, b: E| E::BinOp(Box::new(a.clone()), BinOp::Sub, Box::new(b));
        match e {
            E::Conditional(c, _, _) => comparisons(c, out),
            E::UnaryFn(f, a) if f == "floor" || f == "ceil" => out.push(((**a).clone(), true)),
            E::UnaryFn(f, a) if f == "round" => out.push((sub(a, E::Literal(0.5)), true)),
            E::BinOp(a, BinOp::Mod, b) => {
                out.push((E::BinOp(a.clone(), BinOp::Div, b.clone()), true))
            }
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
    let mut out = walk(stmts, &mut assign);
    for e in readouts {
        let mut args = Vec::new();
        visit_expr_nodes(e, &mut |n| operands(n, &mut args));
        out.extend(args.into_iter().map(|(e, integer)| assign(e, integer)));
    }
    (out, found)
}

impl Switches {
    /// `n_params`: how many of the program's names the model's own parameters are, first.
    pub(crate) fn new(
        program: IndivParamProgram, found: &[(String, bool)], n_params: usize,
    ) -> Self {
        let slot =
            |(i, &(_, integer)): (usize, &(String, bool))| Switch { slot: n_params + i, integer };
        Switches { program, switches: found.iter().enumerate().map(slot).collect() }
    }

    /// The program's values of `look`.
    fn values<T: VmNum>(&self, look: &Look<'_>, theta: &[T], eta: &[T]) -> Vec<T> {
        let _time = ModelTimeGuard::enter_if(self.program.reads_time_builtin(), look.time);
        self.program.eval_var_slots_g(theta, eta, look.covariates, &look.slots)
    }

    /// The gradient in `[θ, η]` of the value behind outcome `k`.
    fn slope(&self, looks: &[Look<'_>], k: usize, theta: &[f64], eta: &[f64]) -> Vec<f64> {
        let mut at = k;
        let look = looks.iter().find(|l| {
            let here = at < l.slots.len();
            at -= if here { 0 } else { l.slots.len() };
            here
        });
        let look = look.expect("an outcome belongs to a look");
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
            Decides::Sign => v.partial_cmp(&0.0).map_or(2, |o| o as i64),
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
        let eta = vec![0.0; self.program.n_eta_axis()];
        let mut out = Vec::new();
        for k in 0..looks.iter().map(|l| l.slots.len()).sum() {
            let slope = self.slope(&looks, k, &params.theta, &eta);
            if slope[n..].iter().all(|v| *v == 0.0) {
                out.extend((0..n).filter(|&k| slope[k] != 0.0 && !params.theta_fixed[k]));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Whether some switch or arrival can make `subject`'s likelihood jump.
    pub fn concern(&self, model: &CompiledModel, subject: &Subject) -> bool {
        self.looks(model, subject).iter().any(|l| !l.slots.is_empty())
    }

    /// The runs of the switches' program that decide `subject`'s branches.
    fn looks<'a>(&self, model: &CompiledModel, subject: &'a Subject) -> Vec<Look<'a>> {
        let timed = self.program.reads_time_builtin();
        let look = |covariates, time| Look {
            covariates,
            time,
            slots: self.switches.iter().map(|s| s.slot).collect(),
            decides: (self.switches.iter())
                .map(|s| if s.integer { Decides::Integer } else { Decides::Sign })
                .collect(),
        };
        let varies = timed || subject.has_tv_covariates();
        let mut looks = vec![look(&subject.covariates, 0.0)];
        if varies {
            let n = subject.obs_times.len();
            looks = (0..n).map(|j| look(subject.obs_cov(j), subject.param_time_obs(j))).collect();
        }
        let vars = model.indiv_param_partials.indiv_param_program.as_ref();
        let vars = vars.map_or(&[][..], |p| p.pk_var_slots());
        let map = model.active_dose_attr_map();
        for (j, d) in subject.doses.iter().enumerate() {
            if varies {
                looks.push(look(subject.dose_cov(j), subject.param_time_at(d.time)));
            }
            let lag = map.lag_slot_for_dose(d).filter(|_| arrival_jumps(model, d));
            if let Some(var) = lag.and_then(|s| vars.iter().find(|v| v.0 == s)) {
                let own = looks.last_mut().expect("a subject has a look");
                own.slots.push(var.1);
                own.decides.push(Decides::Arrival(d.time));
            }
        }
        looks
    }
}

/// The stretch of one compared quantity between two of its places.
#[derive(Debug, Clone, Copy)]
struct Stretch {
    lo: f64,
    hi: f64,
    /// Which outcome changes at each end; `None` for an end of the line.
    cuts: [Option<usize>; 2],
}

/// The coordinates of a subject's effects: `η = M·z`, `M = D⁻ᵀL` with `L` the Cholesky factor of
/// `DᵀΩD`, `D`'s first columns the directions of the compared quantities.
pub struct Coordinates {
    inverse: DMatrix<f64>,
    l: DMatrix<f64>,
    m: DMatrix<f64>,
    /// The stretches of each compared quantity.
    axes: Vec<Vec<Stretch>>,
}

/// One class of a subject: a stretch of each compared quantity.
pub struct Class {
    at: Vec<usize>,
    /// `ln P` of the first axis's stretch; those after it are in the twin's prior.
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
    if model.jump_sources.as_ref().is_none_or(|s| s.clock) || std::env::var("JORAL").is_ok() {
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
    slots: Vec<usize>,
    decides: Vec<Decides>,
}

/// What a model whose likelihood can jump in a random effect holds: its switches, and what the
/// sum over their intervals needs, or why there is none.
#[derive(Debug)]
pub struct Jumps {
    pub switches: Switches,
    /// `None` where no random effect moves a jump.
    pub classes: Option<Result<JumpClasses, String>>,
}

/// What a model needs for its classes.
#[derive(Debug)]
pub struct JumpClasses {
    pub twin: CompiledModel,
    layout: Layout,
    switches: Switches,
}

impl JumpClasses {
    pub(crate) fn new(twin: CompiledModel, layout: Layout, switches: Switches) -> Self {
        JumpClasses { twin, layout, switches }
    }

    /// The twin's index of the model's θ `k`.
    fn theta(&self, k: usize) -> usize {
        k + if k < self.layout.first { 0 } else { self.layout.n() }
    }

    /// The axes' parameters ([`ends`]) of `class`.
    fn axis_parameters(&self, c: &Coordinates, class: &Class) -> Vec<f64> {
        let mut p = Vec::with_capacity(axis_offset(self.layout.n_axes));
        for o in 0..self.layout.n_axes {
            let line = Stretch { lo: f64::NEG_INFINITY, hi: f64::INFINITY, cuts: [None; 2] };
            let at = c.axes.get(o).map_or(line, |a| a[class.at[o]]);
            let own = c.l[(o, o)];
            p.extend([at.lo, at.hi].map(|v| (v / own).clamp(-REACH, REACH)));
            p.extend((0..o).map(|j| if o < c.axes.len() { c.l[(o, j)] / own } else { 0.0 }));
        }
        p
    }

    /// The model's effects at the twin's `x` in `class`, and `∂η/∂x`.
    pub fn lift_eta(
        &self, c: &Coordinates, class: &Class, x: &DVector<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let g = &self.layout.group;
        let constant = |v: f64| DualT::<1, f64> { v, g: [0.0] };
        let p: Vec<_> = self.axis_parameters(c, class).into_iter().map(constant).collect();
        let (mut eta, mut jac) = (x.clone(), DMatrix::identity(x.len(), x.len()));
        for (k, &l) in g.iter().enumerate() {
            let mut z = Vec::with_capacity(g.len());
            for (o, &e) in g.iter().enumerate() {
                let x = DualT { v: x[e], g: [f64::from(u8::from(o == k))] };
                z.push(if o < self.layout.n_axes {
                    let [a, b] = ends(&p, o, &z);
                    interval_score(&[x, a, b])
                } else {
                    x
                });
            }
            for (i, &e) in g.iter().enumerate() {
                eta[e] = z.iter().enumerate().map(|(j, z)| c.m[(i, j)] * z.v).sum();
                jac[(e, l)] = z.iter().enumerate().map(|(j, z)| c.m[(i, j)] * z.g[0]).sum();
            }
        }
        (eta, jac)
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
        let g = &self.layout.group;
        t.sigma = p.sigma.clone();
        t.sigma_fixed.clone_from(&p.sigma_fixed);
        t.residual_correlations.clone_from(&p.residual_correlations);
        t.residual_correlation_fixed.clone_from(&p.residual_correlation_fixed);
        let n = p.omega.dim();
        let own = |i: usize, j: usize| g.contains(&i) || g.contains(&j);
        t.omega = OmegaMatrix::from_matrix_with_mask(
            DMatrix::from_fn(n, n, |i, j| match own(i, j) {
                true => f64::from(u8::from(i == j)),
                false => p.omega.matrix[(i, j)],
            }),
            p.omega.eta_names.clone(),
            p.omega.diagonal,
            DMatrix::from_fn(n, n, |i, j| p.omega.free_mask[(i, j)] && (i == j || !own(i, j))),
        );
        for (k, f) in t.omega_fixed.iter_mut().enumerate() {
            *f = g.contains(&k) || p.omega_fixed[k];
        }
        t.omega_iov.clone_from(&p.omega_iov);
        t.kappa_fixed.clone_from(&p.kappa_fixed);
        t
    }

    /// `lowered` in `class`.
    pub fn in_class(
        &self, lowered: &ModelParameters, c: &Coordinates, class: &Class,
    ) -> ModelParameters {
        let mut t = lowered.clone();
        let n = self.layout.group.len();
        for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
            t.theta[self.layout.m(i, j)] = c.m[(i, j)];
        }
        t.theta[self.layout.axes()].copy_from_slice(&self.axis_parameters(c, class));
        t
    }

    /// The group's effects `eta` among all the program reads, the others 0.
    fn among_all(&self, eta: &[f64]) -> Vec<f64> {
        let mut all = vec![0.0; self.switches.program.n_eta_axis()];
        self.layout.group.iter().zip(eta).for_each(|(&k, &v)| all[k] = v);
        all
    }

    /// The coordinates of `subject`'s effects at `params`, with every place on them; or why its
    /// likelihood cannot be summed over intervals.
    pub fn coordinates(
        &self, model: &CompiledModel, subject: &Subject, params: &ModelParameters,
    ) -> Result<Coordinates, String> {
        let g = &self.layout.group;
        let n = g.len();
        let theta = &params.theta;
        let looks = self.switches.looks(model, subject);
        let at = |eta: &[f64], near: &[f64]| {
            let (eta, near) = (self.among_all(eta), self.among_all(near));
            self.switches.outcomes(&looks, subject, theta, &eta, &near)
        };
        let omega = DMatrix::from_fn(n, n, |i, j| params.omega.matrix[(g[i], g[j])]);
        // By the look of 33 points out to `LOOK` sd. A dose passes each record once: its places
        // are found wherever they are, from the ends of the line.
        let line = |e: &DVector<f64>, sd: f64| {
            let grid = (0..=32).map(|i| (f64::from(i) / 16.0 - 1.0) * LOOK * sd);
            let grid: Vec<f64> =
                [-REACH * sd].into_iter().chain(grid).chain([REACH * sd]).collect();
            let on =
                |s: f64| at((e * s).as_slice(), (e * s.clamp(-LOOK * sd, LOOK * sd)).as_slice());
            let seen: Vec<Vec<i64>> = grid.iter().map(|&s| on(s)).collect();
            let mut places = Vec::new();
            for i in 1..grid.len() {
                let (a, b) = ((grid[i - 1], &seen[i - 1][..]), (grid[i], &seen[i][..]));
                split(&on, f64::EPSILON * sd, a, b, &mut places);
            }
            if places.len() > MAX_PLACES {
                return Err(format!("a random effect moves more than {MAX_PLACES} jumps"));
            }
            Ok(places)
        };
        // The directions: a place's normal, where the axis of an effect meets it.
        let mut normals: Vec<DVector<f64>> = Vec::new();
        for o in 0..self.layout.n_axes {
            let e = DVector::from_fn(n, |i, _| f64::from(u8::from(i == o)));
            for (a, _, k) in line(&e, omega[(o, o)].sqrt())? {
                let eta = self.among_all((&e * a).as_slice());
                let slope = &self.switches.slope(&looks, k, theta, &eta)[theta.len()..];
                let normal = DVector::from_fn(n, |i, _| slope[g[i]]);
                let normal = &normal / normal[o];
                if !normal.iter().all(|v| v.is_finite()) {
                    return Err("a switch has no slope at its place".into());
                }
                let known = |d: &DVector<f64>| {
                    // Parallel: the same up to a factor.
                    (d * (d.dot(&normal) / d.norm_squared()) - &normal).amax()
                        < 1e-6 * normal.amax()
                };
                if !normals.iter().any(known) {
                    normals.push(normal);
                }
            }
        }
        if normals.len() > n {
            return Err(SEVERAL.into());
        }
        let n_axes = normals.len();
        // `D`: the normals, then the effects that complete them.
        let mut d = normals;
        for i in (0..n).rev().chain(0..n) {
            if d.len() == n {
                break;
            }
            let e = DVector::from_fn(n, |j, _| f64::from(u8::from(i == j)));
            let with = DMatrix::from_columns(&[&d[..], &[e.clone()]].concat());
            if with.svd(false, false).singular_values.min() > 1e-6 {
                d.push(e);
            }
        }
        let d = DMatrix::from_columns(&d);
        let inverse = (d.nrows() == d.ncols()).then(|| d.clone().try_inverse()).flatten();
        let Some(inverse) = inverse else {
            return Err("the jumps' quantities are not independent of one another".into());
        };
        let inverse = inverse.transpose();
        let Some(l) = (d.transpose() * omega * &d).cholesky() else {
            return Err("Omega is not positive definite".into());
        };
        let l = l.unpack();
        let mut axes = Vec::with_capacity(n_axes);
        for o in 0..n_axes {
            let e = inverse.column(o).into_owned();
            let sd = l.row(o).norm();
            let places = line(&e, sd)?;
            // A place is one of the sum alone: it stays when the other effects move.
            for &(a, b, k) in &places {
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
            let (mut lo, mut cut) = (f64::NEG_INFINITY, None);
            let mut out = Vec::new();
            let places = places.into_iter().map(|(a, b, k)| (a, b, Some(k)));
            for (hi, next, k) in places.chain([(f64::INFINITY, f64::INFINITY, None)]) {
                out.push(Stretch { lo, hi, cuts: [cut, k] });
                (lo, cut) = (next, k);
            }
            axes.push(out);
        }
        Ok(Coordinates { axes, m: &inverse * &l, l, inverse })
    }

    /// The classes of the coordinates `c`: every choice of a stretch per axis.
    pub fn classes(&self, c: &Coordinates) -> Vec<Class> {
        let mut at = vec![Vec::new()];
        for axis in &c.axes {
            at = at
                .into_iter()
                .flat_map(|a| (0..axis.len()).map(move |k| [&a[..], &[k]].concat()))
                .collect();
        }
        let class = |at: Vec<usize>| {
            let mut class = Class { at, ln_p: 0.0 };
            let p = self.axis_parameters(c, &class);
            class.ln_p = ln_mass(p[0], p[1]);
            class
        };
        at.into_iter().map(class).collect()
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
        let group = &self.layout.group;
        let n = group.len();
        let own: Vec<f64> = self.layout.axes().map(|k| t.theta[k]).collect();
        let mut by_axis: Vec<f64> = self.layout.axes().map(theta).collect();
        // `∂ ln P/∂B = φ(B)/P`, `∂ ln P/∂A = −φ(A)/P` of the first axis.
        let density =
            |z: f64| (-0.5 * z * z - 0.5 * std::f64::consts::TAU.pln() - class.ln_p).pexp();
        by_axis[0] += density(own[0]);
        by_axis[1] -= density(own[1]);
        let by_m = DMatrix::from_fn(n, n, |i, j| theta(self.layout.m(i, j)));
        // A place moves with θ alone, along its axis.
        let looks = self.switches.looks(model, subject);
        let mut by_theta = vec![0.0; params.theta.len()];
        for (o, axis) in c.axes.iter().enumerate() {
            let at = axis[class.at[o]];
            let e = c.inverse.column(o);
            for (end, (place, cut)) in [at.lo, at.hi].into_iter().zip(at.cuts).enumerate() {
                let Some(cut) = cut else { continue };
                let by = by_axis[axis_offset(o) + end] / c.l[(o, o)];
                if by != 0.0 {
                    let eta = self.among_all((e * place).as_slice());
                    let slope = self.switches.slope(&looks, cut, &params.theta, &eta);
                    let (dt, de) = slope.split_at(params.theta.len());
                    let along: f64 = group.iter().zip(e.iter()).map(|(&k, e)| de[k] * e).sum();
                    by_theta.iter_mut().zip(dt).for_each(|(o, d)| *o -= by * d / along);
                }
            }
        }
        let chol = &params.omega.chol;
        // `L⁻¹Dᵀ`.
        let back = c.m.clone().try_inverse().expect("a regular map");
        let one = |x: PackedCoord| match x {
            PackedCoord::Theta(k) => {
                let log = theta_packs_log(params.theta_lower[k]);
                theta(self.theta(k)) + by_theta[k] * if log { params.theta[k] } else { 1.0 }
            }
            PackedCoord::Omega(i, j) if group.contains(&i) => {
                // `dL = L·Φ(L⁻¹ dS L⁻ᵀ)`, `Φ` the lower triangle with half the diagonal.
                let mut dw = DMatrix::zeros(chol.nrows(), chol.ncols());
                dw[(i, j)] = if i == j { chol[(i, i)] } else { 1.0 };
                let dw = &dw * chol.transpose();
                let dw = DMatrix::from_fn(n, n, |a, b| {
                    dw[(group[a], group[b])] + dw[(group[b], group[a])]
                });
                let mut s = &back * dw * back.transpose();
                s.fill_upper_triangle(0.0, 1);
                (0..n).for_each(|a| s[(a, a)] *= 0.5);
                let dl = &c.l * s;
                let mut sum = by_m.dot(&(&c.inverse * &dl));
                for o in 0..c.axes.len() {
                    let (at, l) = (axis_offset(o), c.l[(o, o)]);
                    for end in 0..2 {
                        sum -= by_axis[at + end] * own[at + end] * dl[(o, o)] / l;
                    }
                    for j in 0..o {
                        let d = dl[(o, j)] - own[at + 2 + j] * dl[(o, o)];
                        sum += by_axis[at + 2 + j] * d / l;
                    }
                }
                sum
            }
            x => read(x),
        };
        coords(params).into_iter().map(one).collect()
    }
}

/// The places between two points of a line where the outcomes change, each as its two sides and
/// the first outcome that does; `tiny` is a width that no place needs beaten.
fn split(
    at: &dyn Fn(f64) -> Vec<i64>, tiny: f64, (a, fa): (f64, &[i64]), (b, fb): (f64, &[i64]),
    places: &mut Vec<(f64, f64, usize)>,
) {
    let Some(k) = fa.iter().zip(fb).position(|(x, y)| x != y) else { return };
    if places.len() > MAX_PLACES {
        return;
    }
    if b - a <= tiny.max(2.0 * f64::EPSILON * a.abs().max(b.abs())) {
        places.push((a, b, k));
        return;
    }
    let c = 0.5 * (a + b);
    let fc = at(c);
    split(at, tiny, (a, fa), (c, &fc), places);
    split(at, tiny, (c, &fc), (b, fb), places);
}

#[cfg(test)]
#[path = "jump_classes_tests.rs"]
mod tests;
