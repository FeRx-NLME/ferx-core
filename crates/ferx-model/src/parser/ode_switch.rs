//! Which `[odes]` `if` conditions read an individual parameter (#2649).
//!
//! The exact derivatives differentiate the arm an `if` selects; the condition itself carries
//! no derivative. That is right when the arm is fixed for the whole integration, or when the
//! switch sits at a time no parameter can move. It is wrong for `if (tau > LAGT)`: the
//! switching time moves with `LAGT`, the state's sensitivity jumps there, and the branch-wise
//! right-hand side does not contain that jump. A θ reaching the equations only through such a
//! condition gets an analytic gradient of exactly zero, so the fit never moves it.
//!
//! This module reports, for each condition, the individual parameters that reach it and whether
//! it also reads something that varies during the integration (a state or a clock). Each
//! comparison that does both is a **moving switch**: the parser builds a second program from
//! the equations, [`instrument`]ed so that it also returns a signed switch function `g`
//! of every such comparison and can force either of its arms, and the integrator locates where
//! `g` changes sign and applies the sensitivity jump there (`ode::solver`'s event location, the
//! recorded jump in `kernel_jit_loop`).
//!
//! A parameter reaches a condition directly, through an intermediate (`L = 2*LAGT` then
//! `if (tau > L)`), or through a state: with `d/dt(tau) = RATE`, `if (tau > 2)` switches at
//! `2/RATE`. A state carries what its equation reads, its `init(...)`, its built-in input-rate
//! terms and the dose attributes, since which compartment is dosed is a property of the data.
//! `TAD` and `TAFD` carry the lag parameters, since a dose's arrival anchors them.
//!
//! A switch whose arms meet there is located too: `min`, `max`, `clamp` (which desugar to
//! conditionals), or `if (rb < C) (C / rb)^0.16 else 1.0`. A continuous field leaves the
//! first-order sensitivities continuous, but the second-order ones jump with its slope, and
//! FOCEI's gradient reads those through `log|H|` (#2713).

use super::{BinOp, CmpOp, Condition, Expression, Statement};
use std::collections::{BTreeSet, HashMap};

/// What an expression or condition reads, as far as a switch is concerned.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Reads {
    /// Individual parameters, by their declared name.
    params: BTreeSet<String>,
    /// A state or clock, directly or through an intermediate.
    moves: bool,
}

impl Reads {
    fn merge(&mut self, other: &Reads) {
        self.params.extend(other.params.iter().cloned());
        self.moves |= other.moves;
    }
}

/// One `[odes]` condition that at least one individual parameter reaches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ConditionReads {
    /// The individual parameters that reach it.
    pub(super) params: Vec<String>,
    /// Whether it also reads a state or clock. Without one, the condition is decided by the
    /// parameters alone unless a parameter itself reads `TIME`, which only the caller knows.
    pub(super) moves: bool,
    /// Its moving switches: each `<`/`<=`/`>`/`>=` comparison in it that a parameter reaches
    /// and that reads a state or clock, by [`leaf_key`].
    pub(super) leaves: Vec<String>,
}

/// A comparison's identity across the two parses of one `[odes]` block.
fn leaf_key(l: &Expression, op: CmpOp, r: &Expression) -> String {
    format!("{l:?} {op:?} {r:?}")
}

/// Every `<`/`<=`/`>`/`>=` comparison in `c`. `==` and `!=` hold on a set no trajectory
/// crosses, so they have no switching time.
fn ordered_leaves<'c>(c: &'c Condition, out: &mut Vec<(&'c Expression, CmpOp, &'c Expression)>) {
    match c {
        Condition::Compare(l, op @ (CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge), r) => {
            out.push((l, *op, r))
        }
        Condition::And(a, b) | Condition::Or(a, b) => {
            ordered_leaves(a, out);
            ordered_leaves(b, out);
        }
        Condition::Not(a) => ordered_leaves(a, out),
        Condition::Compare(..) | Condition::Present(_) => {}
    }
}

/// The names a condition can read, and what reaches the states from outside the equations.
pub(super) struct SwitchInputs<'a> {
    pub(super) states: &'a [String],
    pub(super) params: &'a [String],
    /// Parameters a dose applies (`F`, `ALAG`, `D{n}`, …), which reach every state.
    pub(super) dose_params: Vec<String>,
    /// The lag parameters among [`Self::dose_params`], which also reach `TAD` and `TAFD`.
    pub(super) lag_params: Vec<String>,
    /// Per state slot, the parameters its input-rate terms read.
    pub(super) forcing_params: Vec<(usize, Vec<String>)>,
    /// The `init(state) = <expr>` directives, by state slot.
    pub(super) inits: &'a [(usize, Expression)],
}

/// What each intermediate or state holds, by upper-cased name.
type Scope = HashMap<String, Reads>;

struct Walker<'a> {
    /// Names resolve case-insensitively in `[odes]`, as in `ode_linearity`.
    inputs: &'a SwitchInputs<'a>,
    scope: Scope,
    /// The parameters reaching each state; seeded, then grown from the equations.
    state_reads: Scope,
    /// Each distinct report.
    found: Vec<ConditionReads>,
}

impl Walker<'_> {
    fn name(&self, n: &str, out: &mut Reads) {
        let key = n.to_ascii_uppercase();
        if let Some(r) = self.scope.get(&key) {
            out.merge(r);
        } else if let Some(r) = self.state_reads.get(&key) {
            out.merge(r);
            out.moves = true;
        } else if key == "T" || key == "TIME" {
            out.moves = true;
        } else if key == "TAD" || key == "TAFD" {
            out.moves = true;
            out.params.extend(self.inputs.lag_params.iter().cloned());
        } else if let Some(p) = self.inputs.params.iter().find(|p| p.eq_ignore_ascii_case(n)) {
            out.params.insert(p.clone());
        }
    }

    fn expr_reads(&self, e: &Expression) -> Reads {
        let mut out = Reads::default();
        super::visit_expr_nodes(e, &mut |n| match n {
            Expression::Variable(v) => self.name(v, &mut out),
            Expression::Time => out.moves = true,
            _ => {}
        });
        out
    }

    fn cond_reads(&self, c: &Condition) -> Reads {
        let mut out = Reads::default();
        super::visit_condition_nodes(c, &mut |n| match n {
            Expression::Variable(v) => self.name(v, &mut out),
            Expression::Time => out.moves = true,
            _ => {}
        });
        out
    }

    /// Record condition `c`, which reads `r`, with its moving switches.
    pub fn record(&mut self, c: &Condition, r: &Reads) {
        if r.params.is_empty() {
            return;
        }
        let mut cmp = Vec::new();
        ordered_leaves(c, &mut cmp);
        let leaves: Vec<String> = cmp
            .into_iter()
            .filter_map(|(l, op, rr)| {
                let mut x = self.expr_reads(l);
                x.merge(&self.expr_reads(rr));
                (x.moves && !x.params.is_empty()).then(|| leaf_key(l, op, rr))
            })
            .collect();
        let params: Vec<String> = r.params.iter().cloned().collect();
        let i = match self.found.iter().position(|f| f.params == params && f.moves == r.moves) {
            Some(i) => i,
            None => {
                self.found.push(ConditionReads { params, moves: r.moves, leaves: Vec::new() });
                self.found.len() - 1
            }
        };
        for k in leaves {
            if !self.found[i].leaves.contains(&k) {
                self.found[i].leaves.push(k);
            }
        }
    }

    /// Record every inline conditional inside `e`.
    fn inline_conditions(&mut self, e: &Expression) {
        let mut conds: Vec<(Condition, Reads)> = Vec::new();
        super::visit_expr_nodes(e, &mut |n| {
            if let Expression::Conditional(c, ..) = n {
                conds.push(((**c).clone(), self.cond_reads(c)));
            }
        });
        for (c, r) in conds {
            self.record(&c, &r);
        }
    }

    fn stmts(&mut self, stmts: &[Statement], ctx: &Reads) {
        for s in stmts {
            match s {
                Statement::Assign(name, e) => {
                    self.inline_conditions(e);
                    let mut r = self.expr_reads(e);
                    r.merge(ctx);
                    self.scope.entry(name.to_ascii_uppercase()).or_default().merge(&r);
                }
                Statement::DiffEq(name, e) => {
                    self.inline_conditions(e);
                    let mut r = self.expr_reads(e);
                    r.merge(ctx);
                    self.state_reads.entry(name.to_ascii_uppercase()).or_default().merge(&r);
                }
                Statement::If { branches, else_body } => {
                    // Each arm is reached through every condition before it.
                    let mut arm_ctx = ctx.clone();
                    for (cond, body) in branches {
                        let r = self.cond_reads(cond);
                        self.record(cond, &r);
                        arm_ctx.merge(&r);
                        self.stmts(body, &arm_ctx);
                    }
                    if let Some(body) = else_body {
                        self.stmts(body, &arm_ctx);
                    }
                }
                // Only the unresolved program reaches this module.
                Statement::AssignIdx(..)
                | Statement::DiffEqIdx(..)
                | Statement::AssignBc(..)
                | Statement::DiffEqBc(..) => {}
            }
        }
    }
}

/// Every condition in the **unresolved** `[odes]` program `stmts` that an individual parameter
/// reaches. A resolved program reports nothing, so call this before the slot rewrite.
pub(super) fn conditions_reading_params(
    stmts: &[Statement], inputs: &SwitchInputs,
) -> Vec<ConditionReads> {
    let mut w =
        Walker { inputs, scope: Scope::new(), state_reads: Scope::new(), found: Vec::new() };
    for s in inputs.states {
        let mut r = Reads::default();
        r.params.extend(inputs.dose_params.iter().cloned());
        w.state_reads.insert(s.to_ascii_uppercase(), r);
    }
    for (slot, params) in &inputs.forcing_params {
        if let Some(r) =
            inputs.states.get(*slot).and_then(|s| w.state_reads.get_mut(&s.to_ascii_uppercase()))
        {
            r.params.extend(params.iter().cloned());
        }
    }
    for (slot, e) in inputs.inits {
        let r = w.expr_reads(e);
        if let Some(reads) =
            inputs.states.get(*slot).and_then(|s| w.state_reads.get_mut(&s.to_ascii_uppercase()))
        {
            reads.merge(&r);
        }
    }
    // Iterate to a fixed point: a state reaches what reads it however the lines are ordered,
    // and an intermediate read before its assignment holds the previous evaluation's value.
    // Reads only grow, over a finite set, so this terminates, and only the last pass, run on
    // the settled scopes, reports.
    loop {
        let before = (w.scope.clone(), w.state_reads.clone());
        w.found.clear();
        w.stmts(stmts, &Reads::default());
        if (&w.scope, &w.state_reads) == (&before.0, &before.1) {
            return w.found;
        }
    }
}

/// Where the integrator must end a step (#3523): each comparison of the clock with a literal,
/// `if (TIME > 7)`, at the last time of its old arm (`7` for `>` and `<=`, since `7 > 7` is
/// still the old arm, one ulp before `7` for `<` and `>=`). Its time is known from the data, so
/// it is not located, and its sensitivities do not jump; but a step straddling it is off by far
/// more than the tolerance.
/// Ascending, distinct, the first [`CLOCK_STOPS`](crate::ode::solver::CLOCK_STOPS).
pub(super) fn clock_stops(stmts: &[Statement]) -> [f64; crate::ode::solver::CLOCK_STOPS] {
    fn cond(c: &Condition, out: &mut Vec<f64>) {
        let clock = |e: &Expression| match e {
            Expression::Time => true,
            Expression::Variable(v) => {
                v.eq_ignore_ascii_case("T") || v.eq_ignore_ascii_case("TIME")
            }
            _ => false,
        };
        match c {
            Condition::Compare(l, op, r) => {
                let (op, c) = match (l, r) {
                    (l, Expression::Literal(c)) if clock(l) => (*op, *c),
                    (Expression::Literal(c), r) if clock(r) => match op {
                        CmpOp::Lt => (CmpOp::Gt, *c),
                        CmpOp::Le => (CmpOp::Ge, *c),
                        CmpOp::Gt => (CmpOp::Lt, *c),
                        CmpOp::Ge => (CmpOp::Le, *c),
                        _ => return,
                    },
                    _ => return,
                };
                match op {
                    CmpOp::Gt | CmpOp::Le => out.push(c),
                    CmpOp::Lt | CmpOp::Ge => out.push(c.next_down()),
                    _ => {}
                }
            }
            Condition::And(a, b) | Condition::Or(a, b) => {
                cond(a, out);
                cond(b, out);
            }
            Condition::Not(a) => cond(a, out),
            Condition::Present(_) => {}
        }
    }
    fn blocks(stmts: &[Statement], out: &mut Vec<f64>) {
        for st in stmts {
            if let Statement::If { branches, else_body } = st {
                for (c, body) in branches {
                    cond(c, out);
                    blocks(body, out);
                }
                blocks(else_body.as_deref().unwrap_or(&[]), out);
            }
        }
    }
    let mut out = Vec::new();
    blocks(stmts, &mut out);
    super::visit_stmt_nodes(stmts, &mut |e| {
        if let Expression::Conditional(c, _, _) = e {
            cond(c, &mut out);
        }
    });
    out.retain(|s| s.is_finite());
    out.sort_by(f64::total_cmp);
    out.dedup();
    let mut stops = [f64::INFINITY; crate::ode::solver::CLOCK_STOPS];
    stops.iter_mut().zip(out).for_each(|(d, s)| *d = s);
    stops
}

/// The moving switches of `reads`, each once, in a fixed order: switch `k` is the `k`-th.
pub(super) fn switch_leaves(reads: &[ConditionReads]) -> Vec<String> {
    let set: BTreeSet<&String> = reads.iter().flat_map(|c| &c.leaves).collect();
    set.into_iter().cloned().collect()
}

/// The name of the hidden state that carries switch `k`'s function out of the program (its
/// `d/dt`) and its forcing in (its value), in the program [`instrument`] builds.
pub(super) fn switch_state(k: usize) -> String {
    format!("__sw_{k}")
}

/// Rewrite the **unresolved** `[odes]` program to expose each moving guard `g`.
/// Orient comparisons as `g > 0` or `g <= 0` so an endpoint with `g = 0` selects
/// the same arm as the integrator's nonpositive side. Otherwise it can accept a
/// crossing at zero and start the following step with slopes from the old arm.
/// Add the hidden state ([`switch_state`]) to the guard so its sign can be forced;
/// its derivative slot reports the unbiased guard before the statement reads it.
pub(super) fn instrument(stmts: &mut Vec<Statement>, leaves: &[String]) {
    fn cond(c: &mut Condition, leaves: &[String], g: &mut Vec<(usize, Expression)>) {
        match c {
            Condition::Compare(l, op, r) => {
                let key = leaf_key(l, *op, r);
                if let Some(k) = leaves.iter().position(|x| *x == key) {
                    let (lhs, rhs) = match op {
                        CmpOp::Lt => {
                            *op = CmpOp::Gt;
                            (r.clone(), l.clone())
                        }
                        CmpOp::Ge => {
                            *op = CmpOp::Le;
                            (r.clone(), l.clone())
                        }
                        _ => (l.clone(), r.clone()),
                    };
                    let diff = Expression::BinOp(Box::new(lhs), BinOp::Sub, Box::new(rhs));
                    if !g.iter().any(|(j, _)| *j == k) {
                        g.push((k, diff.clone()));
                    }
                    *l = Expression::BinOp(
                        Box::new(diff),
                        BinOp::Add,
                        Box::new(Expression::Variable(switch_state(k))),
                    );
                    *r = Expression::Literal(0.0);
                }
            }
            Condition::And(a, b) | Condition::Or(a, b) => {
                cond(a, leaves, g);
                cond(b, leaves, g);
            }
            Condition::Not(a) => cond(a, leaves, g),
            Condition::Present(_) => {}
        }
    }
    fn expr(e: &mut Expression, leaves: &[String], g: &mut Vec<(usize, Expression)>) {
        super::visit_expr_nodes_mut(e, &mut |n| {
            if let Expression::Conditional(c, _, _) = n {
                cond(c, leaves, g);
            }
        });
    }
    // The switches whose `d/dt` this scope already holds: one per scope.
    let mut done: Vec<usize> = Vec::new();
    for mut s in std::mem::take(stmts) {
        let mut g = Vec::new();
        match &mut s {
            Statement::Assign(_, e) | Statement::DiffEq(_, e) => expr(e, leaves, &mut g),
            Statement::If { branches, else_body } => {
                for (c, body) in branches.iter_mut() {
                    cond(c, leaves, &mut g);
                    instrument(body, leaves);
                }
                if let Some(body) = else_body {
                    instrument(body, leaves);
                }
            }
            Statement::AssignIdx(..)
            | Statement::DiffEqIdx(..)
            | Statement::AssignBc(..)
            | Statement::DiffEqBc(..) => {}
        }
        for (k, e) in g {
            if !done.contains(&k) {
                done.push(k);
                stmts.push(Statement::DiffEq(switch_state(k), e));
            }
        }
        stmts.push(s);
    }
}

#[cfg(test)]
#[path = "ode_switch_tests.rs"]
pub mod tests;
