//! Which random effects can move a jump of the likelihood: those a condition or a step function
//! reads, and those an absorption lag reads. Read off the block text, and on the safe side:
//! whatever it does not follow answers "every one of them".

use super::model_parser::{
    analytic_readout_state_names, every_block_body, strip_newlines_in_groups, tokenize,
    ExtractedBlocks, Token, OUTSIDE_READER_BLOCKS,
};
use crate::pk::absorption::{InputRateForcing, InputRateKind};
use crate::types::{
    CompiledModel, DoseAttr, DoseEvent, EtaParamType, PkModel, RateMode, Subject, PK_IDX_F,
    PK_IDX_LAGTIME,
};
use std::collections::{HashMap, HashSet};

/// The model's part of [`CompiledModel::jump_axes`]: one flag per η, then one per κ.
#[derive(Debug, Clone, Default)]
pub struct JumpSources {
    conditions: Vec<bool>,
    lags: Vec<bool>,
    /// Whether a block reads `TAD` or `TAFD`, which a lagged arrival restarts.
    clock: bool,
    /// For [`CompiledModel::not_smooth`], which claims a jump only where it was traced: the
    /// effects followed to a condition, and to each time of a dose. The clock is not among them:
    /// a lag moves it in `[odes]` alone, where a restart only bends the state.
    traced_conditions: Vec<bool>,
    traced_times: Vec<TracedTime>,
    /// Per theta, whether it can move a condition or a time of a dose.
    thetas: Vec<bool>,
    /// Per theta, whether it can move a bend that a random effect reaches, in a parameter's own
    /// expression.
    bent: Vec<bool>,
}

/// A parameter that sets when a dose into `cmt` (1-based) starts or ends.
#[derive(Debug, Clone)]
struct TracedTime {
    name: String,
    attr: DoseAttr,
    cmt: usize,
    /// An argument of `first_order(...)` or `zero_order(...)`, which every dose there reads.
    input: bool,
    effects: Vec<bool>,
}

/// Why a likelihood is not smooth in a random effect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotSmooth {
    /// It jumps; otherwise its slope does.
    pub jumps: bool,
    /// The random effects that move the place.
    pub effects: Vec<String>,
    /// The lag time, or the modeled duration or rate of an infusion, that they are on; `None`
    /// for a condition or a rounding.
    pub parameter: Option<(String, DoseAttr)>,
    /// It is not the only place.
    pub others: bool,
}

/// Where the likelihood can jump in the operand that follows. `min`, `max` and `abs` only bend.
const STEPS: &[&str] = &["if", "when", "floor", "ceil", "round"];

/// The identifiers read as values: not a function's name, a network's output or a keyword.
fn read_names(tokens: &[Token]) -> impl Iterator<Item = String> + '_ {
    tokens.iter().enumerate().filter_map(|(i, t)| {
        let Token::Ident(name) = t else { return None };
        let call = tokens.get(i + 1) == Some(&Token::LParen);
        let output = i > 0 && tokens[i - 1] == Token::Dot;
        let keyword = ["if", "else", "when"].iter().any(|k| name.eq_ignore_ascii_case(k));
        (!call && !output && !keyword).then(|| name.to_ascii_uppercase())
    })
}

/// Adds to `switches` the names in the group that follows each step; `None` for a comparison
/// outside all of them, and for a `mod`.
fn switch_names(statement: &[Token], switches: &mut HashSet<String>) -> Option<()> {
    let step = |t: Option<&Token>| matches!(t, Some(Token::Ident(n)) if STEPS.iter().any(|s| n.eq_ignore_ascii_case(s)));
    let mut depth = 0;
    // The depth the outermost step's group was opened at, while inside one.
    let mut inside = None;
    for (i, t) in statement.iter().enumerate() {
        match t {
            Token::LParen => {
                if inside.is_none() && i > 0 && step(statement.get(i - 1)) {
                    inside = Some(depth);
                }
                depth += 1;
            }
            Token::RParen => {
                depth -= 1;
                inside = inside.filter(|&at| at != depth);
            }
            Token::Lt | Token::Le | Token::Gt | Token::Ge | Token::EqEq | Token::Ne
                if inside.is_none() =>
            {
                return None
            }
            // Written between its operands, `mod` has no group to read.
            Token::Ident(n) if n.eq_ignore_ascii_case("mod") => return None,
            _ => {}
        }
        let in_step = inside.is_some();
        if in_step && matches!(t, Token::Ident(_)) {
            // With the token after it, which tells a function's name from a value.
            let end = (i + 2).min(statement.len());
            switches.extend(read_names(&statement[i..end]).next());
        }
    }
    Some(())
}

/// Whether the rate of `f` steps up from zero, which bends the state; a transit or an inverse
/// Gaussian input rises smoothly, and a Weibull one by its shape.
fn starts_at_once(f: &InputRateForcing) -> bool {
    matches!(f.kind, InputRateKind::FirstOrder | InputRateKind::ZeroOrder)
}

/// Whether the one step of `statement` asks `P > 0` of a log-normal `P`: `exp(η)` cannot change
/// its sign.
fn keeps_its_sign(statement: &[Token], model: &CompiledModel) -> bool {
    let log_normal = |p: &String| {
        let mut own =
            model.eta_param_info.iter().filter(|e| e.individual_param_name == *p).peekable();
        own.peek().is_some() && own.all(|e| e.param_type == EtaParamType::LogNormal)
    };
    let steps = statement.iter().filter(
        |t| matches!(t, Token::Ident(n) if STEPS.iter().any(|s| n.eq_ignore_ascii_case(s))),
    );
    steps.count() == 1
        && statement.windows(5).any(|w| {
            matches!(w, [Token::LParen, Token::Ident(p), Token::Gt | Token::Ge, Token::Number(z), Token::RParen]
                if *z == 0.0 && log_normal(p))
        })
}

/// Where a parameter's slope can jump: the functions that only bend.
const BENDS: &[&str] = &["min", "max", "abs"];

/// Per `min`, `max` or `abs` of the statement, the names read in it.
fn bend_groups(statement: &[Token]) -> impl Iterator<Item = HashSet<String>> + '_ {
    statement.iter().enumerate().filter_map(|(i, t)| {
        let bends = matches!(t, Token::Ident(n) if BENDS.iter().any(|b| n.eq_ignore_ascii_case(b)));
        if !bends || statement.get(i + 1) != Some(&Token::LParen) {
            return None;
        }
        let mut depth = 0;
        let end = statement[i + 1..].iter().position(|t| {
            depth += i32::from(*t == Token::LParen) - i32::from(*t == Token::RParen);
            depth == 0
        })?;
        Some(read_names(&statement[i + 1..=i + 1 + end]).collect())
    })
}

/// The model's sources of jumps, from the blocks it was compiled from; `None` says "all".
pub(crate) fn of_model(extracted: &ExtractedBlocks, model: &CompiledModel) -> Option<JumpSources> {
    // Per assigned name, what its lines read; and what the steps read.
    let mut reads: HashMap<String, HashSet<String>> = HashMap::new();
    let mut switches = HashSet::new();
    // For what is claimed rather than feared: per statement, what it assigns and what its steps
    // read; and the names a prediction or the likelihood reads.
    let mut compared: Vec<(HashSet<String>, HashSet<String>)> = Vec::new();
    let mut used: Vec<String> = Vec::new();
    let mut bends: Vec<HashSet<String>> = Vec::new();
    let mut clock = false;
    for (ty, _, lines) in every_block_body(extracted) {
        // `[adaptive_dosing]` decides what a simulation gives; no likelihood reads it.
        let read = ty == "individual_parameters" || OUTSIDE_READER_BLOCKS.contains(&ty);
        if !read || ty == "adaptive_dosing" {
            continue;
        }
        // A `[mixture]` class variance names an η without reading it; `y ~ error(σ)` reads as an
        // assignment and `CMT=1: DV ~ …` as two statements.
        let lines = lines.iter().filter(|l| ty != "mixture" || !l.contains('~'));
        let text = lines.cloned().collect::<Vec<_>>().join("\n");
        // `->` names a transition; its `>` compares nothing.
        let text = text.replace("->", " ").replace('~', "=").replace(':', "\n");
        let tokens = tokenize(&text).ok()?;
        let tokens = strip_newlines_in_groups(tokens);
        clock |= tokens.iter().any(|t| {
            matches!(t, Token::Ident(n)
                if n.eq_ignore_ascii_case("TAD") || n.eq_ignore_ascii_case("TAFD"))
        });
        for statement in
            tokens.split(|t| matches!(t, Token::Newline | Token::LBrace | Token::RBrace))
        {
            let mut own = HashSet::new();
            switch_names(statement, &mut own)?;
            switches.extend(own.iter().cloned());
            let mut assigned = HashSet::new();
            if ty == "individual_parameters" {
                let at = statement.iter().position(|t| *t == Token::Eq).unwrap_or(0);
                assigned.extend(read_names(&statement[..at]));
                bends.extend(bend_groups(statement));
            } else {
                used.extend(read_names(statement));
            }
            // In a right-hand side the clock passes the place: the state only bends.
            let clocked = ty == "odes" && own.iter().any(|n| n == "TIME" || n == "T");
            if !clocked && !keeps_its_sign(statement, model) {
                compared.push((assigned, own));
            }
            if let Some(at) = statement.iter().position(|t| *t == Token::Eq) {
                let value: Vec<String> = read_names(&statement[at + 1..]).collect();
                for name in read_names(&statement[..at]) {
                    reads.entry(name).or_default().extend(value.iter().cloned());
                }
            }
        }
    }

    let upper = |v: &[String]| v.iter().map(|s| s.to_ascii_uppercase()).collect::<Vec<_>>();
    let mut effects = upper(&model.eta_names);
    effects.extend(upper(&model.kappa_names));
    let states = match &model.ode_spec {
        Some(ode) => upper(&ode.state_names),
        None if model.is_algebraic() => Vec::new(),
        None => upper(&analytic_readout_state_names(model.pk_model).0),
    };
    let networks = extracted.named.get("covariate_nn").into_iter().flat_map(|m| m.keys());
    let data: HashSet<String> = ["TIME", "T", "MIXNUM", "MACHEPS", "DV", "CMT", "PI"]
        .into_iter()
        .map(String::from)
        .chain(upper(&model.theta_names))
        .chain(upper(&model.default_params.sigma.names))
        .chain(upper(&model.referenced_covariates))
        .chain(networks.map(|k| k.to_ascii_uppercase()))
        // The time since a dose moves with its lag.
        .filter(|n| n != "TAD" && n != "TAFD")
        .collect();
    // The effects a set of names is followed to, and whether every name was: a state is not.
    let traced = |from: &HashSet<String>| -> (Vec<bool>, bool) {
        let mut out = vec![false; effects.len()];
        let mut todo: Vec<&String> = from.iter().collect();
        let (mut seen, mut whole) = (HashSet::new(), true);
        while let Some(name) = todo.pop() {
            if !seen.insert(name) {
                continue;
            }
            if let Some(k) = effects.iter().position(|e| e == name) {
                out[k] = true;
            } else if let Some(read) = reads.get(name).filter(|_| !states.contains(name)) {
                todo.extend(read);
            } else if !data.contains(name) {
                whole = false;
            }
        }
        (out, whole)
    };
    // All of them once one is a state or unknown.
    let effects_of = |from: &HashSet<String>| match traced(from) {
        (out, true) => out,
        _ => vec![true; effects.len()],
    };
    let lags = model.indiv_param_names.iter().enumerate().filter(|(i, p)| {
        matches!(DoseAttr::from_indexed_name(p), Some((DoseAttr::Lag, _)))
            || model.pk_indices.get(*i) == Some(&PK_IDX_LAGTIME)
    });
    let lags: Vec<&String> = lags.map(|(_, p)| p).collect();
    let time = |name: &String, attr, cmt, input| {
        let effects = traced(&HashSet::from([name.to_ascii_uppercase()])).0;
        TracedTime { name: name.clone(), attr, cmt, input, effects }
    };
    let mut traced_times: Vec<TracedTime> = (model.indiv_param_names.iter())
        .filter_map(|p| match DoseAttr::from_indexed_name(p) {
            Some((DoseAttr::F, _)) => None,
            Some((attr, cmt)) => Some(time(p, attr, cmt, false)),
            None => lags.contains(&p).then(|| time(p, DoseAttr::Lag, 1, false)),
        })
        .collect();
    let slot = |i: usize| model.pk_indices.get(i).copied().unwrap_or(i);
    for f in model.ode_spec.iter().flat_map(|o| &o.input_rate).filter(|f| starts_at_once(f)) {
        let window = f.arg_slots.first().filter(|_| f.kind == InputRateKind::ZeroOrder);
        for (at, attr) in [(f.lag_slot.as_ref(), DoseAttr::Lag), (window, DoseAttr::Duration)] {
            let named =
                model.indiv_param_names.iter().enumerate().find(|(i, _)| at == Some(&slot(*i)));
            traced_times.extend(named.map(|(_, p)| time(p, attr, f.cmt + 1, true)));
        }
    }
    // The thetas that a set of names is followed to; all of them once one is not known.
    let thetas_of = |mut todo: Vec<String>| {
        let names = upper(&model.theta_names);
        let mut out = vec![false; names.len()];
        let mut seen = HashSet::new();
        while let Some(name) = todo.pop() {
            if let Some(k) = names.iter().position(|t| *t == name) {
                out[k] = true;
            } else if let Some(read) = reads.get(&name).filter(|_| !states.contains(&name)) {
                todo.extend(read.iter().filter(|r| seen.insert((*r).clone())).cloned());
            } else if !data.contains(&name) && !effects.contains(&name) {
                out.fill(true);
                break;
            }
        }
        out
    };
    let times = traced_times.iter().map(|t| t.name.to_ascii_uppercase());
    let thetas = thetas_of(switches.iter().cloned().chain(times).collect());
    // A bend that no random effect reaches is at one place in the parameters, not in a posterior.
    let reached = |g: &HashSet<String>| {
        let (on, whole) = traced(g);
        !whole || on.contains(&true)
    };
    let bent = thetas_of(bends.into_iter().filter(reached).flatten().collect());
    // A dose reads its lag, bioavailability, duration and rate by their names.
    used.extend(
        (model.indiv_param_names.iter().enumerate())
            .filter(|(i, p)| {
                DoseAttr::from_indexed_name(p).is_some()
                    || [PK_IDX_LAGTIME, PK_IDX_F].contains(&slot(*i))
            })
            .map(|(_, p)| p.to_ascii_uppercase()),
    );
    let mut live = HashSet::new();
    while let Some(name) = used.pop() {
        if live.insert(name.clone()) {
            used.extend(reads.get(&name).into_iter().flatten().cloned());
        }
    }
    let lags: HashSet<String> = lags.iter().map(|p| p.to_ascii_uppercase()).collect();
    Some(JumpSources {
        conditions: effects_of(&switches),
        lags: effects_of(&lags),
        clock,
        // A statement that compares a state as well bends in `[odes]`, and is left out.
        traced_conditions: (compared.iter())
            .filter(|(to, _)| to.is_empty() || !to.is_disjoint(&live))
            .map(|(_, own)| traced(own))
            .filter(|t| t.1)
            .fold(vec![false; effects.len()], |mut all, (own, _)| {
                all.iter_mut().zip(own).for_each(|(a, o)| *a |= o);
                all
            }),
        traced_times,
        thetas,
        bent,
    })
}

impl CompiledModel {
    /// Per entry of the stacked effects `[η, κ₁..κ_K]`, the occasions in
    /// [`iov_occasion_groups`](crate::stats::likelihood::iov_occasion_groups) order, whether it
    /// can move a jump of this subject's likelihood. Where that cannot be told, every entry.
    ///
    /// The likelihood is continuous along the entries that are `false`. A lag counts for every
    /// subject with a bolus; an infusion's late start only bends the prediction, and counts only
    /// where the model reads `TAD` or `TAFD`, which restart there.
    pub fn jump_axes(&self, subject: &Subject) -> Vec<bool> {
        let (n_eta, n_kappa) = (self.n_eta, self.n_kappa);
        let occasions = match n_kappa {
            0 => 0,
            _ => crate::stats::likelihood::iov_group_labels(subject).len(),
        };
        let bolus =
            subject.doses.iter().any(|d| d.rate <= 0.0 && matches!(d.rate_mode, RateMode::Fixed));
        let flag = |k: usize| {
            let sources = self.jump_sources.as_ref();
            sources.is_none_or(|s| s.conditions[k] || ((bolus || s.clock) && s.lags[k]))
        };
        let kappas = (0..occasions).flat_map(|_| n_eta..n_eta + n_kappa);
        (0..n_eta).chain(kappas).map(flag).collect()
    }

    /// Per theta, whether it can move a condition or a time of a dose, where a likelihood can
    /// jump or bend. Where that cannot be told, every theta.
    pub fn jump_thetas(&self) -> Vec<bool> {
        let sources = self.jump_sources.as_ref();
        sources.map_or_else(|| vec![true; self.theta_names.len()], |s| s.thetas.clone())
    }

    /// Per theta, whether it can move a `min`, `max` or `abs` in a parameter's own expression
    /// that a random effect reaches, where the likelihood has no second derivative. Where that
    /// cannot be told, every theta. A bend in `[odes]` or in an output equation is not followed.
    pub fn bend_thetas(&self) -> Vec<bool> {
        let sources = self.jump_sources.as_ref();
        sources.map_or_else(|| vec![true; self.theta_names.len()], |s| s.bent.clone())
    }

    /// Where the likelihood of `subjects` is known not to be smooth in a random effect: a jump
    /// before a kink. Unlike [`Self::jump_axes`] it stays silent about what it could not follow,
    /// such as a condition on a state.
    pub fn not_smooth(&self, subjects: &[Subject]) -> Option<NotSmooth> {
        let sources = self.jump_sources.as_ref()?;
        let names = |on: &[bool]| -> Vec<String> {
            let all = self.eta_names.iter().chain(&self.kappa_names).zip(on);
            all.filter(|(_, on)| **on).map(|(n, _)| n.clone()).collect()
        };
        let time = |jumps: bool| {
            let mut times = sources.traced_times.iter().filter(|t| t.effects.contains(&true));
            let t = times.find(|t| {
                let mut doses = subjects.iter().flat_map(|s| &s.doses);
                doses.any(|d| {
                    d.cmt_1based() == t.cmt
                        && match t.attr {
                            _ if t.input => !jumps,
                            DoseAttr::Duration => {
                                !jumps && d.rate_mode == RateMode::ModeledDuration
                            }
                            DoseAttr::Rate => !jumps && d.rate_mode == RateMode::ModeledRate,
                            _ if jumps => self.bolus_is_read(d),
                            _ => {
                                let mut into = self.forcings(d).peekable();
                                into.peek().is_none() || into.any(starts_at_once)
                            }
                        }
                })
            })?;
            let parameter = Some((t.name.clone(), t.attr));
            Some(NotSmooth { jumps, effects: names(&t.effects), parameter, others: false })
        };
        let effects = names(&sources.traced_conditions);
        let switched = (!effects.is_empty()).then_some(NotSmooth {
            jumps: true,
            effects,
            parameter: None,
            others: false,
        });
        let mut all = [time(true), switched, time(false)].into_iter().flatten();
        let first = all.next()?;
        Some(NotSmooth { others: all.any(|o| o.parameter != first.parameter), ..first })
    }

    /// The built-in input rates that `d` feeds.
    fn forcings(&self, d: &DoseEvent) -> impl Iterator<Item = &InputRateForcing> {
        let k = d.cmt_1based() - 1;
        self.ode_spec.iter().flat_map(|o| &o.input_rate).filter(move |f| f.cmt == k)
    }

    /// Whether `d` is a bolus into a compartment that some observation reads: the prediction
    /// jumps when it arrives.
    fn bolus_is_read(&self, d: &DoseEvent) -> bool {
        let k = d.cmt_1based() - 1;
        let bolus = d.rate <= 0.0 && matches!(d.rate_mode, RateMode::Fixed);
        bolus
            && self.forcings(d).next().is_none()
            && match (&self.ode_spec, &self.analytic_readout) {
                (Some(ode), _) => ode.readout.reads_state(ode.readout_program.as_ref(), k),
                (None, Some(r)) => r.readout.reads_state(r.program.as_ref(), k),
                (None, None) => match self.pk_model {
                    PkModel::OneCptIv | PkModel::TwoCptIv | PkModel::ThreeCptIv => k == 0,
                    PkModel::OneCptOral | PkModel::TwoCptOral | PkModel::ThreeCptOral => k == 1,
                    _ => false,
                },
            }
    }
}

#[cfg(test)]
mod tests {
    use crate::parser::model_parser::parse_model_string;

    fn bent(individual: &str) -> Vec<bool> {
        let source = format!(
            "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(40.0, 1.0, 500.0)\n  \
             theta TVMIN(4.0, 0.1, 50.0)\n  omega ETA_CL ~ 0.25\n  sigma ADD ~ 0.1 (sd)\n\
             [individual_parameters]\n{individual}\n[structural_model]\n  \
             pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ additive(ADD)\n"
        );
        parse_model_string(&source).expect("parse").bend_thetas()
    }

    /// The thetas of a bend that an effect reaches, and no others. Fails if `min` is not
    /// collected, or if a bend without an effect counts.
    #[test]
    fn bend_thetas_are_those_of_a_bend_an_effect_reaches() {
        let reached = bent("  CL = max(TVCL * exp(ETA_CL), TVMIN)\n  V = TVV");
        assert_eq!(reached, [true, false, true]);
        let no_effect = bent("  CL = TVCL * exp(ETA_CL)\n  V = max(TVV, TVMIN)");
        assert_eq!(no_effect, [false, false, false]);
    }
}
