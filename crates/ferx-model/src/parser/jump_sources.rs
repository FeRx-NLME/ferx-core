//! Which random effects can move a jump of the likelihood: those a condition or a step function
//! reads, and those an absorption lag reads. Read off the block text, and on the safe side:
//! whatever it does not follow answers "every one of them".

use super::model_parser::{
    analytic_readout_state_names, every_block_body, strip_newlines_in_groups, tokenize,
    ExtractedBlocks, Token, OUTSIDE_READER_BLOCKS,
};
use crate::types::{CompiledModel, DoseAttr, RateMode, Subject, PK_IDX_LAGTIME};
use std::collections::{HashMap, HashSet};

/// The model's part of [`CompiledModel::jump_axes`]: one flag per η, then one per κ.
#[derive(Debug, Clone, Default)]
pub struct JumpSources {
    conditions: Vec<bool>,
    lags: Vec<bool>,
    /// Those a condition or a step function reads in a block that the walk of the parsed
    /// statements (`stats::jump_classes`) does not see.
    elsewhere: bool,
    /// Whether a block reads `TAD` or `TAFD`, which a lagged arrival restarts.
    pub(crate) clock: bool,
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

/// The model's sources of jumps, from the blocks it was compiled from; `None` says "all".
pub(crate) fn of_model(extracted: &ExtractedBlocks, model: &CompiledModel) -> Option<JumpSources> {
    // Per assigned name, what its lines read; and what the steps read.
    let mut reads: HashMap<String, HashSet<String>> = HashMap::new();
    let mut switches = HashSet::new();
    let mut elsewhere = HashSet::new();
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
            if !["individual_parameters", "odes", "scaling"].contains(&ty) {
                elsewhere.extend(own.iter().cloned());
            }
            switches.extend(own);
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
    // The effects a set of names depends on: all of them once one is a state or unknown.
    let effects_of = |from: &HashSet<String>| -> Vec<bool> {
        let mut out = vec![false; effects.len()];
        let mut todo: Vec<&String> = from.iter().collect();
        let mut seen = HashSet::new();
        while let Some(name) = todo.pop() {
            if !seen.insert(name) {
                continue;
            }
            if let Some(k) = effects.iter().position(|e| e == name) {
                out[k] = true;
            } else if let Some(read) = reads.get(name).filter(|_| !states.contains(name)) {
                todo.extend(read);
            } else if !data.contains(name) {
                return vec![true; effects.len()];
            }
        }
        out
    };
    let lags = model.indiv_param_names.iter().enumerate().filter(|(i, p)| {
        matches!(DoseAttr::from_indexed_name(p), Some((DoseAttr::Lag, _)))
            || model.pk_indices.get(*i) == Some(&PK_IDX_LAGTIME)
    });
    let lags = lags.map(|(_, p)| p.to_ascii_uppercase()).collect();
    let elsewhere = effects_of(&elsewhere).contains(&true);
    Some(JumpSources {
        conditions: effects_of(&switches),
        lags: effects_of(&lags),
        elsewhere,
        clock,
    })
}

impl JumpSources {
    /// The random effects that can move a jump of some subject's likelihood.
    pub(crate) fn effects(&self) -> Vec<usize> {
        (0..self.lags.len()).filter(|&k| self.conditions[k] || self.lags[k]).collect()
    }
}

impl CompiledModel {
    /// Why the walk of the parsed statements does not see every jump, where some random effect
    /// can move one that it does not.
    pub fn unread_jumps(&self) -> Option<&'static str> {
        let Some(sources) = &self.jump_sources else {
            return Some("a comparison stands outside an `if`");
        };
        if sources.elsewhere {
            return Some(
                "a condition or a step function outside [individual_parameters], [odes] and \
                 [scaling] depends on a random effect",
            );
        }
        // A network's outputs are not among what the switches' program can read.
        (self.has_covariate_nn() && !sources.effects().is_empty())
            .then_some("the model has a [covariate_nn]")
    }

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
}
