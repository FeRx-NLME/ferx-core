//! Random-effect shape transforms on the η scale (#1716, tracker #359):
//! `boxcox(η, λ)`, `tdist(η, ν)` and `johndraper(η, λ)`, after Petersson et
//! al. 2009 (*Pharm Res* 26:2174) — the formulas Pharmpy's `transform_etas_*`
//! generate. η stays `N(0, ω)`; the model reads `h(η)` where it read η, the
//! NONMEM spelling `CL = TVCL * EXP(ETATR)`.
//!
//! Each transform is written **once**, as `shape_g` over [`PkNum`]: `T = f64`
//! is the value every evaluator computes, and the recording type (#2786) compiles
//! the same source into the per-subject plans that give the exact `∂/∂η`, `∂/∂shape`.
//! There is no second copy of any formula — the symbolic partials (`ShapeOut::DEta`
//! / `ShapeOut::DShape`) are the same kernel over a dual. The kernel reads no
//! value: John-Draper's sign is a selection the recorded plan re-makes.

use crate::sens::jet::DualT;
use crate::sens::num::{BranchCmp, PkNum};
use crate::stats::eta_density::quantile::Quantile;

/// Which shape transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShapeKind {
    /// `(exp(η)^λ − 1)/λ = expm1(λη)/λ`; λ → 0 is the identity (log-normal).
    BoxCox,
    /// Student-t-like heavy tails (Petersson's third-order series); ν → ∞ is
    /// the identity.
    TDist,
    /// `sign(η)·((|η| + 1)^λ − 1)/λ`; λ = 1 is the identity.
    JohnDraper,
    /// The random effect of a density at a normal score (`eta_density::quantile`): written by
    /// the parser alone, its arguments past the score a [`BinOp::Args`] list on the right.
    ///
    /// [`BinOp::Args`]: crate::parser::model_parser::BinOp::Args
    Quantile(Quantile),
    /// A score cut to an interval (`stats::jump_classes`), written by the parser alone:
    /// `[x, A, B]`, and with `given` the shift of both ends by the scores before it.
    Interval { given: bool },
}

impl ShapeKind {
    /// Every kind a model file can name, for lookup and tests.
    pub(crate) const ALL: [ShapeKind; 3] =
        [ShapeKind::BoxCox, ShapeKind::TDist, ShapeKind::JohnDraper];

    /// The model-file function name.
    pub(crate) fn name(self) -> &'static str {
        match self {
            ShapeKind::BoxCox => "boxcox",
            ShapeKind::TDist => "tdist",
            ShapeKind::JohnDraper => "johndraper",
            ShapeKind::Quantile(q) => q.kind.name(),
            ShapeKind::Interval { .. } => "interval",
        }
    }

    /// The operands its bytecode op pops.
    pub(crate) fn arity(self) -> usize {
        match self {
            ShapeKind::Quantile(q) => q.arity(),
            ShapeKind::Interval { given } => 3 + usize::from(given),
            _ => 2,
        }
    }

    /// The kind a (lower-cased) function name spells, if any.
    pub(crate) fn from_name(name: &str) -> Option<ShapeKind> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }

    /// `(init, lower, upper)` of an auto-declared shape θ. Box-Cox λ
    /// `(0.01, −3, 3)` and t-dist ν `(80, 3, 100)` match Pharmpy's defaults:
    /// λ just off 0 (where Box-Cox is log-like), ν large (near-normal). John-Draper
    /// starts at its identity λ = 1, so a fit starts at the unshaped model;
    /// Pharmpy starts it at 0.01.
    pub(crate) fn default_theta(self) -> (f64, f64, f64) {
        match self {
            ShapeKind::BoxCox => (0.01, -3.0, 3.0),
            ShapeKind::TDist => (80.0, 3.0, 100.0),
            ShapeKind::JohnDraper => (1.0, -3.0, 3.0),
            ShapeKind::Quantile(_) | ShapeKind::Interval { .. } => {
                unreachable!("no model file names it")
            }
        }
    }

    /// The name of the θ an empty `ETA ~ kind()` line auto-declares:
    /// `NU_{ETA}` for t-dist, `LAMBDA_{ETA}` otherwise.
    pub(crate) fn auto_theta_name(self, eta: &str) -> String {
        let prefix = if self == ShapeKind::TDist { "NU" } else { "LAMBDA" };
        format!("{prefix}_{eta}")
    }
}

/// What a shape node evaluates to: the transform, or one of its first partials
/// (only the symbolic partials builder produces the latter).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShapeOut {
    Value,
    /// `∂h/∂η`.
    DEta,
    /// `∂h/∂shape`.
    DShape,
    /// A quantile's partial in its argument `k`.
    DArg(u8),
}

/// `expm1(λ·u)/λ = u·exprel(λu)`: exact through λ = 0, where it is `u` bit for bit, and
/// free of the quotient cancellation the closed form's jets would carry (`∂/∂λ` of
/// `expm1(x)/λ` cancels to `eps/x²`). [`PkNum::exprel`] computes only the orders a type
/// carries (the value alone on `f64`) and is one recorded primitive on a recording type.
fn expm1_over<T: PkNum>(u: T, lambda: T) -> T {
    u * (lambda * u).exprel(4)
}

/// The transform `h(η; s)` of kind `kind` at `args = [η, s]` (a quantile's arguments).
pub(crate) fn shape_g<T: PkNum>(kind: ShapeKind, args: &[T]) -> T {
    let c = |v: f64| T::from_f64(v);
    let (eta, s) = (args[0], args[1]);
    match kind {
        ShapeKind::Quantile(q) => q.value(args),
        ShapeKind::Interval { .. } => crate::stats::jump_classes::interval_score(args),
        ShapeKind::BoxCox => expm1_over(eta, s),
        // η·(1 + (η²+1)/(4ν) + (5η⁴+16η²+3)/(96ν²) + (3η⁶+19η⁴+17η²−15)/(384ν³)).
        ShapeKind::TDist => {
            let e2 = eta * eta;
            let e4 = e2 * e2;
            let e6 = e4 * e2;
            let inv = c(1.0) / s;
            let inv2 = inv * inv;
            let inv3 = inv2 * inv;
            eta * (c(1.0)
                + (e2 + c(1.0)) * c(0.25) * inv
                + (c(5.0) * e4 + c(16.0) * e2 + c(3.0)) * c(1.0 / 96.0) * inv2
                + (c(3.0) * e6 + c(19.0) * e4 + c(17.0) * e2 - c(15.0)) * c(1.0 / 384.0) * inv3)
        }
        // Odd by construction: `sign·half(sign·η)`, the sign a constant ±1, which
        // keeps `∂h/∂η = half′(|η|)` — 1 at η = 0, the inner loop's warm start, where a
        // dual `sign(η)·half(|η|)` would read the flat `sign` and give 0. The sign is a selection,
        // not a branch, so one recorded plan serves both signs (a guard re-records a
        // variant at every crossing: 19% of a fit's time, measured on #1721), and both
        // arms stay finite (`ln(1 − η)` would not be past η = 1).
        ShapeKind::JohnDraper => {
            let sign = T::select_if(BranchCmp::Ge, eta, c(0.0), c(1.0), c(-1.0));
            sign * expm1_over((c(1.0) + sign * eta).ln(), s)
        }
    }
}

/// The value of a shape node over `f64`: the transform, or one of its first
/// partials, which are the same kernel over a dual.
pub(crate) fn shape_f64(kind: ShapeKind, out: ShapeOut, args: &[f64]) -> f64 {
    let k = match out {
        ShapeOut::Value => return shape_g(kind, args),
        ShapeOut::DEta => 0,
        ShapeOut::DShape => 1,
        ShapeOut::DArg(k) => k as usize,
    };
    let at: Vec<DualT<1, f64>> =
        (0..args.len()).map(|i| DualT { v: args[i], g: [f64::from(u8::from(i == k))] }).collect();
    shape_g(kind, &at).g[0]
}

// ── The `[eta_shape]` block ─────────────────────────────────────────────────

/// What the `[eta_shape]` desugaring needs to know about `[parameters]`.
pub(crate) struct EtaShapeContext<'a> {
    /// BSV ETA names, declaration order.
    pub(crate) eta_names: &'a [String],
    /// IOV kappa names.
    pub(crate) kappa_names: &'a [String],
    /// Every declared θ name.
    pub(crate) theta_names: &'a [String],
}

/// A block a shaped ETA must not be read raw in: its label as a header writes it
/// (`event_model cause_b`), its type, and the lines that read names.
pub(crate) struct Reader<'a> {
    pub(crate) label: &'a str,
    pub(crate) ty: &'a str,
    pub(crate) lines: &'a [String],
}

/// What to do instead of reading a shaped ETA raw in a block of type `ty`. An individual
/// parameter can be read in a prediction block, but not where the block takes an ETA by
/// name (`iiv_on_ruv`) or reads none at all (a `[mixture]` mixing expression, #977).
fn raw_read_remedy(ty: &str) -> &'static str {
    match ty {
        "error_model" => {
            "`iiv_on_ruv` takes an unshaped ETA: give it its own, or remove this one from \
             [eta_shape]"
        }
        "mixture" => "a mixing expression cannot read an ETA",
        _ => {
            "the shape applies in [individual_parameters] only, so read it through an \
              individual parameter there"
        }
    }
}

/// Whether `line` reads the identifier `name` as a whole word.
fn reads_word(line: &str, name: &str) -> bool {
    !word_spans(line, name).is_empty()
}

/// Byte ranges of `name` in `line` where it stands as a whole identifier.
fn word_spans(line: &str, name: &str) -> Vec<(usize, usize)> {
    let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(i) = line[from..].find(name) {
        let (s, e) = (from + i, from + i + name.len());
        let before = line[..s].chars().next_back().is_some_and(is_ident);
        let after = line[e..].chars().next().is_some_and(is_ident);
        if !before && !after {
            out.push((s, e));
        }
        from = e;
    }
    out
}

/// One parsed `[eta_shape]` line: `ETA ~ kind(SHAPE)`, `SHAPE` empty when the
/// θ is to be auto-declared.
struct ShapeLine {
    eta: String,
    kind: ShapeKind,
    shape: String,
}

fn parse_shape_line(line: &str) -> Result<ShapeLine, String> {
    let bad = || {
        format!(
            "[eta_shape]: cannot read `{line}` — write `ETA_NAME ~ boxcox(THETA)`, \
             `tdist(THETA)` or `johndraper(THETA)`, or leave the parentheses empty to \
             declare the shape θ automatically"
        )
    };
    let (eta, rhs) = line.split_once('~').ok_or_else(bad)?;
    let (eta, rhs) = (eta.trim(), rhs.trim());
    let (func, rest) = rhs.split_once('(').ok_or_else(bad)?;
    let shape = rest.strip_suffix(')').ok_or_else(bad)?.trim();
    let func = func.trim().to_ascii_lowercase();
    let kind = ShapeKind::from_name(&func).ok_or_else(|| {
        format!(
            "[eta_shape]: unknown shape `{func}` in `{line}` — the shapes are `boxcox`, \
             `tdist` and `johndraper`"
        )
    })?;
    if eta.is_empty() || !eta.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(bad());
    }
    Ok(ShapeLine { eta: eta.to_string(), kind, shape: shape.to_string() })
}

/// An `[eta_shape]` line that auto-declares its shape θ (`ETA ~ kind()`), rewritten to
/// name that θ, with the `theta` declaration replacing the auto one at `init_of(name)`
/// (the caller's formatted value). `None` for any other line, or when `init_of` has
/// none. Used by every model rewrite that warm-starts from a fit (`SeedInits`, FREM),
/// so the fitted λ/ν is not restarted at `ShapeKind::default_theta`. A trailing
/// comment is dropped first: FREM passes raw lines (#1721 review r4, row A).
pub fn pin_auto_theta(
    line: &str, init_of: impl Fn(&str) -> Option<String>,
) -> Option<(String, String)> {
    let code = crate::parser::model_parser::strip_line_comment(line).trim();
    let l = parse_shape_line(code).ok().filter(|l| l.shape.is_empty())?;
    let name = l.kind.auto_theta_name(&l.eta);
    let init = init_of(&name)?;
    let (_, lo, hi) = l.kind.default_theta();
    Some((
        format!("{} ~ {}({name})", l.eta, l.kind.name()),
        format!("theta {name}({init}, {lo}, {hi})"),
    ))
}

/// Desugar `[eta_shape]` into the inline form (#1716): every whole-word read of
/// a shaped ETA in `[individual_parameters]` becomes `kind(ETA, SHAPE)`, and a
/// line with empty parentheses appends `theta {LAMBDA|NU}_{ETA}` to
/// `[parameters]` at [`ShapeKind::default_theta`]. The rest of the parser then
/// sees an ordinary model, so the two spellings cannot drift.
///
/// The smallest ν a `tdist` shape θ may take (#1731): Petersson et al.'s and Pharmpy's
/// lower bound, the one an auto-declared θ already gets.
pub(crate) const TDIST_NU_MIN: f64 = 3.0;

/// A `[parameters]` θ's lower bound, and its value when it is `FIX`ed: `(lo, Some(v))`
/// for `theta NAME(v) FIX`, `(lo, None)` otherwise, `−∞` for an unbounded θ. `None` when
/// no `theta NAME(…)` line declares it (a shape written as an expression).
fn theta_lower_bound(parameters: &[String], name: &str) -> Option<(f64, Option<f64>)> {
    for line in parameters {
        let t = line.trim_start();
        let Some(rest) = t.strip_prefix("theta") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(after) = rest.strip_prefix(name) else {
            continue;
        };
        let after = after.trim_start();
        let Some(args) = after.strip_prefix('(') else {
            continue;
        };
        let close = args.find(')')?;
        let vals: Vec<f64> =
            args[..close].split(',').map(|v| v.trim().parse::<f64>().unwrap_or(f64::NAN)).collect();
        let fixed = args[close + 1..].split_whitespace().any(|w| w.eq_ignore_ascii_case("fix"));
        let lo = if vals.len() >= 3 { vals[1] } else { f64::NEG_INFINITY };
        return Some((lo, fixed.then(|| vals[0])));
    }
    None
}

/// `readers` are the other blocks whose text can carry an η into the objective: a shaped ETA read raw in one of them would see η where
/// `[individual_parameters]` sees `h(η)`, so it is refused. `[derived]` / `[output]`
/// are not among them, and reporting the random effect itself there is meaningful.
pub(crate) fn apply_eta_shape(
    block: &[String], parameters: &mut Vec<String>, individual_parameters: &mut [String],
    readers: &[Reader<'_>], cx: &EtaShapeContext<'_>,
) -> Result<(), String> {
    let mut seen: Vec<String> = Vec::new();
    let mut rewrites: Vec<(String, String)> = Vec::new();
    for line in block {
        let l = parse_shape_line(line)?;
        if cx.kappa_names.contains(&l.eta) {
            return Err(format!(
                "[eta_shape]: `{}` is an IOV kappa; shaping a kappa is not supported yet \
                 (#1717) — shape the ETA it is summed with, or write the transform inline",
                l.eta
            ));
        }
        if !cx.eta_names.contains(&l.eta) {
            return Err(format!(
                "[eta_shape]: `{}` is not a declared ETA (an `omega` in [parameters]); \
                 declared: {}",
                l.eta,
                cx.eta_names.join(", ")
            ));
        }
        if seen.contains(&l.eta) {
            return Err(format!(
                "[eta_shape]: `{}` is shaped twice — an ETA takes one shape",
                l.eta
            ));
        }
        seen.push(l.eta.clone());
        let shape = if l.shape.is_empty() {
            let name = l.kind.auto_theta_name(&l.eta);
            if cx.theta_names.contains(&name) {
                return Err(format!(
                    "[eta_shape]: `{}` would declare θ `{name}`, which [parameters] already \
                     declares — name it inside the parentheses, `{}({name})`",
                    l.eta,
                    l.kind.name()
                ));
            }
            let (init, lo, hi) = l.kind.default_theta();
            parameters.push(format!("theta {name}({init}, {lo}, {hi})"));
            name
        } else {
            // #1731: `tdist` divides by ν, ν², ν³, so a user θ that may reach small ν lets
            // `h(η)` blow up. Refuse a lower bound below 3 (Petersson's and Pharmpy's), or a
            // FIXed value below it. A shape expression that is not a bare θ cannot be
            // checked here.
            if l.kind == ShapeKind::TDist {
                if let Some((lo, fixed_at)) = theta_lower_bound(parameters, &l.shape) {
                    let reach = fixed_at.unwrap_or(lo);
                    if !(reach >= TDIST_NU_MIN) {
                        return Err(format!(
                            "[eta_shape]: `{} ~ tdist({})` needs ν ≥ {TDIST_NU_MIN}, but θ `{}` \
                             may reach {reach} — `tdist` divides by ν³, so h(η) explodes as ν \
                             falls; declare it with a lower bound of at least {TDIST_NU_MIN}, \
                             e.g. `theta {}(10, {TDIST_NU_MIN}, 100)`",
                            l.eta, l.shape, l.shape, l.shape
                        ));
                    }
                }
            }
            l.shape
        };
        rewrites.push((l.eta, format!("{}({{}}, {shape})", l.kind.name())));
    }
    for r in readers {
        for (eta, _) in &rewrites {
            if let Some(line) = r.lines.iter().find(|l| reads_word(l, eta)) {
                return Err(format!(
                    "[eta_shape]: `{eta}` is shaped, but [{}] reads it directly (`{line}`); {}",
                    r.label,
                    raw_read_remedy(r.ty)
                ));
            }
        }
    }
    for line in individual_parameters.iter_mut() {
        for (eta, template) in &rewrites {
            let spans = word_spans(line, eta);
            if spans.is_empty() {
                continue;
            }
            let call = template.replacen("{}", eta, 1);
            let mut out = String::with_capacity(line.len() + spans.len() * call.len());
            let mut at = 0;
            for (s, e) in spans {
                out.push_str(&line[at..s]);
                out.push_str(&call);
                at = e;
            }
            out.push_str(&line[at..]);
            *line = out;
        }
    }
    Ok(())
}

// ── `density` / `transform` on the omega line ───────────────────────────────

/// A `density KIND(ARGS)` tail on an `omega` / `block_omega` / `kappa` declaration
/// (#1716): what the ETA's distribution is. A `transform KIND(ARGS)` tail is read too, so
/// that it can be refused with the `[eta_shape]` line to write instead.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DistClause {
    /// `transform` (η ~ N, the model reads `h(η)`) rather than `density` (η itself
    /// has the density).
    pub(crate) transform: bool,
    /// The kind, lower-cased (`t`, `boxcox`, …), unchecked.
    pub(crate) kind: String,
    /// The comma-separated arguments, trimmed; empty for `kind()`.
    pub(crate) args: Vec<String>,
}

/// A `density` clause and the ETAs of the declaration it sits on.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OmegaDensityDecl {
    pub(crate) etas: Vec<String>,
    /// The names are IOV κs (a `kappa` / `block_kappa` line), not BSV ETAs.
    pub(crate) kappa: bool,
    pub(crate) kind: String,
    pub(crate) args: Vec<String>,
    /// The declaration, for messages.
    pub(crate) line: String,
}

/// The byte range `[start, end)` of a `density …(…)` / `transform …(…)` tail in a
/// `[parameters]` line, and the clause. The keyword is matched as a whole word at
/// bracket depth 0, and not in a declaration's name slot (`omega density ~ 0.1` is an
/// ETA named `density`). Only a `prior(...)` tail may follow it.
pub(crate) fn find_dist_clause(line: &str) -> Result<Option<(usize, usize, DistClause)>, String> {
    let bytes = line.as_bytes();
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut depth = 0i32;
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            _ => {}
        }
        if depth != 0 || (i > 0 && is_ident(bytes[i - 1])) {
            continue;
        }
        let Some(kw) = ["density", "transform"].into_iter().find(|kw| {
            bytes.len() >= i + kw.len()
                && bytes[i..i + kw.len()].eq_ignore_ascii_case(kw.as_bytes())
                && !bytes.get(i + kw.len()).copied().is_some_and(is_ident)
        }) else {
            continue;
        };
        // In the name slot (right after the declaration keyword), it is a name.
        let before = line[..i].trim_end();
        let prev_word =
            before.rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next().unwrap_or("");
        if before.len() == line[..i].len()
            || ["theta", "omega", "sigma", "kappa"]
                .contains(&prev_word.to_ascii_lowercase().as_str())
        {
            continue;
        }
        let bad = || {
            format!(
                "[parameters] cannot read the `{kw}` clause in `{}` — write `{kw} KIND`, or \
                 `{kw} KIND(SHAPE)` for a kind with a shape θ, e.g. \
                 `omega ETA_CL ~ 0.09 density gamma` or `density t(NU)`; \
                 `KIND()` declares the shape θ automatically",
                line.trim()
            )
        };
        let rest = &line[i + kw.len()..];
        // A kind without a shape may be written bare: `density gamma`.
        let word_end = rest
            .trim_start()
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(rest.len(), |e| e + (rest.len() - rest.trim_start().len()));
        let kind = rest[..word_end].trim();
        if kind.is_empty() || !kind.bytes().all(is_ident) {
            return Err(bad());
        }
        let after_kind = rest[word_end..].trim_start();
        if !after_kind.starts_with('(') {
            let prior_follows = after_kind.len() >= 5
                && after_kind[..5].eq_ignore_ascii_case("prior")
                && !after_kind.as_bytes().get(5).copied().is_some_and(is_ident);
            if !after_kind.is_empty() && !prior_follows {
                return Err(bad());
            }
            let end = i + kw.len() + word_end;
            let clause = DistClause {
                transform: kw == "transform",
                kind: kind.to_ascii_lowercase(),
                args: Vec::new(),
            };
            return Ok(Some((i, end, clause)));
        }
        let open_rel = rest.find('(').ok_or_else(bad)?;
        let open = i + kw.len() + open_rel;
        let mut d = 0i32;
        let mut close = None;
        for (j, &b) in bytes.iter().enumerate().skip(open) {
            match b {
                b'(' => d += 1,
                b')' => {
                    d -= 1;
                    if d == 0 {
                        close = Some(j);
                        break;
                    }
                }
                _ => {}
            }
        }
        let close = close.ok_or_else(bad)?;
        let after = line[close + 1..].trim_start();
        let prior_follows = after.len() >= 5
            && after[..5].eq_ignore_ascii_case("prior")
            && !after.as_bytes().get(5).copied().is_some_and(is_ident);
        if !after.is_empty() && !prior_follows {
            return Err(format!(
                "[parameters] the `{kw}` clause must end the declaration (only a `prior(...)` \
                 may follow it); found `{after}` after it in `{}`",
                line.trim()
            ));
        }
        let inner = line[open + 1..close].trim();
        let args = if inner.is_empty() { Vec::new() } else { split_top_level(inner) };
        // `truncated(KIND[(…)], LO, HI)` takes a kind and two bounds (numbers, `inf` or
        // θ names), read by `parse_truncated`; every other kind takes θ names.
        let truncated =
            kind.eq_ignore_ascii_case("truncated") || kind.eq_ignore_ascii_case("copula");
        if !truncated && args.iter().any(|a| a.is_empty() || !a.bytes().all(is_ident)) {
            return Err(format!(
                "[parameters] the `{kw}` clause takes θ names, comma-separated: `{}`",
                line.trim()
            ));
        }
        let clause =
            DistClause { transform: kw == "transform", kind: kind.to_ascii_lowercase(), args };
        return Ok(Some((i, close + 1, clause)));
    }
    Ok(None)
}

/// `s` split at its top-level commas (not inside parentheses), each part trimmed.
fn split_top_level(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim().to_string());
    out
}

/// A kind spec `KIND` or `KIND(SHAPES)`: its (lower-cased) name and its shape arguments,
/// `None` without parentheses.
pub(crate) fn parse_kind_spec(spec: &str) -> Option<(String, Option<Vec<String>>)> {
    let spec = spec.trim();
    match spec.find('(') {
        Some(o) => {
            let inner = spec[o + 1..].strip_suffix(')')?.trim();
            let sh = if inner.is_empty() {
                Vec::new()
            } else {
                inner.split(',').map(|a| a.trim().to_string()).collect()
            };
            Some((spec[..o].trim().to_ascii_lowercase(), Some(sh)))
        }
        None => Some((spec.to_ascii_lowercase(), None)),
    }
}

/// A `truncated(KIND[(SHAPES)], LO, HI)` clause's parts: the inner kind's name, its shape
/// arguments (`None` without parentheses), and the two bounds as written.
pub(crate) fn parse_truncated(
    args: &[String], line: &str,
) -> Result<(String, Option<Vec<String>>, String, String), String> {
    let bad = || {
        format!(
            "[parameters] `truncated` takes a distribution and two bounds, e.g. \
             `density truncated(gamma, 0.2, 5)` or `truncated(t(NU), -1, inf)`: `{}`",
            line.trim()
        )
    };
    if args.len() != 3 {
        return Err(bad());
    }
    let spec = args[0].trim();
    let (name, shapes) = match spec.find('(') {
        Some(o) => {
            let inner = spec[o + 1..].strip_suffix(')').ok_or_else(bad)?.trim();
            let sh = if inner.is_empty() {
                Vec::new()
            } else {
                inner.split(',').map(|a| a.trim().to_string()).collect()
            };
            (spec[..o].trim().to_ascii_lowercase(), Some(sh))
        }
        None => (spec.to_ascii_lowercase(), None),
    };
    if name.is_empty() || name == "truncated" {
        return Err(bad());
    }
    Ok((name, shapes, args[1].clone(), args[2].clone()))
}

/// `line` without its distribution clause, and the clause.
pub(crate) fn split_dist_clause(line: &str) -> Result<(String, Option<DistClause>), String> {
    Ok(match find_dist_clause(line)? {
        Some((s, e, c)) => (format!("{}{}", line[..s].trim_end(), &line[e..]), Some(c)),
        None => (line.to_string(), None),
    })
}

/// The random-effect names an `omega` / `block_omega` / `kappa` / `block_kappa`
/// declaration declares: whether it is a block, the names, and whether they are IOV κs.
fn declared_random_effects(line: &str) -> Option<(bool, Vec<String>, bool)> {
    let t = line.trim_start();
    let lower = t.to_ascii_lowercase();
    for (kw, kappa) in [("block_omega", false), ("block_kappa", true)] {
        if let Some(rest) = lower.strip_prefix(kw) {
            let open = rest.find('(')?;
            let close = rest.find(')')?;
            let names = t[kw.len() + open + 1..kw.len() + close]
                .split(',')
                .map(|n| n.trim().to_string())
                .collect();
            return Some((true, names, kappa));
        }
    }
    for (kw, kappa) in [("omega", false), ("kappa", true)] {
        if let Some(rest) = lower.strip_prefix(kw) {
            if !rest.starts_with(char::is_whitespace) {
                continue;
            }
            let name = t[kw.len()..]
                .trim_start()
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .next()?;
            return Some((false, vec![name.to_string()], kappa));
        }
    }
    None
}

/// The keyword of a `[parameters]` line (`theta`, `kappa`, …), lower-cased.
pub(crate) fn decl_keyword(line: &str) -> String {
    line.trim_start()
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// The message for an unknown `density` kind, listing the kinds.
pub(crate) fn unknown_density(kind: &str, line: &str) -> String {
    let kinds: Vec<&str> =
        crate::stats::eta_density::DensityKind::ALL.iter().map(|k| k.name()).collect();
    format!(
        "[parameters] unknown density `{kind}` in `{}` — the densities are {}",
        line.trim(),
        kinds.join(", ")
    )
}

/// `(sd)` / `(var)` written after a `density` clause (#2669 review, finding 13), moved in
/// front of it, where the omega parser reads it: `omega ETA ~ 0.3 density gamma (sd)` and
/// `omega ETA ~ 0.3 density t(NU) (var)` read as `omega ETA ~ 0.3 (sd) density …`. Right
/// after a bare kind that takes a shape θ (`density t (sd)`) the parentheses are its shape
/// list, so the line is left alone. `Ok(None)` when there is nothing to move.
pub(crate) fn hoist_scale_word(line: &str) -> Result<Option<String>, String> {
    use crate::stats::eta_density::DensityKind;
    let lower = line.to_ascii_lowercase();
    let mut depth = 0i32;
    for (i, b) in lower.bytes().enumerate() {
        if b == b')' {
            depth -= 1;
        }
        if b != b'(' {
            continue;
        }
        depth += 1;
        if depth != 1 {
            continue;
        }
        let Some(rel) = lower[i..].find(')') else {
            return Ok(None);
        };
        let word = lower[i + 1..i + rel].trim();
        if word != "sd" && word != "var" {
            continue;
        }
        let head = &line[..i];
        let Some((s, e, c)) = find_dist_clause(head)? else {
            continue;
        };
        let bare_no_shape = c.args.is_empty()
            && !head.trim_end().ends_with(')')
            && DensityKind::from_name(&c.kind).is_some_and(|k| k.shapes().is_empty());
        if !head[e..].trim().is_empty() || !(bare_no_shape || head.trim_end().ends_with(')')) {
            continue;
        }
        let rest = line[i + rel + 1..].trim_start();
        let sep = if rest.is_empty() { "" } else { " " };
        return Ok(Some(format!(
            "{} ({word}) {}{sep}{rest}",
            line[..s].trim_end(),
            line[s..e].trim_end()
        )));
    }
    Ok(None)
}

/// The text pre-pass for omega-line distributions (#1716), run on `[parameters]` before
/// anything parses it:
///
/// - an `(sd)` / `(var)` written after the clause moves before it
///   ([`hoist_scale_word`]), so either word order reads the same.
/// - an omega-line `transform KIND(ARGS)` or `density boxcox(λ)` is refused, naming the
///   `[eta_shape]` line to write: that block is a transform's one declarative home.
/// - `density KIND()` gets its shape θ named (`NU_<ETA>` / `LAMBDA_<ETA>`), and a
///   `theta` line is appended at [`crate::stats::eta_density::DensityKind::default_theta`].
///   The clause stays on the line, explicit, so every later parse of the text (the
///   absorption twin's included) reads the same density.
///
/// Returns the generated `[eta_shape]` lines (none since transforms left the omega line;
/// kept so the caller's splice stays one code path).
pub(crate) fn apply_omega_dist_clauses(
    parameters: &mut Vec<String>,
) -> Result<Vec<String>, String> {
    use crate::stats::eta_density::DensityKind;
    let theta_names: Vec<String> = parameters
        .iter()
        .filter(|l| decl_keyword(l) == "theta")
        .filter_map(|l| {
            l.trim_start()[5..]
                .trim_start()
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .next()
                .map(str::to_string)
        })
        .collect();
    let shape_lines: Vec<String> = Vec::new();
    let mut new_thetas = Vec::new();
    for line in parameters.iter_mut() {
        if let Some(hoisted) = hoist_scale_word(line)? {
            *line = hoisted;
        }
        // #1716: a `copula (…) ~ FAMILY()` line declares its θs here, and is rewritten
        // with their names so every later parse reads the same model.
        if decl_keyword(line) == "copula" {
            let (etas, ast) = parse_copula_line(line)?;
            // A construction over families names its θs; only a plain family's
            // `FAMILY()` declares them here.
            let (fname, args) = match &ast {
                CopulaAst::Call { name, args, apply: None }
                    if !COPULA_COMBINATORS.contains(&name.as_str()) =>
                {
                    (name.clone(), args.clone())
                }
                CopulaAst::Call { name, .. } if COPULA_COMBINATORS.contains(&name.as_str()) => {
                    continue;
                }
                _ => {
                    return Err(format!(
                        "[parameters] cannot read the copula `{}` — write `FAMILY(THETA)`, \
                         e.g. `clayton(THETA_C)`, or a construction such as `survival(…)`",
                        line.trim()
                    ))
                }
            };
            let args: Option<Vec<String>> = Some(
                args.iter()
                    .map(|a| match a {
                        CopulaAst::Word(w) => w.clone(),
                        CopulaAst::Call { .. } => String::new(),
                    })
                    .collect(),
            );
            let family = crate::stats::eta_density::copula::CopulaFamily::from_name(&fname)
                .ok_or_else(|| {
                    format!(
                        "[parameters] unknown copula family `{fname}` in `{}` — the families are {}",
                        line.trim(),
                        crate::stats::eta_density::copula::CopulaFamily::ALL
                            .iter()
                            .filter(|f| !f.elliptical())
                            .map(|f| format!("`{}`", f.name()))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
            if family.elliptical() {
                return Err(format!(
                    "[parameters] `copula (…) ~ {fname}` is elliptical: its dependence is a \
                     correlation, so it goes on a `block_omega` — `block_omega ({}) = [...] \
                     density copula({}, family = {fname}(NU))`: `{}`",
                    etas.join(", "),
                    etas.iter().map(|e| format!("{e} = normal")).collect::<Vec<_>>().join(", "),
                    line.trim()
                ));
            }
            if args.as_ref().is_none_or(|a| a.is_empty()) && !family.params(etas.len()).is_empty() {
                let names = auto_copula_thetas(
                    family,
                    etas.len(),
                    &etas[0],
                    &theta_names,
                    &mut new_thetas,
                    line,
                )?;
                *line = format!("  copula ({}) ~ {fname}({})", etas.join(", "), names.join(", "));
            }
            continue;
        }
        let Some((s, e, clause)) = find_dist_clause(line)? else {
            continue;
        };
        let kw = if clause.transform { "transform" } else { "density" };
        let Some((_, etas, _)) = declared_random_effects(line) else {
            return Err(format!(
                "[parameters] a `{kw}` clause belongs on an `omega`, `block_omega`, `kappa` or \
                 `block_kappa` declaration: `{}`",
                line.trim()
            ));
        };
        // One declarative home for a shape transform (#1721 review): `[eta_shape]`, the
        // syntax agreed on #1716. The omega-line `transform` and the `density boxcox` alias
        // (on its latent scale the same model) would be a third and fourth spelling.
        if clause.transform || clause.kind == "boxcox" {
            return Err(format!(
                "[parameters] a shape transform is declared in [eta_shape] — `{} ~ {}({})` — \
                 not on the omega line: `{}`",
                etas.first().map_or("ETA", |e| e.as_str()),
                clause.kind,
                clause.args.join(", "),
                line.trim()
            ));
        }
        if clause.kind == "copula" {
            let specs = named_copula_margins(&clause.args, &etas, line)?;
            let mut rewritten = Vec::new();
            let mut changed = false;
            for (spec, eta) in specs.iter().zip(&etas) {
                let (name, shapes) = parse_kind_spec(spec).ok_or_else(|| {
                    format!(
                        "[parameters] cannot read the copula margin `{spec}`: `{}`",
                        line.trim()
                    )
                })?;
                let kind =
                    DensityKind::from_name(&name).ok_or_else(|| unknown_density(&name, line))?;
                if kind.shapes().is_empty() || shapes.as_ref().is_some_and(|v| !v.is_empty()) {
                    rewritten.push(format!("{eta} = {spec}"));
                    continue;
                }
                let mut names = Vec::new();
                for sp in kind.shapes() {
                    let n = format!("{}_{eta}", sp.prefix);
                    if theta_names.contains(&n) {
                        return Err(format!(
                            "[parameters] the copula margin `{name}()` would declare θ `{n}`, \
                             which [parameters] already declares — name it: `{}`",
                            line.trim()
                        ));
                    }
                    new_thetas.push(format!("theta {n}({}, {}, {})", sp.init, sp.lower, sp.upper));
                    names.push(n);
                }
                rewritten.push(format!("{eta} = {name}({})", names.join(", ")));
                changed = true;
            }
            // The block's `family = …` (#1716): only an elliptical family has its
            // dependence in Ω; `family = t()` declares its ν.
            if let (Some(fam), _) = split_copula_family(&clause.args) {
                let (fname, fargs) = parse_kind_spec(&fam).ok_or_else(|| {
                    format!("[parameters] cannot read the copula family `{fam}`: `{}`", line.trim())
                })?;
                let family = crate::stats::eta_density::copula::CopulaFamily::from_name(&fname)
                    .filter(|f| f.elliptical())
                    .ok_or_else(|| {
                        format!(
                            "[parameters] `family = {fname}` on a `block_omega` copula: a block \
                             carries a correlation, so it takes an elliptical family (`t(NU)`, or \
                             none for the Gaussian); a non-elliptical copula joins ETAs on their \
                             own `omega` lines — `copula ({}) ~ {fname}(THETA)`: `{}`",
                            etas.join(", "),
                            line.trim()
                        )
                    })?;
                let fnames = match fargs {
                    Some(a) if !a.is_empty() => a,
                    _ => {
                        changed = true;
                        auto_copula_thetas(
                            family,
                            etas.len(),
                            &etas[0],
                            &theta_names,
                            &mut new_thetas,
                            line,
                        )?
                    }
                };
                rewritten.push(format!("family = {fname}({})", fnames.join(", ")));
            }
            if changed {
                *line = format!(
                    "{} density copula({}){}",
                    line[..s].trim_end(),
                    rewritten.join(", "),
                    &line[e..]
                );
            }
            continue;
        }
        if clause.kind == "truncated" {
            let (name, shapes, lo, hi) = parse_truncated(&clause.args, line)?;
            let kind = DensityKind::from_name(&name).ok_or_else(|| unknown_density(&name, line))?;
            if kind.shapes().is_empty() || shapes.as_ref().is_some_and(|v| !v.is_empty()) {
                continue;
            }
            let mut names = Vec::new();
            for sp in kind.shapes() {
                let n = format!("{}_{}", sp.prefix, etas[0]);
                if theta_names.contains(&n) {
                    return Err(format!(
                        "[parameters] `density truncated({name}(), …)` would declare θ `{n}`, \
                         which [parameters] already declares — name it inside the parentheses: \
                         `{}`",
                        line.trim()
                    ));
                }
                new_thetas.push(format!("theta {n}({}, {}, {})", sp.init, sp.lower, sp.upper));
                names.push(n);
            }
            *line = format!(
                "{} density truncated({name}({}), {lo}, {hi}){}",
                line[..s].trim_end(),
                names.join(", "),
                &line[e..]
            );
            continue;
        }
        let kind = DensityKind::from_name(&clause.kind)
            .ok_or_else(|| unknown_density(&clause.kind, line))?;
        let specs = kind.shapes();
        if specs.is_empty() || !clause.args.is_empty() {
            continue;
        }
        let names: Vec<String> =
            specs.iter().map(|sp| format!("{}_{}", sp.prefix, etas[0])).collect();
        for (name, sp) in names.iter().zip(specs) {
            let (init, lo, hi) = (sp.init, sp.lower, sp.upper);
            if theta_names.contains(name)
                || new_thetas.iter().any(|t: &String| t.contains(&format!(" {name}(")))
            {
                return Err(format!(
                    "[parameters] `density {}()` would declare θ `{name}`, which [parameters] \
                     already declares — name it inside the parentheses: `{}`",
                    clause.kind,
                    line.trim()
                ));
            }
            new_thetas.push(format!("theta {name}({init}, {lo}, {hi})"));
        }
        let _ = &names;
        *line = format!(
            "{} density {}({}){}",
            line[..s].trim_end(),
            clause.kind,
            names.join(", "),
            &line[e..]
        );
    }
    parameters.extend(new_thetas);
    Ok(shape_lines)
}

/// The right-hand side of a `copula` line (#1716), as written: a call `NAME(ARGS)` with an
/// optional applied list `(…)` (a nested node's children), or a bare word (a θ, an ETA).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CopulaAst {
    Call { name: String, args: Vec<CopulaAst>, apply: Option<Vec<CopulaAst>> },
    Word(String),
}

/// The constructions a `copula` line composes from families.
pub(crate) const COPULA_COMBINATORS: [&str; 8] = [
    "survival",
    "rotated90",
    "rotated180",
    "rotated270",
    "khoudraji",
    "liebscher",
    "nested",
    "weights",
];

/// Parse a copula spec: `word`, `name(args)`, or `name(args)(applied)`.
pub(crate) fn parse_copula_ast(s: &str) -> Option<CopulaAst> {
    let s = s.trim();
    let Some(open) = s.find('(') else {
        return (!s.is_empty()).then(|| CopulaAst::Word(s.to_string()));
    };
    let name = s[..open].trim().to_ascii_lowercase();
    // The matching close of the first group.
    let mut depth = 0i32;
    let mut close = None;
    for (i, ch) in s[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    let list = |inner: &str| -> Option<Vec<CopulaAst>> {
        let inner = inner.trim();
        if inner.is_empty() {
            return Some(Vec::new());
        }
        split_top_level(inner).iter().map(|a| parse_copula_ast(a)).collect()
    };
    let args = list(&s[open + 1..close])?;
    let rest = s[close + 1..].trim();
    let apply = if rest.is_empty() {
        None
    } else {
        Some(list(rest.strip_prefix('(')?.strip_suffix(')')?)?)
    };
    Some(CopulaAst::Call { name, args, apply })
}

/// A `copula (ETA_A, ETA_B, …) ~ FAMILY(ARGS)` line of `[parameters]` (#1716): a
/// non-elliptical copula joining ETAs declared on their own `omega` lines, each with its
/// own margin (its `density`, or the Gaussian).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CopulaDecl {
    pub(crate) etas: Vec<String>,
    /// The copula, a family or a construction over families.
    pub(crate) spec: CopulaAst,
    pub(crate) line: String,
}

/// Read one `copula (…) ~ FAMILY(…)` line; `args` is `None` for `FAMILY()`, which
/// declares its θs.
fn parse_copula_line(line: &str) -> Result<(Vec<String>, CopulaAst), String> {
    let bad = || {
        format!(
            "[parameters] cannot read the copula line `{}` — write \
             `copula (ETA_A, ETA_B) ~ FAMILY(THETA)`, e.g. `copula (ETA_CL, ETA_V) ~ clayton(THETA_C)`, \
             or `FAMILY()` to declare its θ",
            line.trim()
        )
    };
    let rest = line.trim_start()[6..].trim_start();
    let rest = rest.strip_prefix('(').ok_or_else(bad)?;
    let close = rest.find(')').ok_or_else(bad)?;
    let etas: Vec<String> = rest[..close].split(',').map(|e| e.trim().to_string()).collect();
    if etas.len() < 2 || etas.iter().any(|e| e.is_empty()) {
        return Err(format!("[parameters] a copula joins at least two ETAs: `{}`", line.trim()));
    }
    let rest = rest[close + 1..].trim_start();
    let spec = rest.strip_prefix('~').ok_or_else(bad)?.trim();
    let ast = parse_copula_ast(spec).ok_or_else(bad)?;
    Ok((etas, ast))
}

/// Declare a copula family's θs (`FAMILY()`): `{PREFIX}_COP_{first ETA}`, at the
/// family's init and bounds for a group of `d`.
fn auto_copula_thetas(
    family: crate::stats::eta_density::copula::CopulaFamily, d: usize, first: &str,
    theta_names: &[String], new_thetas: &mut Vec<String>, line: &str,
) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    for p in family.params(d) {
        let n = format!("{}_COP_{first}", p.prefix);
        if theta_names.contains(&n) {
            return Err(format!(
                "[parameters] the copula `{}()` would declare θ `{n}`, which [parameters] \
                 already declares — name it: `{}`",
                family.name(),
                line.trim()
            ));
        }
        new_thetas.push(format!("theta {n}({}, {}, {})", p.init, p.lower, p.upper));
        names.push(n);
    }
    Ok(names)
}

/// Every `copula (…) ~ FAMILY(…)` line, read after [`apply_omega_dist_clauses`] has named
/// its θs.
pub(crate) fn copula_decls(parameters: &[String]) -> Result<Vec<CopulaDecl>, String> {
    let mut out = Vec::new();
    for line in parameters {
        if decl_keyword(line) != "copula" {
            continue;
        }
        let (etas, spec) = parse_copula_line(line)?;
        out.push(CopulaDecl { etas, spec, line: line.trim().to_string() });
    }
    Ok(out)
}

/// The `family = FAMILY(…)` argument of a block `density copula(…)` (#1716), and the
/// margins without it. `None` is the Gaussian copula.
pub(crate) fn split_copula_family(args: &[String]) -> (Option<String>, Vec<String>) {
    let mut fam = None;
    let mut rest = Vec::new();
    for a in args {
        match a.split_once('=') {
            Some((k, v)) if k.trim().eq_ignore_ascii_case("family") => {
                fam = Some(v.trim().to_string())
            }
            _ => rest.push(a.clone()),
        }
    }
    (fam, rest)
}

/// A `copula(ETA_A = KIND, ETA_B = KIND(…), …)` clause's margins, in the block's ETA
/// order. The margins are named, not positional, so reordering a `block_omega` cannot
/// silently re-bind them (#1721 review): every ETA of the block must be named exactly once.
pub(crate) fn named_copula_margins(
    args: &[String], etas: &[String], line: &str,
) -> Result<Vec<String>, String> {
    let mut by_eta: Vec<Option<String>> = vec![None; etas.len()];
    let (_, margins) = split_copula_family(args);
    for a in &margins {
        let Some((name, spec)) = a.split_once('=') else {
            return Err(format!(
                "[parameters] copula margins are named — `copula({} = gamma, …)` — so a \
                 reordered block cannot re-bind them; `{a}` names no ETA: `{}`",
                etas.first().map_or("ETA", |e| e.as_str()),
                line.trim()
            ));
        };
        let name = name.trim();
        let Some(k) = etas.iter().position(|e| e.eq_ignore_ascii_case(name)) else {
            return Err(format!(
                "[parameters] the copula margin `{name}` is not an ETA of this block ({}): `{}`",
                etas.join(", "),
                line.trim()
            ));
        };
        if by_eta[k].replace(spec.trim().to_string()).is_some() {
            return Err(format!("[parameters] the copula names `{name}` twice: `{}`", line.trim()));
        }
    }
    by_eta
        .into_iter()
        .zip(etas)
        .map(|(m, e)| {
            m.ok_or_else(|| {
                format!(
                    "[parameters] the copula gives `{e}` no margin; name every ETA of the \
                     block: `{}`",
                    line.trim()
                )
            })
        })
        .collect()
}

/// Every `density` clause in `[parameters]`, with the ETAs of its declaration. Run after
/// [`apply_omega_dist_clauses`], so a `transform` is gone and every argument is named.
pub(crate) fn omega_density_decls(parameters: &[String]) -> Result<Vec<OmegaDensityDecl>, String> {
    let mut out = Vec::new();
    for line in parameters {
        let Some((_, _, clause)) = find_dist_clause(line)? else {
            continue;
        };
        if clause.transform {
            continue;
        }
        if let Some((_, etas, kappa)) = declared_random_effects(line) {
            out.push(OmegaDensityDecl {
                etas,
                kappa,
                kind: clause.kind,
                args: clause.args,
                line: line.trim().to_string(),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "eta_shape_tests.rs"]
mod tests;
