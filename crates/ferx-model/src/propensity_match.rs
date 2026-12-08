/// How drawn etas are reassigned to subjects per replicate. See the module docs.
/// Serialised as its [`MatchMethod::label`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MatchMethod {
    /// Global minimum total Mahalanobis distance (linear assignment).
    /// `MatchIt(method = "optimal")`. Recommended default.
    Optimal,
    /// Greedy nearest-neighbour in subject order, 1:1 without replacement.
    /// `MatchIt(method = "nearest", distance = "mahalanobis")`.
    Nearest,
    /// Pair by Mahalanobis-norm rank (k-th order statistic to k-th).
    Rank,
}

impl MatchMethod {
    /// Every method, in declaration order.
    pub const ALL: [MatchMethod; 3] =
        [MatchMethod::Optimal, MatchMethod::Nearest, MatchMethod::Rank];

    /// The method's `[fit_options] npde_match` spelling, also the one the fit YAML and
    /// `.fitrx` record (#3388).
    pub fn label(self) -> &'static str {
        match self {
            MatchMethod::Optimal => "optimal",
            MatchMethod::Nearest => "nearest",
            MatchMethod::Rank => "rank",
        }
    }
}

/// The inverse of [`MatchMethod::label`], case-insensitive. The `Err` is the
/// unrecognised text.
impl std::str::FromStr for MatchMethod {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        MatchMethod::ALL.into_iter().find(|m| m.label().eq_ignore_ascii_case(s)).ok_or(s.into())
    }
}
