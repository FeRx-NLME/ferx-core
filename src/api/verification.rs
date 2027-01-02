//! The verification table of a run (#948): one row per check, on every run described by a
//! [`RunSpec`](super::RunSpec).

/// What a [`VerificationRow`] checked or recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerificationCheck {
    /// The SHA-256 of the run-spec file.
    SpecHash,
    /// The SHA-256 of the model file.
    ModelHash,
    /// An argument that replaced a value of the run spec, or a default. The key is the
    /// option's name in the spec.
    Override(String),
}

impl VerificationCheck {
    /// Every kind of row, as the documentation lists them.
    pub(crate) const KINDS: [&'static str; 3] = ["spec_hash", "model_hash", "override:<key>"];

    /// The kind of this row, one of [`KINDS`](Self::KINDS).
    fn kind(&self) -> &'static str {
        match self {
            Self::SpecHash => Self::KINDS[0],
            Self::ModelHash => Self::KINDS[1],
            Self::Override(_) => Self::KINDS[2],
        }
    }
}

/// The table's `check` column: the kind, with the key filled in.
impl std::fmt::Display for VerificationCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Override(key) => write!(f, "override:{key}"),
            other => f.write_str(other.kind()),
        }
    }
}

/// One row of the verification table. A column that does not apply to a check is `None`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct VerificationRow {
    /// The part of the run the row is about: `spec`, `model` or `run`.
    pub component: String,
    /// The file the row is about.
    pub source_file: String,
    /// What was checked.
    pub check: VerificationCheck,
    /// The compared variable, for a check of numbers.
    pub variable: Option<String>,
    /// How many values were compared.
    pub n_compared: Option<usize>,
    /// The largest absolute difference.
    pub worst_abs: Option<f64>,
    /// The largest relative difference.
    pub worst_rel: Option<f64>,
    /// Where the largest difference sits (subject, time, compartment or state).
    pub worst_at: Option<String>,
    /// The largest difference the check accepts.
    pub bound: Option<f64>,
    /// The expected value of a check of text: the replaced value of an override.
    pub expected: Option<String>,
    /// The value found: the hash of a file, or the argument of an override.
    pub found: Option<String>,
    /// The verdict; `None` on a row that records a value and compares nothing.
    pub passed: Option<bool>,
}

impl VerificationRow {
    /// A row that records `found` and compares nothing.
    pub(super) fn recorded(
        component: &str, source_file: &str, check: VerificationCheck, expected: Option<String>,
        found: String,
    ) -> Self {
        Self {
            component: component.to_string(),
            source_file: source_file.to_string(),
            check,
            variable: None,
            n_compared: None,
            worst_abs: None,
            worst_rel: None,
            worst_at: None,
            bound: None,
            expected,
            found: Some(found),
            passed: None,
        }
    }
}
