//! Constructors ferx-core needs for `#[non_exhaustive]` types of this crate. They exist for
//! ferx-core's own users; across the crate boundary they would also stop ferx-core from
//! building the values it produces. Not re-exported by ferx-core, so not public API.
use crate::types::{
    SeqMapAssayError, SeqMapEstimate, SeqMapGroup, SeqMapResult, SeqMapSubject, SeqMapVariance,
    ViResult,
};

/// Every field of [`ViResult`], as a plain struct.
pub struct ViResultParts {
    pub neg_two_elbo: f64,
    pub data_term: f64,
    pub kl_term: f64,
    pub n_iterations: usize,
    pub converged: bool,
    pub family: String,
    pub n_mc_samples: usize,
    pub kl: String,
    pub n_kl_fallback_subjects: usize,
    pub elbo_trace: Vec<f64>,
    pub objective_trace: Vec<f64>,
    pub eta_means: Vec<Vec<f64>>,
    pub kappa_means: Vec<Vec<Vec<f64>>>,
    pub eta_covs: Vec<Vec<Vec<f64>>>,
    pub n_fd_subjects: usize,
    pub elbo_tightness_ratio: f64,
    pub superseded_by: Option<String>,
}

/// A [`ViResult`] from its fields.
pub fn vi_result(p: ViResultParts) -> ViResult {
    ViResult {
        neg_two_elbo: p.neg_two_elbo,
        data_term: p.data_term,
        kl_term: p.kl_term,
        n_iterations: p.n_iterations,
        converged: p.converged,
        family: p.family,
        n_mc_samples: p.n_mc_samples,
        kl: p.kl,
        n_kl_fallback_subjects: p.n_kl_fallback_subjects,
        elbo_trace: p.elbo_trace,
        objective_trace: p.objective_trace,
        eta_means: p.eta_means,
        kappa_means: p.kappa_means,
        eta_covs: p.eta_covs,
        n_fd_subjects: p.n_fd_subjects,
        elbo_tightness_ratio: p.elbo_tightness_ratio,
        superseded_by: p.superseded_by,
    }
}

/// Every field of [`SeqMapSubject`], as a plain struct.
pub struct SeqMapSubjectParts {
    pub id: String,
    pub obs_time: Vec<f64>,
    pub dv: Vec<f64>,
    pub group: Vec<usize>,
    pub forecast_ipred: Vec<f64>,
    pub ofv_term: Vec<f64>,
    pub group_etas: Vec<Vec<f64>>,
}

/// A [`SeqMapSubject`] from its fields.
pub fn seqmap_subject(p: SeqMapSubjectParts) -> SeqMapSubject {
    SeqMapSubject {
        id: p.id,
        obs_time: p.obs_time,
        dv: p.dv,
        group: p.group,
        forecast_ipred: p.forecast_ipred,
        ofv_term: p.ofv_term,
        group_etas: p.group_etas,
    }
}

/// Every field of [`SeqMapResult`], as a plain struct.
pub struct SeqMapResultParts {
    pub group_rule: SeqMapGroup,
    pub censor_covariates: bool,
    pub variance_at: SeqMapVariance,
    pub assay_error: Option<SeqMapAssayError>,
    pub likelihood_weight: f64,
    pub predictive_variance: bool,
    pub estimate: SeqMapEstimate,
    pub score: f64,
    pub neg2ll: Option<f64>,
    pub subjects: Vec<SeqMapSubject>,
}

/// A [`SeqMapResult`] from its fields.
pub fn seqmap_result(p: SeqMapResultParts) -> SeqMapResult {
    SeqMapResult {
        group_rule: p.group_rule,
        censor_covariates: p.censor_covariates,
        variance_at: p.variance_at,
        assay_error: p.assay_error,
        likelihood_weight: p.likelihood_weight,
        predictive_variance: p.predictive_variance,
        estimate: p.estimate,
        score: p.score,
        neg2ll: p.neg2ll,
        subjects: p.subjects,
    }
}
