//! Simulation back-ends beyond the basic forward pass.
//!
//! Houses the state-reactive ("adaptive" / feedback) dosing machinery for issue
//! #391. The [`adaptive`] module holds the controller vocabulary; [`adaptive_control`]
//! compiles a declarative `[adaptive_dosing]` block into a controller, and
//! `adaptive_audit` replays its decisions from the log (#947 C1); the reactive
//! driver lives in [`crate::ode::predictions`] and the public
//! [`crate::api::simulate_adaptive`] entry point wraps it.

pub mod adaptive {
    #[allow(unused_imports)]
    pub(crate) use ferx_model::sim::adaptive::*;
    pub use ferx_model::sim::adaptive::{
        AdaptiveAction, AdaptiveDosingSpec, AdaptiveReference, AdaptiveRoute, AdaptiveRule,
        AdaptiveRun, AdaptiveSubjectMetrics, Comparison, ControllerCtx, DecisionCovariates,
        DecisionLogEntry, DecisionOutcome, DoseAction, DoseKnowledge, DoseLedgerEntry, DoseStep,
        DoseValue, IntervalStep, MonitorSpec, ObserveMode, ObservedSignal,
    };

    /// The baseline `pk` each `((draw, sim, rep), subject id)` handed the reactive driver
    /// and its frozen replay, for the test that re-derives it (#947 C3). Per thread: the
    /// run loop is serial, so a test sees only its own runs.
    #[cfg(test)]
    pub(crate) type BaselinePkSeen =
        Vec<((usize, usize, usize), String, [f64; crate::types::MAX_PK_PARAMS])>;
    #[cfg(test)]
    thread_local! {
        pub(crate) static BASELINE_PK_SEEN: std::cell::RefCell<BaselinePkSeen> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Record a run's baseline `pk` into `BASELINE_PK_SEEN` under test; a no-op otherwise.
    /// It lives here, in ferx-core, because `ferx-model`'s `cfg(test)` is off when
    /// ferx-core's tests build, and `api/adaptive.rs` must carry no `#[cfg(test)]` (a
    /// source scan in `non_fit_diagnostics_tests` counts that whole file).
    #[cfg_attr(not(test), allow(unused_variables))]
    #[inline]
    pub(crate) fn note_baseline_pk(
        cell: (usize, usize, usize), id: &str, pk: &crate::types::PkParams,
    ) {
        #[cfg(test)]
        BASELINE_PK_SEEN.with(|s| s.borrow_mut().push((cell, id.to_string(), pk.values)));
    }
}
pub(crate) mod adaptive_audit;
pub mod adaptive_control;
