//! The moves of `saem_kernel = ferx`, `nonmem` or one's own list, one after another.
//!
//! Each leaves the posterior of the iteration's parameters as it is, so their sequence does, in any
//! order and number. Some read more than the parameters: the walks' scales and what [`Past`] keeps
//! follow the chain's past, and that ever less.

use crate::estimation::saem::{
    mh_steps, mh_steps_componentwise, rm_scale_update, MhScratch, MH_CW_SCALE_MAX, MH_CW_SCALE_MIN,
};
#[rustfmt::skip]
use crate::estimation::saem_hmc::{
    from_population, independence, jump, trajectory, transition, Chain, Posterior, Target, Trajectory,
};
use crate::estimation::saem_levels as levels;
use crate::estimation::saem_nuts::nuts;
use crate::types::{SaemKernel, SaemMove};
use ferx_model::dist::StandardNormal;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use rand::seq::index::sample;
use rand::{Rng, RngExt};
use std::sync::{Mutex, PoisonError};

/// The random walks' scales for one subject, and how often they run where hmc cannot.
pub(crate) struct Walk<'a> {
    pub(crate) scale: f64,
    pub(crate) of_block: Option<&'a [f64]>,
    pub(crate) each: &'a [f64],
    pub(crate) sd: &'a [f64],
    /// A κ vector per occasion, for their place.
    pub(crate) cells: &'a [Vec<f64>],
    pub(crate) instead: (usize, usize),
}

/// What a subject's moves did.
pub(crate) struct Done {
    /// Accepted and made, per entry of the set.
    pub(crate) rates: Vec<(usize, usize)>,
    /// Of the block walk, and per effect of the sweeps with their number.
    pub(crate) block: (usize, usize),
    pub(crate) each: (Vec<usize>, usize),
    /// Whether a move at the mode ([`SaemMove::at_mode`]) moved the chain; none where none could
    /// be made.
    pub(crate) hmc: Option<bool>,
    /// The random walk took such a move's place.
    pub(crate) walked: bool,
}

/// The sum and the squares of a chain's draws of `φ`, the η on a scale that stays when the M-step
/// moves the typical values, with the κ; and the scales of `subset`'s walks, each with the number of
/// proposals it has been in, per size and effect.
#[derive(Default)]
pub(crate) struct Past {
    n: f64,
    sum: DVector<f64>,
    squares: DMatrix<f64>,
    shift: DVector<f64>,
    last: Vec<f64>,
    scales: Vec<(f64, usize)>,
}

impl Past {
    /// The M-step took from the η what it gave to their typical values. `eta` is what it left, not
    /// the chain's state: a mixture's move between classes comes after, and a proposal made from it
    /// would depend on where the chain is.
    fn follow(&mut self, eta: &[f64]) {
        for (j, (last, now)) in self.last.iter().zip(eta).enumerate() {
            self.shift[j] += last - now;
        }
    }

    fn keep(&mut self, z: &[f64]) {
        if self.last.is_empty() {
            let d = z.len();
            (self.sum, self.shift) = (DVector::zeros(d), DVector::zeros(d));
            self.squares = DMatrix::zeros(d, d);
        }
        let phi = DVector::from_column_slice(z) + &self.shift;
        self.squares.ger(1.0, &phi, &phi, 1.0);
        self.sum += phi;
        self.n += 1.0;
        self.last = z.to_vec();
    }

    /// One sweep of saemix's third kernel (Comets, Lavenu & Lavielle 2017): for each effect a
    /// random walk on it and others drawn at random, as many in all as this iteration's size, 2 to
    /// all in turn. Each effect has a step per size, adapted towards 40 % acceptance by the
    /// Robbins-Monro rule of the other walks, whose gain dies out. Returns how many were accepted.
    fn subsets(
        &mut self, chain: &mut Chain, target: &Target<'_>, walk: &Walk<'_>, rng: &mut impl Rng,
    ) -> usize {
        let q = target.model.n_eta;
        let size = if q < 2 { q } else { 2 + self.n as usize % (q - 1) };
        self.scales.resize(q * q, (0.0, 0));
        let mut accepted = 0;
        for j in 0..q {
            let mut members = vec![j];
            let others = sample(rng, q - 1, size - 1).into_iter();
            members.extend(others.map(|i| i + usize::from(i >= j)));
            let mut z = chain.z.clone();
            for &m in &members {
                let (scale, made) = &mut self.scales[(size - 1) * q + m];
                if *made == 0 {
                    *scale = walk.each[m];
                }
                z[m] += *scale * walk.sd[m] * rng.sample::<f64, _>(StandardNormal);
            }
            let nll = target.nll(&z);
            // A NaN is no `<`, so it rejects.
            let moved = rng.random::<f64>().pln() < chain.nll - nll;
            if moved {
                *chain = Chain { z, nll, at: None };
            }
            let rate = f64::from(u8::from(moved));
            for &m in &members {
                let (scale, made) = &mut self.scales[(size - 1) * q + m];
                *made += 1;
                let (lo, hi) = (MH_CW_SCALE_MIN, MH_CW_SCALE_MAX);
                *scale = rm_scale_update(*scale, rate, 0.40, *made, lo, hi);
            }
            accepted += usize::from(moved);
        }
        accepted
    }

    /// Mean and Cholesky factor of the covariance, once that has full rank.
    fn normal(&self) -> Option<(DVector<f64>, DMatrix<f64>)> {
        if self.n <= self.sum.len() as f64 {
            return None;
        }
        let mean = &self.sum / self.n;
        let covariance = &self.squares / self.n - &mean * mean.transpose();
        Some((mean - &self.shift, covariance.cholesky()?.l()))
    }

    /// One proposal from that normal, by its Metropolis ratio.
    fn propose(&self, chain: &mut Chain, target: &Target<'_>, rng: &mut impl Rng) -> bool {
        let Some((mean, l)) = self.normal() else { return false };
        let x = DVector::from_fn(mean.len(), |_, _| rng.sample::<f64, _>(StandardNormal));
        let z = (&mean + &l * &x).as_slice().to_vec();
        let Some(was) = l.solve_lower_triangular(&(DVector::from_column_slice(&chain.z) - mean))
        else {
            return false;
        };
        let nll = target.nll(&z);
        let gain = (chain.nll - 0.5 * was.norm_squared()) - (nll - 0.5 * x.norm_squared());
        // A NaN is no `<`, so it rejects.
        let moved = rng.random::<f64>().pln() < gain;
        if moved {
            *chain = Chain { z, nll, at: None };
        }
        moved
    }
}

/// Whether the set walks: with occasion effects, their own step then runs too.
pub(crate) fn walks(set: SaemKernel) -> bool {
    set.has(SaemMove::RandomWalk) || set.has(SaemMove::Componentwise) || set.has(SaemMove::Subset)
}

/// Whether the set has a move that reads the chain's [`Past`].
pub(crate) fn remembers(set: SaemKernel) -> bool {
    set.has(SaemMove::Past) || set.has(SaemMove::Subset)
}

/// Whether a move takes the chain's value with its gradient, so needs none from before.
pub(crate) fn takes_its_own_value(of: SaemMove) -> bool {
    matches!(of, SaemMove::Hmc | SaemMove::Nuts | SaemMove::Mala)
}

/// Whether the set has only proposals that do not depend on where a chain is: none is accepted
/// where the data are rich.
pub(crate) fn stands_still(set: SaemKernel) -> bool {
    !set.moves().is_empty() && !walks(set) && !set.at_mode()
}

/// So many proposals of the block walk and sweeps of the componentwise one; how many were accepted.
fn stroll(
    chain: &mut Chain, done: &mut Done, target: &Target<'_>, walk: &Walk<'_>,
    (blocks, sweeps): (usize, usize), scratch: &mut MhScratch, rng: &mut impl Rng,
) -> usize {
    let Target { model, subject, theta, omega, sigma, schedule, .. } = *target;
    let (mut eta, mut kappas) = (vec![0.0; model.n_eta], walk.cells.to_vec());
    levels::set_state(model, subject, &chain.z, &mut eta, &mut kappas);
    let with = target.omega_iov.map(|iov| (kappas.as_slice(), iov));
    let (mut nll, mut accepted) = (chain.nll, 0);
    if blocks > 0 {
        #[rustfmt::skip]
        let (n, new) = mh_steps(
            &mut eta, nll, subject, model, theta, omega, sigma, walk.scale, walk.of_block, rng,
            blocks, scratch, schedule, with,
        );
        (nll, accepted) = (new, n);
        done.block = (done.block.0 + n, done.block.1 + blocks);
    }
    if sweeps > 0 {
        #[rustfmt::skip]
        let (per, _, new) = mh_steps_componentwise(
            &mut eta, nll, subject, model, theta, omega, sigma, walk.each, walk.sd, rng, sweeps,
            scratch, schedule, with,
        );
        nll = new;
        accepted += per.iter().sum::<usize>();
        done.each.0.iter_mut().zip(per).for_each(|(sum, n)| *sum += n);
        done.each.1 += sweeps;
    }
    if accepted > 0 {
        *chain = Chain { z: levels::chain_z(model, subject, &eta, &kappas), nll, at: None };
    }
    accepted
}

/// The moves of `set` for one chain. `eta` is the chain's η as the M-step left it ([`Past`]).
pub(crate) fn run(
    set: SaemKernel, chain: &mut Chain, at: Option<&Posterior>, target: &Target<'_>,
    walk: &Walk<'_>, past: Option<&Mutex<Past>>, eta: &[f64], scratch: &mut MhScratch,
    rng: &mut impl Rng,
) -> Done {
    // In a test build every fit checks the value a move's ratio starts from. A transition without
    // a kept gradient takes its own.
    #[cfg(test)]
    if !matches!(set.moves().first(), Some(&(of, _)) if takes_its_own_value(of)) {
        let now = target.nll(&chain.z);
        assert!(
            !crate::estimation::saem_hmc::possible(now) || (chain.nll - now).abs() < 1e-4,
            "the chain's value {} is not the one at its state {now}",
            chain.nll
        );
    }
    let n_eta = target.model.n_eta;
    let mut done = Done {
        rates: Vec::with_capacity(set.moves().len()),
        block: (0, 0),
        each: (vec![0; n_eta], 0),
        hmc: None,
        walked: false,
    };
    let mut past = past.map(|p| p.lock().unwrap_or_else(PoisonError::into_inner));
    if let Some(past) = &mut past {
        past.follow(eta);
    }
    for &(of, times) in set.moves() {
        let times = usize::from(times);
        let rate = match of {
            SaemMove::Population => {
                ((0..times).filter(|_| from_population(chain, target, rng)).count(), times)
            }
            SaemMove::Jump => match at.filter(|p| !p.others.is_empty()) {
                Some(p) => ((0..times).filter(|_| jump(chain, p, target, rng)).count(), times),
                None => (0, 0),
            },
            SaemMove::Past => {
                let past = past.as_deref();
                let of = |_: &usize| past.is_some_and(|p| p.propose(chain, target, rng));
                ((0..times).filter(of).count(), times)
            }
            SaemMove::RandomWalk => {
                (stroll(chain, &mut done, target, walk, (times, 0), scratch, rng), times)
            }
            SaemMove::Componentwise => {
                (stroll(chain, &mut done, target, walk, (0, times), scratch, rng), times * n_eta)
            }
            SaemMove::Subset => {
                let sweeps = past.as_deref_mut().map(|p| {
                    (0..times).map(|_| p.subsets(chain, target, walk, rng)).sum::<usize>()
                });
                (sweeps.unwrap_or(0), times * n_eta)
            }
            SaemMove::Hmc | SaemMove::Imh | SaemMove::Nuts | SaemMove::Mala => {
                let mut rate = (0, 0);
                for _ in 0..times {
                    let moved = at.and_then(|p| match of {
                        SaemMove::Imh => p.laplace.then(|| independence(chain, p, target, rng)),
                        SaemMove::Nuts => nuts(chain, &p.l, target, rng),
                        SaemMove::Mala => {
                            let along = Trajectory::langevin(chain.z.len());
                            trajectory(chain, &p.l, target, along, rng)
                        }
                        _ => transition(chain, &p.l, target, rng),
                    });
                    match moved {
                        Some(moved) => {
                            rate = (rate.0 + usize::from(moved), rate.1 + 1);
                            done.hmc = Some(moved || done.hmc == Some(true));
                        }
                        None => {
                            stroll(chain, &mut done, target, walk, walk.instead, scratch, rng);
                            done.walked = true;
                            break;
                        }
                    }
                }
                rate
            }
        };
        done.rates.push(rate);
    }
    if let Some(past) = &mut past {
        past.keep(&chain.z);
    }
    done
}

#[cfg(test)]
#[path = "saem_moves_tests.rs"]
mod tests;
