//! A density of one variable, tabulated: `exp(−U)` at nodes, linear in between, with its distribution
//! function and the inverse of it.

use ferx_model::math::PortableMath;

/// The nodes of a table: half spread under the prior, half about the mode.
const NODES: usize = 24;

/// How far `U` can lie above the table's lowest node before it counts as this far: the density's
/// floor `e⁻²⁵` keeps every cell inside the table within reach of a move.
pub(super) const DEPTH: f64 = 25.0;

/// `U` at the nodes `x` of a line or a curve.
#[derive(Clone)]
pub(super) struct Table {
    x: Vec<f64>,
    u: Vec<f64>,
}

impl Table {
    /// Through given nodes, ascending. `None` for fewer than two.
    pub(super) fn through(x: Vec<f64>, u: Vec<f64>) -> Option<Self> {
        let ascending = x.windows(2).all(|w| w[0] < w[1]);
        (x.len() > 1 && x.len() == u.len() && ascending).then_some(Self { x, u })
    }

    /// Along one coordinate, the others at the mode.
    ///
    /// `prior` is the standard deviation of the coordinate under the prior given the others, `h`
    /// the curvature at the mode.
    pub(super) fn new(
        mode: f64, prior: f64, h: f64, mut u: impl FnMut(f64) -> f64,
    ) -> Option<Self> {
        let n = NODES as f64;
        let mut x: Vec<f64> = (0..NODES)
            .flat_map(|i| {
                let e = 2.0 * i as f64 / (n - 1.0) - 1.0;
                let cell = 2.0 * (i as f64 + 0.5) / n - 1.0;
                [mode + 5.0 * prior * e * e.abs(), mode + 4.0 / h.sqrt() * cell]
            })
            .collect();
        x.sort_by(f64::total_cmp);
        x.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        let u: Vec<f64> = x.iter().map(|&x| u(x)).collect();
        u.iter().any(|v| v.is_finite()).then_some(Self { x, u })
    }

    /// `q` with the slope `t` the other coordinates give: linear between the nodes.
    pub(super) fn tilted(&self, t: f64) -> Density<'_> {
        let finite = |(x, u): (&f64, &f64)| {
            if u.is_finite() {
                u + t * x
            } else {
                f64::INFINITY
            }
        };
        let l: Vec<f64> = self.x.iter().zip(&self.u).map(finite).collect();
        let low = l.iter().copied().fold(f64::INFINITY, f64::min);
        let d: Vec<f64> = l.iter().map(|l| (-(l - low).min(DEPTH)).pexp()).collect();
        let mut cd = vec![0.0; d.len()];
        for i in 1..d.len() {
            cd[i] = cd[i - 1] + (self.x[i] - self.x[i - 1]) * (d[i] + d[i - 1]) / 2.0;
        }
        Density { x: &self.x, d, cd }
    }
}

pub(super) struct Density<'a> {
    x: &'a [f64],
    d: Vec<f64>,
    cd: Vec<f64>,
}

impl Density<'_> {
    fn total(&self) -> f64 {
        self.cd[self.cd.len() - 1]
    }

    pub(super) fn holds(&self, s: f64) -> bool {
        s > self.x[0] && s < self.x[self.x.len() - 1]
    }

    fn cell(&self, s: f64) -> usize {
        self.x.partition_point(|&x| x <= s).saturating_sub(1).min(self.x.len() - 2)
    }

    pub(super) fn at(&self, s: f64) -> f64 {
        let a = self.cell(s);
        self.d[a] + (s - self.x[a]) / (self.x[a + 1] - self.x[a]) * (self.d[a + 1] - self.d[a])
    }

    pub(super) fn cdf(&self, s: f64) -> f64 {
        let a = self.cell(s);
        (self.cd[a] + (s - self.x[a]) * (self.d[a] + self.at(s)) / 2.0) / self.total()
    }

    pub(super) fn quantile(&self, u: f64) -> f64 {
        let u = u * self.total();
        let a = self.cd.partition_point(|&c| c <= u).saturating_sub(1).min(self.x.len() - 2);
        let (r, h) = (u - self.cd[a], self.x[a + 1] - self.x[a]);
        let slope = (self.d[a + 1] - self.d[a]) / h;
        let y = 2.0 * r / (self.d[a] + (self.d[a] * self.d[a] + 2.0 * slope * r).max(0.0).sqrt());
        self.x[a] + y.clamp(0.0, h)
    }

    /// Mean and variance, exact for a `q` linear in each cell (Simpson).
    pub(super) fn moments(&self) -> (f64, f64) {
        let (mut m1, mut m2) = (0.0, 0.0);
        for a in 0..self.x.len() - 1 {
            let h = self.x[a + 1] - self.x[a];
            for (f, w) in [(0.0, 1.0), (0.5, 4.0), (1.0, 1.0)] {
                let x = self.x[a] + f * h;
                let q = w * h / 6.0 * (self.d[a] + f * (self.d[a + 1] - self.d[a]));
                m1 += q * x;
                m2 += q * x * x;
            }
        }
        let m = m1 / self.total();
        (m, m2 / self.total() - m * m)
    }
}
