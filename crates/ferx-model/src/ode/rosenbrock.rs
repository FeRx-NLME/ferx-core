//! Linearly-implicit **Rosenbrock** steppers — the stiff counterpart to the explicit
//! Dormand-Prince RK45 in [`super::solver`].
//!
//! Three methods ship, selected by [`OdeMethod`] (`[fit_options] ode_method`):
//!
//! | method | order (embedded) | stages | use for |
//! |---|---|---|---|
//! | [`OdeMethod::Rosenbrock23`] | 2(3) | 3 | crude tolerances, very rough / discontinuous problems |
//! | [`OdeMethod::Rodas4`] | 4(3) | 6 | the stiff workhorse at PK tolerances (1e-6 … 1e-8) |
//! | [`OdeMethod::Rodas5P`] | 5(4) | 8 | tight tolerances (≤ 1e-9), the FOCEI-OFV-matching regime |
//!
//! # Why Rosenbrock and not BDF / ESDIRK / Radau
//!
//! Every ferx integrator has to run **twice over**: at `T = f64` for the prediction and at
//! `T = Dual2<N>` for the analytic sensitivities, from one generic body (`crate::sens`).
//! Rosenbrock methods are *linearly implicit* — one Jacobian, one LU factorization, and a
//! fixed number of back-solves per step, with **no Newton iteration**. A step is therefore a
//! straight-line sequence of `+ − × ÷`, so instantiating it at `Dual2` differentiates the
//! discrete step exactly (discretize-then-differentiate) with no convergence-dependent
//! semantics. A Newton-based method (BDF, ESDIRK, Radau) would need either the
//! implicit-function-theorem correction or a fully converged inner solve before its
//! derivatives were even meaningful.
//!
//! The cost argument points the same way for PK-sized systems (2–20 states): the LU is
//! cheap, so BDF's "one solve per step" advantage buys nothing, and BDF loses L-stability
//! above order 2.
//!
//! # Formulation
//!
//! With `J = ∂f/∂u` and `f_t = ∂f/∂t` at the step start, `W = I/(γh) − J`, and for stages
//! `i = 1…s`:
//!
//! ```text
//! u_i  = u + Σ_{j<i} a_ij k_j
//! W k_i = f(u_i, t + α_i h) + h γ_i f_t + (1/h) Σ_{j<i} c_ij k_j
//! u_new = u + Σ_i b_i k_i
//! ```
//!
//! This is Hairer & Wanner's `RODAS` convention (*Solving ODEs II*, IV.7), and the Rodas
//! tableaus are transcribed from `OrdinaryDiffEq.jl`'s (`Rodas4Tableau` / `Rodas5PTableau`;
//! Rodas5P is Steinebach, *BIT* 63:27, 2023). Both are **stiffly accurate** with
//! `b_i = a_{s,i}` and `b_s = 1`, so `u_new` is the last stage's `u_s` plus `k_s`, and the
//! embedded lower-order solution is `u_new − k_s` — i.e. the error estimate *is* the last
//! stage increment. [`OdeMethod::Rosenbrock23`] is Shampine & Reichelt's `ode23s`
//! (*SIAM J. Sci. Comput.* 18:1, 1997), which reuses `f(u, t)` across stages and so does not
//! fit the tableau form; it is stepped by its own routine below over the same `W`.
//!
//! The tableau digits and the stage-3 `h·γ·f_t` scaling are pinned by measured convergence
//! order in this module's tests — a mistyped coefficient shows up immediately as order loss.
//!
//! # Shared discipline with RK45
//!
//! Step-size control, the `min_dt` force-accept, the non-finite divergence break, the
//! `saveat` clipping and `OdeSolverStats` accounting are all deliberately identical to
//! [`super::solver::solve_ode`], and — as there — **every comparison branches on
//! `PkNum::val` only**, so the derivative rides a step sequence fixed by the value part.
//! That discipline extends here to the LU pivot selection (see
//! [`crate::sens::linsolve::lu_factor_in_place_g`]).

use super::predictions::DirectStep;
use super::solver::{
    copy_state, scale_tol, DirectCall, OdeMethod, OdeSolverOptions, StageRhs, StepClock,
};
use crate::sens::linsolve::{lu_factor_in_place_g, lu_solve_in_place_g};
use crate::sens::num::NonRecRead;
use crate::sens::num::PkNum;

/// Widest tableau shipped (Rodas5P). Sizing the coefficient block as a fixed array keeps the
/// tableaus `const` and allocation-free.
const MAX_ROS_STAGES: usize = 8;

/// Relative perturbation floor for the finite-difference Jacobian / time derivative:
/// `δ = √(ε·max(FD_FLOOR, |x|))`, Hairer's `rodas.f` `numjac` choice. The floor keeps the
/// step from collapsing onto `√ε·0 = 0` for a state sitting at (or near) zero — a depot
/// before its dose, or any compartment that has not been reached yet.
const FD_FLOOR: f64 = 1e-5;

/// A Rosenbrock tableau in the `RODAS` convention (see the module docs). Rows `i` use only
/// entries `j < i`; the unused tail is zero-padded to [`MAX_ROS_STAGES`].
struct RosTableau {
    /// Stage count `s`.
    stages: usize,
    /// `a_ij` — stage state weights.
    a: [[f64; MAX_ROS_STAGES]; MAX_ROS_STAGES],
    /// `c_ij` — stage coupling weights, entering as `(1/h)·Σ c_ij k_j`.
    c: [[f64; MAX_ROS_STAGES]; MAX_ROS_STAGES],
    /// `α_i` — stage `i` evaluates `f` at `t + α_i·h`.
    alpha: [f64; MAX_ROS_STAGES],
    /// `γ_i` — coefficient of the `h·f_t` term in stage `i`'s right-hand side.
    d: [f64; MAX_ROS_STAGES],
    /// Diagonal `γ`: `W = I/(γh) − J`.
    gamma: f64,
    /// I-controller exponent `1/(p̂+1)` for the embedded pair (`p̂` = embedded order).
    err_exp: f64,
    /// Dense-output (continuous extension) block: row `j` combines the stage increments into
    /// the interpolation coefficient `κ_j = Σ_i h[j][i]·k_i`. See [`RosTableau::interpolate`].
    h: [[f64; MAX_ROS_STAGES]; MAX_INTERP_ROWS],
    /// Rows of `h` this method uses — 2 for Rodas4 (quadratic in `Θ`), 3 for Rodas5P (cubic).
    h_rows: usize,
}

/// Widest continuous extension shipped (Rodas5P's 3 rows).
const MAX_INTERP_ROWS: usize = 3;

impl RosTableau {
    /// Continuous extension of one accepted step, evaluated for a single state component:
    ///
    /// ```text
    /// u(t + Θh) = (1−Θ)·y₀ + Θ·(y₁ + (1−Θ)·(κ₁ + Θ·(κ₂ + Θ·κ₃)))     (κ₃ only when h_rows = 3)
    /// ```
    ///
    /// with `κ_j = Σ_i h[j][i]·k_i` over the step's stage increments. `Θ = 0` gives `y₀` and
    /// `Θ = 1` gives `y₁` exactly, so the interpolant is continuous with the saved states at
    /// both ends of every step.
    ///
    /// Evaluated per component and on demand: a step that is never interpolated pays nothing,
    /// and one that is pays `O(h_rows · s)` for the components asked for, with no allocation.
    // Indexed over stages to combine one component across several stage vectors; zipping
    // would obscure the `Σ_i h[j][i]·k_i` this transcribes.
    #[allow(clippy::needless_range_loop)]
    fn interpolate<T: PkNum>(&self, theta: f64, y0: T, y1: T, ks: impl Fn(usize) -> T) -> T {
        let th = T::from_f64(theta);
        let th1 = T::from_f64(1.0 - theta);
        let kappa = |row: usize| -> T {
            let mut acc = T::from_f64(0.0);
            for j in 0..self.stages {
                acc = acc + ks(j) * T::from_f64(self.h[row][j]);
            }
            acc
        };
        let inner = if self.h_rows >= 3 {
            kappa(0) + th * (kappa(1) + th * kappa(2))
        } else {
            kappa(0) + th * kappa(1)
        };
        th1 * y0 + th * (y1 + th1 * inner)
    }
}

/// Rodas4 (Hairer & Wanner, *Solving ODEs II* IV.7): 6 stages, order 4(3), L-stable and
/// stiffly accurate.
const RODAS4: RosTableau = RosTableau {
    stages: 6,
    a: [
        [0.0; 8],
        [1.544, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.946_678_528_081_582_6, 0.255_701_169_898_328_4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            3.314_825_187_068_521,
            2.896_124_015_972_201,
            0.998_641_913_997_781_7,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            1.221_224_509_226_641,
            6.019_134_481_288_629,
            12.537_083_329_320_87,
            -0.687_886_036_105_895,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            1.221_224_509_226_641,
            6.019_134_481_288_629,
            12.537_083_329_320_87,
            -0.687_886_036_105_895,
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        [0.0; 8],
        [0.0; 8],
    ],
    c: [
        [0.0; 8],
        [-5.6688, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-2.430_093_356_833_875, -0.206_359_915_709_191_5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            -0.107_352_905_815_137_5,
            -9.594_562_251_023_355,
            -20.470_286_148_096_16,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            7.496_443_313_967_647,
            -10.246_804_314_643_52,
            -33.999_903_528_199_05,
            11.708_908_932_061_6,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            8.083_246_795_921_522,
            -7.981_132_988_064_893,
            -31.521_594_328_743_71,
            16.319_305_431_231_36,
            -6.058_818_238_834_054,
            0.0,
            0.0,
            0.0,
        ],
        [0.0; 8],
        [0.0; 8],
    ],
    alpha: [0.0, 0.386, 0.21, 0.63, 1.0, 1.0, 0.0, 0.0],
    d: [0.25, -0.1043, 0.1035, -0.0362, 0.0, 0.0, 0.0, 0.0],
    gamma: 0.25,
    err_exp: 1.0 / 4.0,
    h: [
        [
            10.126_235_083_445_86,
            -7.487_995_877_610_167,
            -34.800_918_615_557_47,
            -7.992_771_707_568_823,
            1.025_137_723_295_662,
            0.0,
            0.0,
            0.0,
        ],
        [
            -0.676_280_339_280_125_3,
            6.087_714_651_680_015,
            16.430_843_208_924_78,
            24.767_225_114_183_86,
            -6.594_389_125_716_872,
            0.0,
            0.0,
            0.0,
        ],
        [0.0; 8],
    ],
    h_rows: 2,
};

/// Rodas5P (Steinebach 2023): 8 stages, order 5(4), L-stable and stiffly accurate. Built for
/// better behaviour than Rodas5 at tight tolerances and on index-1 DAE-like stiffness.
const RODAS5P: RosTableau = RosTableau {
    stages: 8,
    a: [
        [0.0; 8],
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [2.849_394_379_747_939, 0.458_422_422_044_639_23, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            -6.954_028_509_809_101,
            2.489_845_061_869_568,
            -10.358_996_098_473_584,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            2.802_998_627_562_896_4,
            0.507_246_473_622_820_6,
            -0.398_831_254_177_052_4,
            -0.047_211_872_304_046_41,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            -7.502_846_399_306_121,
            2.561_846_144_803_919,
            -11.627_539_656_261_098,
            -0.182_687_676_599_422_56,
            0.030_198_172_008_377_946,
            0.0,
            0.0,
            0.0,
        ],
        [
            -7.502_846_399_306_121,
            2.561_846_144_803_919,
            -11.627_539_656_261_098,
            -0.182_687_676_599_422_56,
            0.030_198_172_008_377_946,
            1.0,
            0.0,
            0.0,
        ],
        [
            -7.502_846_399_306_121,
            2.561_846_144_803_919,
            -11.627_539_656_261_098,
            -0.182_687_676_599_422_56,
            0.030_198_172_008_377_946,
            1.0,
            1.0,
            0.0,
        ],
    ],
    c: [
        [0.0; 8],
        [-14.155_112_264_123_755, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-17.972_960_358_859_52, -2.859_693_295_451_294, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            147.121_502_757_117_16,
            -1.412_214_027_182_13,
            71.689_402_513_023_58,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            165.435_170_248_716_76,
            -0.459_282_345_649_112_6,
            42.909_383_369_586_03,
            -5.961_986_721_573_306,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            24.854_864_614_690_072,
            -3.000_922_700_283_218_6,
            47.493_111_002_076_8,
            5.581_419_782_155_812_5,
            -0.661_069_182_524_947_1,
            0.0,
            0.0,
            0.0,
        ],
        [
            30.912_732_140_285_99,
            -3.120_824_334_993_797_4,
            77.799_546_460_708_92,
            34.286_460_282_947_83,
            -19.097_331_116_725_623,
            -28.087_943_162_872_662,
            0.0,
            0.0,
        ],
        [
            37.802_771_233_905_63,
            -3.257_196_902_907_227_6,
            112.269_188_494_963_27,
            66.934_723_124_404_7,
            -40.066_189_370_910_02,
            -54.667_802_628_779_68,
            -9.488_616_523_096_27,
            0.0,
        ],
    ],
    alpha: [
        0.0,
        0.635_812_689_582_870_4,
        0.409_579_839_339_753_5,
        0.976_930_672_506_071_6,
        0.428_840_360_955_866_4,
        1.0,
        1.0,
        1.0,
    ],
    d: [
        0.211_937_563_194_290_14,
        -0.423_875_126_388_580_27,
        -0.338_462_712_623_592_4,
        1.804_645_287_288_273_4,
        2.325_825_639_765_069,
        0.0,
        0.0,
        0.0,
    ],
    gamma: 0.211_937_563_194_290_14,
    err_exp: 1.0 / 5.0,
    h: [
        [
            25.948_786_856_663_858,
            -2.557_972_484_584_623_5,
            10.433_815_404_888_879,
            -2.367_925_102_268_520_4,
            0.524_948_541_321_073,
            1.124_108_831_045_040_4,
            0.427_287_619_443_187_4,
            -0.172_022_210_701_554_93,
        ],
        [
            -9.915_688_506_951_71,
            -0.968_994_459_411_515_4,
            3.043_803_724_297_845_3,
            -24.495_224_566_215_796,
            20.176_138_334_709_044,
            15.980_663_614_246_51,
            -6.789_040_303_419_874,
            -6.710_236_069_923_372,
        ],
        [
            11.419_903_575_922_262,
            2.887_964_514_613_699_4,
            72.921_379_959_960_29,
            80.125_118_346_226_43,
            -52.072_871_366_152_654,
            -59.789_936_252_667_29,
            -0.155_826_842_827_519_13,
            4.883_087_185_713_722,
        ],
    ],
    h_rows: 3,
};

/// `γ = 1/(2+√2)` — the (L-stable) diagonal of `ode23s`.
const ROS23_GAMMA: f64 = 1.0 / (2.0 + std::f64::consts::SQRT_2);
/// `c₃₂ = 6+√2` — the stage-3 coupling of `ode23s`.
const ROS23_C32: f64 = 6.0 + std::f64::consts::SQRT_2;
/// I-controller exponent for `ode23s`: the 2nd-order solution's local error is `O(h³)`.
const ROS23_ERR_EXP: f64 = 1.0 / 3.0;

/// Per-method `γ`, needed before a step to build `W`.
fn method_gamma(method: OdeMethod) -> f64 {
    match method {
        OdeMethod::Rosenbrock23 => ROS23_GAMMA,
        OdeMethod::Rodas4 => RODAS4.gamma,
        OdeMethod::Rodas5P => RODAS5P.gamma,
        // Spelled out, not a catch-all: a newly added `OdeMethod` must fail to compile
        // here rather than reach this panic from inside a fit's worker thread.
        other @ (OdeMethod::Rk45 | OdeMethod::Vern7 | OdeMethod::Auto | OdeMethod::Linear) => {
            unreachable!("{other:?} does not use the Rosenbrock stepper")
        }
    }
}

/// How a step's stages carry what one solve is given, as polynomials in `P = W⁻¹/(γh)`,
/// coefficient `m` of `P^m` at `[m]`, every coefficient made positive. With `J` held, `W⁻¹J = P − I`
/// and `W⁻¹/h = γP`, so every stage is such a polynomial times the first solve's result.
struct Reach {
    /// The largest stage value beyond `|u|`, of the first increment.
    size: Poly,
    /// The error of `u_new`, of an error in every one of the solves.
    error: Poly,
    /// The largest `γ·Σ_j |c_ij|`.
    coupling: f64,
    stages: usize,
}

type Poly = [f64; MAX_ROS_STAGES + 1];

impl Reach {
    fn of(method: OdeMethod) -> &'static Self {
        static OF: [std::sync::OnceLock<Reach>; 3] = [const { std::sync::OnceLock::new() }; 3];
        let z = [0.0; MAX_ROS_STAGES];
        let row = |v: &[f64]| {
            let mut r = z;
            r[..v.len()].copy_from_slice(v);
            r
        };
        let g = 1.0 / method_gamma(method);
        match method {
            OdeMethod::Rodas4 => OF[0].get_or_init(|| Self::new(&RODAS4, None)),
            OdeMethod::Rodas5P => OF[1].get_or_init(|| Self::new(&RODAS5P, None)),
            // `ros23_stages` in increments `γh·k₁` and `γh·(k₂ − k₁)`.
            _ => OF[2].get_or_init(|| {
                let (mut a, mut c) = ([z; MAX_ROS_STAGES], [z; MAX_ROS_STAGES]);
                (a[1], c[1]) = (row(&[0.5 * g]), row(&[-g]));
                let (alpha, d) = (row(&[0.0, 0.5]), row(&[ROS23_GAMMA]));
                let (gamma, h) = (ROS23_GAMMA, [z; MAX_INTERP_ROWS]);
                let tab =
                    RosTableau { stages: 2, a, c, alpha, d, gamma, err_exp: 0.0, h, h_rows: 0 };
                Self::new(&tab, Some(row(&[g, g])))
            }),
        }
    }

    /// `end`: `u_new = u + Σ end_j k_j`, where that is not the last stage's state and increment.
    fn new(tab: &RosTableau, end: Option<[f64; MAX_ROS_STAGES]>) -> Self {
        let s = tab.stages;
        let end = end.unwrap_or_else(|| {
            let mut e = tab.a[s - 1];
            e[s - 1] = 1.0;
            e
        });
        let add = |to: &mut Poly, p: &Poly, w: f64| (0..p.len()).for_each(|m| to[m] += w * p[m]);
        // The increments, where solve `i` is given `source(i)` on top of the earlier ones.
        let run = |source: &dyn Fn(usize) -> f64| {
            let mut k = [[0.0; MAX_ROS_STAGES + 1]; MAX_ROS_STAGES];
            for i in 0..s {
                let mut r = [0.0; MAX_ROS_STAGES + 1];
                r[0] = source(i);
                for j in 0..i {
                    let mut p = [0.0; MAX_ROS_STAGES + 1];
                    p[1..].copy_from_slice(&k[j][..MAX_ROS_STAGES]);
                    add(&mut r, &p, tab.a[i][j] + tab.gamma * tab.c[i][j]);
                    add(&mut r, &k[j], -tab.a[i][j]);
                }
                k[i] = r;
            }
            k
        };
        let (mut size, mut error) = ([0.0f64; MAX_ROS_STAGES + 1], [0.0; MAX_ROS_STAGES + 1]);
        for k in [run(&|_| 1.0), run(&|i| tab.alpha[i] + tab.d[i])] {
            for i in 0..=s {
                let mut p = [0.0; MAX_ROS_STAGES + 1];
                for j in 0..s.min(i + 1) {
                    let w = if i == s {
                        end[j]
                    } else if j == i {
                        1.0
                    } else {
                        tab.a[i][j]
                    };
                    add(&mut p, &k[j].map(f64::abs), w.abs());
                }
                (0..p.len()).for_each(|m| size[m] = size[m].max(p[m]));
            }
        }
        for at in 0..s {
            let k = run(&|i| (i == at) as u8 as f64);
            let mut p = [0.0; MAX_ROS_STAGES + 1];
            (0..s).for_each(|j| add(&mut p, &k[j], end[j]));
            add(&mut error, &p.map(f64::abs), 1.0);
        }
        let row = |i: usize| tab.c[i][..i].iter().map(|c| c.abs()).sum::<f64>();
        let coupling = tab.gamma * (0..s).map(row).fold(0.0, f64::max);
        Self { size, error, coupling, stages: s }
    }
}

/// The largest pivot whose inverse cube is a normal number.
pub(crate) const PIVOT_RANGE: f64 = 3.5e102;
/// The shortest step worth trying. The pivot tolerance takes a matrix with a rate `λ` below
/// `1e12/λ`, whatever the rate: were steps shorter than this allowed, a rate past [`PIVOT_RANGE`],
/// refused at every longer step, would be walked through at steps of that size.
pub(crate) const SHORTEST_STEP: f64 = 1e12 / PIVOT_RANGE;

/// Whether a step over `W = I/(γh) − J` is accurate for all that `W`'s entries are of very
/// different size, from its factors `lu` down the diagonal: rounding may cost it no more than the
/// error test allows its truncation, so over any number of steps no more than doubles what that
/// allows. `by = [u, f, h·f_t, abstol, reltol, 1/(γh), method]` at the step's start.
///
/// A solve with these factors is exact for a matrix within `γ_3n |L||U|` of `W` (Higham, *Accuracy
/// and Stability*, thm 9.4), whatever the pivots; the rates and `J` carry roundings of the size of
/// what they are made of, `|J||u|`. So a solve is off by at most `e = |W⁻¹| b`, `b` = `m` roundings
/// of `|L||U| s` and of what is added to it, `s` the size of the step's values, and the step by
/// [`Reach`]'s polynomial of `e`. For a pool emptied at the rate `λ` into the next, `e` is `ε·hλ` of
/// it: the amount an error estimate, computed from the same rounded numbers, cannot see go. It
/// vanishes with the pool, whatever `λ`.
///
/// `|W⁻¹|` is bounded by the substitutions with every sign against them, and through the computed
/// factors is itself uncertain by `θ = max e/s`, once per solve in the bound. Every comparison is
/// one that a `NaN` or an infinity fails.
///
/// The derivatives take the same steps. Those of `1/x` are `x⁻²` and `2x⁻³`, which a pivot past
/// [`PIVOT_RANGE`] loses to underflow with nothing to show for it: such a step is refused too.
#[allow(clippy::needless_range_loop)]
pub(crate) fn weigh(lu: &[f64], n: usize, by: &[f64]) -> bool {
    let (u, f, hft, rest) = (&by[..n], &by[n..2 * n], &by[2 * n..3 * n], &by[3 * n..]);
    let (abstol, reltol, inv_gh) = (rest[0], rest[1], rest[2]);
    if !(0..n).all(|i| (1.0 / PIVOT_RANGE..=PIVOT_RANGE).contains(&lu[i * n + i].abs())) {
        return false;
    }
    let method = [OdeMethod::Rosenbrock23, OdeMethod::Rodas4, OdeMethod::Rodas5P][rest[3] as usize];
    let reach = Reach::of(method);
    let solve = |b: &mut [f64], sign: f64, of: fn(f64) -> f64| {
        for i in 0..n {
            for c in 0..i {
                b[i] += sign * of(lu[i * n + c]) * b[c];
            }
        }
        for i in (0..n).rev() {
            for c in i + 1..n {
                b[i] += sign * of(lu[i * n + c]) * b[c];
            }
            b[i] /= of(lu[i * n + i]);
        }
    };
    // `Σ_m p[m] |P|^m x`.
    let apply = |p: &Poly, x: &[f64]| {
        let mut y = vec![0.0; n];
        for &w in p.iter().rev() {
            solve(&mut y, 1.0, f64::abs);
            for i in 0..n {
                y[i] = y[i] * inv_gh + w * x[i];
            }
        }
        y
    };
    let (mut k, mut kt) = (f.to_vec(), hft.to_vec());
    solve(&mut k, -1.0, |x| x);
    solve(&mut kt, -1.0, |x| x);
    let k: Vec<f64> = k.iter().zip(&kt).map(|(k, t)| k.abs() + t.abs()).collect();
    let s: Vec<f64> = apply(&reach.size, &k).iter().zip(u).map(|(k, u)| k + u.abs()).collect();
    let us: Vec<f64> = (0..n).map(|i| (i..n).map(|c| lu[i * n + c].abs() * s[c]).sum()).collect();
    // 3n of a factorization and its substitutions, n + 1 each of a rate and of an entry of `J`, two
    // per earlier stage in a stage's state and right-hand side.
    let unit = (5 * n + 2 + 2 * reach.stages) as f64 * 0.5 * f64::EPSILON;
    let mut e: Vec<f64> = (0..n)
        .map(|i| {
            let lus = us[i] + (0..i).map(|c| lu[i * n + c].abs() * us[c]).sum::<f64>();
            unit * (lus + (1.0 + reach.coupling) * inv_gh * s[i])
        })
        .collect();
    solve(&mut e, 1.0, f64::abs);
    let mut left = 1.0f64;
    for i in 0..n {
        if e[i] != 0.0 {
            let l = 1.0 - e[i] / s[i];
            if !(l > 0.0) {
                return false;
            }
            left = left.min(l);
        }
    }
    let e = apply(&reach.error, &e);
    let sum: f64 = (0..n).map(|i| (e[i] / scale_tol(abstol, reltol, u[i], 0.0)).powi(2)).sum();
    (sum / n as f64).sqrt() <= left.powi(MAX_ROS_STAGES as i32 + 2)
}

/// Per-method I-controller exponent.
pub fn method_err_exp(method: OdeMethod) -> f64 {
    match method {
        OdeMethod::Rosenbrock23 => ROS23_ERR_EXP,
        OdeMethod::Rodas4 => RODAS4.err_exp,
        OdeMethod::Rodas5P => RODAS5P.err_exp,
        other @ (OdeMethod::Rk45 | OdeMethod::Vern7 | OdeMethod::Auto | OdeMethod::Linear) => {
            unreachable!("{other:?} does not use the Rosenbrock stepper")
        }
    }
}

/// Reusable per-integration scratch: the Jacobian, the `W` factorization, the stage
/// increments and the stage/temporary vectors. Allocated once per `solve_ros_g` call and
/// reused across every step attempt, so the stepper allocates nothing in the loop.
struct RosWorkspace<T> {
    n: usize,
    /// `∂f/∂u` at the step start, row-major `n×n`.
    jac: Vec<T>,
    /// `jac` is a derivative, not a difference, whose error [`weigh`] does not know.
    jac_exact: bool,
    /// `W = I/(γh) − J`, overwritten by its LU factorization each attempt.
    w: Vec<T>,
    piv: Vec<T>,
    /// `f(u, t)` at the step start.
    f0: Vec<T>,
    /// `∂f/∂t` at the step start.
    ft: Vec<T>,
    /// Stage increments `k_i` (Rodas) or stage derivatives `k_i` (`ode23s`).
    ks: Vec<Vec<T>>,
    /// Stage state / perturbed state.
    u_tmp: Vec<T>,
    /// Stage derivative / perturbed derivative.
    f_tmp: Vec<T>,
    /// `ode23s` only: the midpoint derivative `f₁`, which stage 3 needs after `f_tmp` has
    /// been overwritten by `f₂`.
    f_mid: Vec<T>,
    /// Stage right-hand side handed to the back-solve.
    rhs_tmp: Vec<T>,
    /// Proposed state at `t + h`.
    u_new: Vec<T>,
    /// Embedded error estimate for the proposed step.
    err: Vec<T>,
}

/// The exact Jacobian of one `f64` right-hand side: `(u, params, t, J, f_t)` → `J = ∂f/∂u`
/// (row-major) and `f_t = ∂f/∂t`; `false` declines.
pub type JacFn<'a> = dyn Fn(&[f64], &[f64], f64, &mut [f64], &mut [f64]) -> bool + 'a;

/// The exact Jacobian of a right-hand side over any number type `T`: `(u, params, t, J, f_t)`
/// as [`JacFn`], with `J` and `f_t` carrying `T`'s own derivatives (a nested-dual walk
/// differentiates the exact `J`, not a difference of it).
pub type JacFnG<'a, T> = dyn Fn(&[T], &[T], T, &mut [T], &mut [T]) -> bool + 'a;

/// What an [`RhsGuard`] registered for one right-hand side.
#[derive(Clone, Copy)]
struct RhsEntry {
    /// The closure's address: an entry applies to exactly that `rhs`.
    rhs: *const (),
    jac: Option<*const JacFn<'static>>,
    /// A [`JacFnG`] over the number type named by the `TypeId`, as a thin pointer to the
    /// `&JacFnG<T>` that was registered.
    jac_g: Option<(std::any::TypeId, *const ())>,
    /// `rhs` as direct native calls, for the steppers' stages (`registered_direct`).
    direct: Option<*const DirectStep<'static>>,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: call a registered right-hand side through its closure, not directly.
    pub static DIRECT_STEP_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test switch: take the finite-difference `J` even for a registered right-hand side.
    pub static EXACT_JAC_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// The [`RhsEntry`] an [`RhsGuard`] registered.
    static RHS_REG: std::cell::Cell<Option<RhsEntry>> =
        const { std::cell::Cell::new(None) };
}

/// Registers `jac` as the exact Jacobian, and `direct` as the direct native calls, of exactly
/// the closure `rhs` for the guard's lifetime, on this thread: a Rosenbrock step whose `rhs`
/// *is* that closure (same address) takes `J` and `f_t` from `jac`
/// (`RosWorkspace::refresh_jacobian`); every other `f64` right-hand side (a host closure)
/// falls back to differences. Restores the previous registration on drop, so nested
/// integrations of other systems are unaffected.
pub struct RhsGuard {
    prev: Option<RhsEntry>,
}

impl RhsGuard {
    pub fn register<'a, F: Fn(&[f64], &[f64], f64, &mut [f64])>(
        rhs: &'a F, jac: Option<&'a JacFn<'a>>, direct: Option<&'a DirectStep<'a>>,
    ) -> Self {
        let prev = RHS_REG.with(|c| c.get());
        if jac.is_some() || direct.is_some() {
            // SAFETY: lifetime erasure only; the pointers are dereferenced solely while this
            // guard is alive (see `registered_jacobian`, `registered_direct`), and the guard
            // borrows `jac` and `direct`.
            let jac: Option<*const JacFn<'static>> =
                jac.map(|c| unsafe { std::mem::transmute(c as *const JacFn<'a>) });
            let direct: Option<*const DirectStep<'static>> =
                direct.map(|d| (d as *const DirectStep<'a>).cast());
            RHS_REG.with(|c| {
                c.set(Some(RhsEntry {
                    rhs: rhs as *const F as *const (),
                    jac,
                    jac_g: None,
                    direct,
                }))
            });
        }
        Self { prev }
    }
}

/// The [`DirectStep`] an [`RhsGuard`] registered for exactly `rhs` (same address), at
/// `T = f64` only.
///
/// The reference is valid only while the integration that `rhs` belongs to runs: the guard
/// that stored it outlives every integration it scopes and restores the previous entry on
/// drop, so a caller must not keep it past the call it was looked up for.
#[inline]
pub fn registered_direct<T: PkNum>(
    rhs: &crate::ode::solver::RhsG<'_, T>,
) -> Option<&'static DirectStep<'static>> {
    if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>() {
        return None;
    }
    #[cfg(any(test, feature = "test-support"))]
    if DIRECT_STEP_OFF.with(|c| c.get()) {
        return None;
    }
    let addr = rhs as *const crate::ode::solver::RhsG<'_, T> as *const ();
    let d = RHS_REG.with(|c| c.get())?;
    // SAFETY: see above; the entry's `direct` is live while its guard is.
    (d.rhs == addr).then_some(d.direct).flatten().map(|p| unsafe { &*p })
}

/// `rhs` at `(u, params, t)` into `du` through `direct` when it serves the call, else
/// through `rhs` itself — the same bits either way (`DirectStep::eval`).
#[inline(always)]
pub fn call_direct<T: PkNum>(
    direct: &DirectStep<'_>, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T], t: T,
    du: &mut [T],
) {
    debug_assert_eq!(std::any::TypeId::of::<T>(), std::any::TypeId::of::<f64>());
    // SAFETY: a `DirectStep` is only handed out at `T = f64` (`registered_direct`).
    let (uf, pf, duf) = unsafe {
        (
            std::slice::from_raw_parts(u.as_ptr().cast::<f64>(), u.len()),
            std::slice::from_raw_parts(params.as_ptr().cast::<f64>(), params.len()),
            std::slice::from_raw_parts_mut(du.as_mut_ptr().cast::<f64>(), du.len()),
        )
    };
    // SAFETY: `T` is `f64` (the `debug_assert` above, `registered_direct`'s `TypeId` test).
    let tf = unsafe { *(&t as *const T).cast::<f64>() };
    if !direct.eval(uf, pf, tf, duf) {
        rhs(u, params, t, du);
    }
}

impl RhsGuard {
    /// [`Self::register`] for a right-hand side of any number type `T`, with only a Jacobian:
    /// a no-op unless `T` is `f64` (the recording type reads its `J` off its own recording).
    /// For a T-generic walk whose closure is built in generic code, where the closure's `f64`
    /// instance cannot be named.
    pub fn register_jac_of<'a, T: PkNum>(
        rhs: &'a crate::ode::solver::RhsG<'_, T>, jac: &'a JacFn<'a>,
    ) -> Self {
        let prev = RHS_REG.with(|c| c.get());
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            // SAFETY: lifetime erasure only, as in `register`.
            let jac: *const JacFn<'static> =
                unsafe { std::mem::transmute(jac as *const JacFn<'a>) };
            RHS_REG.with(|c| {
                c.set(Some(RhsEntry {
                    rhs: rhs as *const crate::ode::solver::RhsG<'_, T> as *const (),
                    jac: Some(jac),
                    jac_g: None,
                    direct: None,
                }))
            });
        }
        Self { prev }
    }

    /// [`Self::register`] for a [`JacFnG`] over any number type `T` — the exact Jacobian of a
    /// T-generic walk's right-hand side, carrying `T`'s derivatives. Only a `T` stepper that
    /// has no recording of its own (`PkNum::rhs_jacobian`) reads it.
    pub fn register_jac_g<'a, T: PkNum>(
        rhs: &'a crate::ode::solver::RhsG<'_, T>, jac: &'a &'a JacFnG<'a, T>,
    ) -> Self {
        let prev = RHS_REG.with(|c| c.get());
        RHS_REG.with(|c| {
            c.set(Some(RhsEntry {
                rhs: rhs as *const crate::ode::solver::RhsG<'_, T> as *const (),
                jac: None,
                jac_g: Some((
                    std::any::TypeId::of::<T>(),
                    (jac as *const &JacFnG<'a, T>).cast::<()>(),
                )),
                direct: None,
            }))
        });
        Self { prev }
    }
}

impl Drop for RhsGuard {
    fn drop(&mut self) {
        RHS_REG.with(|c| c.set(self.prev));
    }
}

/// Why a step attempt could not be scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepFailure {
    /// `W = I/(γh) − J` was singular (or non-finite) to the LU's scaled pivot tolerance, so
    /// no stage could be solved. Distinct from "the step was too inaccurate": there is no
    /// `u_new` to force-accept, so the driver must shrink `dt` or give up.
    SingularW,
}

impl<T: PkNum> RosWorkspace<T> {
    pub fn new(n: usize, stages: usize) -> Self {
        let zero = T::from_f64(0.0);
        Self {
            n,
            jac: vec![zero; n * n],
            jac_exact: T::RECORDS_BRANCHES,
            w: vec![zero; n * n],
            piv: vec![T::from_f64(0.0); crate::sens::linsolve::lu_piv_len::<T>(n)],
            f0: vec![zero; n],
            ft: vec![zero; n],
            ks: vec![vec![zero; n]; stages],
            u_tmp: vec![zero; n],
            f_tmp: vec![zero; n],
            f_mid: vec![zero; n],
            rhs_tmp: vec![zero; n],
            u_new: vec![zero; n],
            err: vec![zero; n],
        }
    }

    /// `f(u,t)`, `J = ∂f/∂u` and `f_t = ∂f/∂t` at the step start.
    ///
    /// Deliberately **not** fused with [`factor_w`](Self::factor_w): all three depend only on
    /// `(u, t)`, and a rejected step leaves `(u, t)` exactly where they were. Recomputing them
    /// for the retry would reproduce the same numbers bit for bit at full price, so the caller
    /// keeps them and re-runs only the factorization, which is the one piece `dt` enters.
    /// `rodas.f` and `OrdinaryDiffEq.jl` both hold `J` across rejections for the same reason.
    ///
    /// `J` and `f_t` are the right-hand side's exact derivatives: the recording type reads
    /// them off its recording of the call ([`PkNum::rhs_jacobian`]), so the reverse pass
    /// differentiates the exact `J`; an `f64` right-hand side takes them from the evaluator
    /// registered for it ([`RhsGuard`], the compiled program's own tangent). Only a
    /// right-hand side with neither (a host closure) is differenced, with Hairer's `rodas.f`
    /// perturbation `δ = √(ε·max(1e-5, |x|))`.
    ///
    /// `stage` is how the stages reach `rhs` (directly, when registered); `rhs` keys the
    /// registrations.
    #[inline(always)]
    fn refresh_jacobian<R: StageRhs<T> + ?Sized>(
        &mut self, stage: &R, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T],
        clock: &StepClock<T>,
    ) {
        let t = clock.start();
        self.jac_exact = true;
        if T::rhs_jacobian(rhs, u, params, t, &mut self.f0, &mut self.jac, &mut self.ft) {
            return;
        }
        stage.call(u, params, t, &mut self.f0);
        if !self.registered_jacobian(rhs, u, params, clock.t)
            && !self.registered_jacobian_g(rhs, u, params, t)
        {
            self.differenced_jacobian(stage, u, params, clock);
            self.jac_exact = false;
        }
    }

    /// `J` and `f_t` from the [`JacFnG`] an [`RhsGuard`] registered for exactly `rhs` over this
    /// number type; `false` (nothing written) for any other `rhs`.
    fn registered_jacobian_g(
        &mut self, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T], t: T,
    ) -> bool {
        #[cfg(any(test, feature = "test-support"))]
        if EXACT_JAC_OFF.with(|c| c.get()) {
            return false;
        }
        let Some(ptr) = RHS_REG.with(|c| c.get()).and_then(|e| {
            let (tid, ptr) = e.jac_g?;
            (e.rhs == rhs as *const crate::ode::solver::RhsG<'_, T> as *const ()
                && tid == std::any::TypeId::of::<T>())
            .then_some(ptr)
        }) else {
            return false;
        };
        // SAFETY: the guard that stored `ptr` outlives every integration it scopes (it is
        // dropped only after the solve returns), and the `TypeId` says it points at a
        // `&JacFnG<T>` for this `T`.
        let jac = unsafe { &*(ptr as *const &JacFnG<'_, T>) };
        jac(u, params, t, &mut self.jac, &mut self.ft)
    }

    /// `J` and `f_t` from the evaluator an [`RhsGuard`] registered for exactly `rhs`
    /// (`f64` only); `false` (nothing written) for any other `rhs`, and when it declines.
    fn registered_jacobian(
        &mut self, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T], t: f64,
    ) -> bool {
        #[cfg(any(test, feature = "test-support"))]
        if EXACT_JAC_OFF.with(|c| c.get()) {
            return false;
        }
        if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>() {
            return false;
        }
        let Some(jac) = RHS_REG.with(|c| c.get()).and_then(|e| {
            (e.rhs == rhs as *const crate::ode::solver::RhsG<'_, T> as *const ())
                .then_some(e.jac)
                .flatten()
        }) else {
            return false;
        };
        // SAFETY: the guard that stored `jac` outlives every integration it scopes (it is
        // dropped only after the solve returns); `T` is `f64`, so the slices are `f64`s.
        unsafe {
            let (jac, n) = (&*jac, self.n);
            jac(
                std::slice::from_raw_parts(u.as_ptr().cast(), u.len()),
                std::slice::from_raw_parts(params.as_ptr().cast(), params.len()),
                t,
                std::slice::from_raw_parts_mut(self.jac.as_mut_ptr().cast(), n * n),
                std::slice::from_raw_parts_mut(self.ft.as_mut_ptr().cast(), n),
            )
        }
    }

    /// `J` and `f_t` by forward differences, `f0` already computed: one right-hand-side call
    /// per state and one for the time.
    #[inline(always)]
    /// Non-recording: `T::rhs_jacobian` is `true` for a recording type, so `refresh_jacobian` never differences one.
    fn differenced_jacobian<R: StageRhs<T> + ?Sized>(
        &mut self, rhs: &R, u: &[T], params: &[T], clock: &StepClock<T>,
    ) {
        let n = self.n;
        for j in 0..n {
            let delt = (f64::EPSILON * u[j].plain().abs().max(FD_FLOOR)).sqrt();
            self.u_tmp.copy_from_slice(u);
            self.u_tmp[j] = u[j] + T::from_f64(delt);
            rhs.call(&self.u_tmp, params, clock.start(), &mut self.f_tmp);
            for i in 0..n {
                self.jac[i * n + j] = (self.f_tmp[i] - self.f0[i]) * T::from_f64(1.0 / delt);
            }
        }
        let delt = (f64::EPSILON * clock.t.abs().max(FD_FLOOR)).sqrt();
        rhs.call(u, params, clock.shifted(T::from_f64(delt), delt), &mut self.f_tmp);
        for i in 0..n {
            self.ft[i] = (self.f_tmp[i] - self.f0[i]) * T::from_f64(1.0 / delt);
        }
    }

    /// [`Self::factor_w`] with the singular verdict as a value
    /// ([`crate::sens::linsolve::lu_factor_flag_g`]).
    fn factor_w_flag(&mut self, clock: &StepClock<T>, gamma: f64, by: &[T]) -> T {
        let n = self.n;
        let inv_gamma_h = clock.inv_times_dt(gamma);
        for idx in 0..n * n {
            self.w[idx] = -self.jac[idx];
        }
        for i in 0..n {
            self.w[i * n + i] = self.w[i * n + i] + inv_gamma_h;
        }
        crate::sens::linsolve::lu_factor_flag_g(&mut self.w, &mut self.piv, n, by)
    }

    /// `W = I/(γh) − J`, factored in place over the `J` [`refresh_jacobian`] left behind.
    ///
    /// This is the part that genuinely depends on `dt`, so it re-runs on every attempt —
    /// an `O(n³)` factorization, but no right-hand-side evaluations at all.
    fn factor_w(
        &mut self, clock: &StepClock<T>, gamma: f64, by: impl FnOnce(&Self) -> Vec<T>,
    ) -> Result<(), StepFailure> {
        let n = self.n;
        self.form_w(clock, gamma);
        if lu_factor_in_place_g(&mut self.w, &mut self.piv, n) {
            return Ok(());
        }
        self.form_w(clock, gamma);
        if self.jac_exact
            && crate::sens::linsolve::lu_factor_diagonal_g(&mut self.w, &mut self.piv, n)
        {
            let by: Vec<f64> = by(self).iter().map(|v| v.plain()).collect();
            let lu: Vec<f64> = self.w.iter().map(|v| v.plain()).collect();
            if weigh(&lu, n, &by) {
                return Ok(());
            }
        }
        Err(StepFailure::SingularW)
    }

    fn form_w(&mut self, clock: &StepClock<T>, gamma: f64) {
        let n = self.n;
        let inv_gamma_h = clock.inv_times_dt(gamma);
        for idx in 0..n * n {
            self.w[idx] = -self.jac[idx];
        }
        for i in 0..n {
            self.w[i * n + i] = self.w[i * n + i] + inv_gamma_h;
        }
    }

    /// What a step from `u` is weighed by ([`weigh`]).
    fn weighed_by(
        &self, u: &[T], clock: &StepClock<T>, method: OdeMethod, (abstol, reltol): (f64, f64),
    ) -> Vec<T> {
        let (n, h) = (self.n, clock.dt_times(1.0));
        let mut by = u[..n].to_vec();
        by.extend_from_slice(&self.f0[..n]);
        by.extend(self.ft[..n].iter().map(|&t| t * h));
        by.extend([abstol, reltol].map(T::from_f64));
        by.push(clock.inv_times_dt(method_gamma(method)));
        by.push(T::from_f64(match method {
            OdeMethod::Rosenbrock23 => 0.0,
            OdeMethod::Rodas4 => 1.0,
            _ => 2.0,
        }));
        by
    }

    /// One Rodas-family step from `(u, t)` over `dt`, filling `u_new` and `err`. Assumes
    /// [`build_and_factor_w`](Self::build_and_factor_w) already ran for this `(u, t, dt)`.
    #[inline(always)]
    fn rodas_stages<R: StageRhs<T> + ?Sized>(
        &mut self, rhs: &R, u: &[T], params: &[T], clock: &StepClock<T>, tab: &RosTableau,
    ) {
        let n = self.n;
        let s = tab.stages;
        // Every buffer cut to `n` up front, so the loops index without bounds checks; the
        // operations and their order are the per-element loop's.
        let Self { ks, u_tmp, f_tmp, f0, ft, rhs_tmp, u_new, err, w, piv, .. } = self;
        let (u_tmp, f_tmp, f0, ft) = (&mut u_tmp[..n], &mut f_tmp[..n], &f0[..n], &ft[..n]);
        let (rhs_tmp, u) = (&mut rhs_tmp[..n], &u[..n]);
        for i in 0..s {
            // u_i = u + Σ_{j<i} a_ij k_j, left to right.
            copy_state(u_tmp, u);
            for (j, kj) in ks[..i].iter().enumerate() {
                let wt = T::from_f64(tab.a[i][j]);
                let kj = &kj[..n];
                for idx in 0..n {
                    u_tmp[idx] = u_tmp[idx] + kj[idx] * wt;
                }
            }
            if i == 0 {
                // Stage 1 evaluates at (u, t), already in `f0`.
                copy_state(f_tmp, f0);
            } else {
                rhs.call(u_tmp, params, clock.at(tab.alpha[i]), f_tmp);
            }
            // rhs_i = f_i + h·γ_i·f_t + (1/h)·Σ_{j<i} c_ij k_j, left to right.
            let hd = clock.dt_times(tab.d[i]);
            for idx in 0..n {
                rhs_tmp[idx] = f_tmp[idx] + ft[idx] * hd;
            }
            for (j, kj) in ks[..i].iter().enumerate() {
                let wt = clock.over_dt(tab.c[i][j]);
                let kj = &kj[..n];
                for idx in 0..n {
                    rhs_tmp[idx] = rhs_tmp[idx] + kj[idx] * wt;
                }
            }
            copy_state(&mut ks[i][..n], rhs_tmp);
            lu_solve_in_place_g(w, piv, n, &mut ks[i][..n]);
        }
        // Stiffly accurate: b_i = a_{s,i} (i < s) and b_s = 1, so the solution is the last
        // stage's own state plus its increment — `u_tmp` still holds `u + Σ_{j<s} a_sj k_j`.
        // The embedded (order p−1) solution is `u_new − k_s`, hence `err = k_s`.
        let ks_last = &ks[s - 1][..n];
        for idx in 0..n {
            u_new[idx] = u_tmp[idx] + ks_last[idx];
            err[idx] = ks_last[idx];
        }
    }

    /// One `ode23s` step (Shampine & Reichelt 1997) from `(u, t)` over `dt`.
    ///
    /// The `k_i` here are **derivatives**, not increments: Shampine's `W̃ = I − γh·J` relates
    /// to the `W = I/(γh) − J` this workspace factors by `W̃ = γh·W`, so each of his solves
    /// is one back-solve against `W` scaled by `1/(γh)`.
    ///
    /// The stage-3 time-derivative term is `h·γ·f_t`. Some implementations (e.g.
    /// `OrdinaryDiffEq.jl`'s `Rosenbrock23`) scale it by `h` instead; `k₃` feeds only the
    /// error estimate, so the *solution* is identical either way, but the `h` variant was
    /// measured to give an `O(h²)`-per-step estimate of an `O(h³)` local error on a
    /// non-autonomous problem — ~100× too large, which would cost the controller a factor of
    /// ten in step size for nothing. `ros23_error_estimator_is_third_order` pins the choice.
    // Indexed loops walk several state vectors at once (`u`, `ks`, `rhs_tmp`, …); zipping
    // them would read worse than the formula they transcribe — same call as `sens::dual2`.
    #[allow(clippy::needless_range_loop)]
    #[inline(always)]
    fn ros23_stages<R: StageRhs<T> + ?Sized>(
        &mut self, rhs: &R, u: &[T], params: &[T], clock: &StepClock<T>,
    ) {
        let n = self.n;
        let inv_gh = clock.inv_times_dt(ROS23_GAMMA);
        let hgamma = clock.times_dt(ROS23_GAMMA);
        let half_h = clock.times_dt(0.5);
        let h = clock.h();

        // k₁ = W̃⁻¹(f₀ + hγ·f_t)
        for i in 0..n {
            self.rhs_tmp[i] = self.f0[i] + self.ft[i] * hgamma;
        }
        lu_solve_in_place_g(&self.w, &self.piv, n, &mut self.rhs_tmp);
        for i in 0..n {
            self.ks[0][i] = self.rhs_tmp[i] * inv_gh;
        }

        // f₁ = f(u + (h/2)·k₁, t + h/2)
        for i in 0..n {
            self.u_tmp[i] = u[i] + self.ks[0][i] * half_h;
        }
        rhs.call(&self.u_tmp, params, clock.at(0.5), &mut self.f_mid);

        // k₂ = W̃⁻¹(f₁ − k₁) + k₁
        for i in 0..n {
            self.rhs_tmp[i] = self.f_mid[i] - self.ks[0][i];
        }
        lu_solve_in_place_g(&self.w, &self.piv, n, &mut self.rhs_tmp);
        for i in 0..n {
            self.ks[1][i] = self.rhs_tmp[i] * inv_gh + self.ks[0][i];
        }

        // u_new = u + h·k₂  (the 2nd-order solution)
        for i in 0..n {
            self.u_new[i] = u[i] + self.ks[1][i] * h;
        }

        // k₃ = W̃⁻¹(f₂ − c₃₂(k₂ − f₁) − 2(k₁ − f₀) + hγ·f_t)
        rhs.call(&self.u_new, params, clock.end(), &mut self.f_tmp);
        let c32 = T::from_f64(ROS23_C32);
        let two = T::from_f64(2.0);
        for i in 0..n {
            self.rhs_tmp[i] = self.f_tmp[i] + self.ft[i] * hgamma
                - (self.ks[1][i] - self.f_mid[i]) * c32
                - (self.ks[0][i] - self.f0[i]) * two;
        }
        lu_solve_in_place_g(&self.w, &self.piv, n, &mut self.rhs_tmp);
        let sixth_h = clock.dt_over(6.0);
        for i in 0..n {
            let k3 = self.rhs_tmp[i] * inv_gh;
            self.err[i] = (self.ks[0][i] - self.ks[1][i] * two + k3) * sixth_h;
        }
    }
}

/// The error norm of a step over accessors: what the driver reads off a compiled run's value lane
/// (#2786), but for [`err_norm_over_tolerance`].
#[inline(always)]
pub fn ros_err_norm(
    n: usize, u_new: impl Fn(usize) -> f64, err: impl Fn(usize) -> f64, u: impl Fn(usize) -> f64,
    opts: &OdeSolverOptions,
) -> f64 {
    ros_err_norms(n, u_new, err, u, |_| 0.0, 0.0, opts).0
}

/// The error norm, and the largest it could be with other slopes ([`err_norm_over_tolerance`]):
/// that of `(1 + gh·|slope|)·err`. A `NaN` slope counts as none.
#[inline(always)]
fn ros_err_norms(
    n: usize, u_new: impl Fn(usize) -> f64, err: impl Fn(usize) -> f64, u: impl Fn(usize) -> f64,
    slope: impl Fn(usize) -> f64, gh: f64, opts: &OdeSolverOptions,
) -> (f64, f64) {
    let (mut acc, mut most) = (0.0, 0.0);
    for i in 0..n {
        let scale = scale_tol(opts.abstol, opts.reltol, u_new(i), u(i));
        let e = err(i) / scale;
        let e2 = e * e;
        acc += e2;
        // Multiplied first: the square of either may be out of range.
        let m = (1.0 + gh * slope(i).abs()) * e;
        let m = m * m;
        most += if m > e2 { m } else { e2 };
    }
    ((acc / n as f64).sqrt(), most / n as f64)
}

/// The error norm of a step, judged by the slope each state has over its own tolerance instead of
/// the slope at the one point `J` was taken at.
///
/// Every number a step computes went through `W⁻¹ = (I/(γh) − J)⁻¹`, its error estimate too: an
/// amount `r` the step misses in state `i` shows in the estimate as `r/(1 + γhλ)`, `λ = |J_ii|`.
/// That is right where `λ` is the rate at which a deviation dies out. The error test admits
/// deviations up to the state's `scale`, and over that distance the rate is the secant's,
/// `λ_s = |f_i(u + scale·e_i) − f_i(u)|/scale`. For `c' = q − k·cᵖ`, `p = 0.7`, at `c = 1e-30` the
/// two are about 1e9 and 60: `W` says that any inflow `q` leaves at once, every stage stays at
/// `q/λ`, the estimate is about `q/λ` and the inflow of the whole step is lost unseen. What is
/// missing is the same `r` over the secant's rate, so the estimate of state `i` is multiplied by
/// `(1 + γhλ)/(1 + γhλ_s)` where that is more than 1.
///
/// Where a slope holds over the tolerance the factor is 1 (up to rounding, for a linear field), and
/// the norm is returned as it came unless the new one fails the test. The secant is taken only
/// where a step that passed could fail with some slope. It leads away from zero, the way that stays
/// inside the field's domain; a `NaN` from it, or in a diagonal entry nobody filled, changes nothing.
///
/// `at(i, x)` is `f_i` with state `i` at `x`, the others and the time at the step's start.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn err_norm_over_tolerance(
    n: usize, method: OdeMethod, dt: f64, u_new: impl Fn(usize) -> f64, err: impl Fn(usize) -> f64,
    u: impl Fn(usize) -> f64, slope: impl Fn(usize) -> f64, f0: impl Fn(usize) -> f64,
    at: impl FnMut(usize, f64) -> f64, opts: &OdeSolverOptions,
) -> f64 {
    let gh = method_gamma(method) * dt;
    let (norm, most) = ros_err_norms(n, &u_new, &err, &u, &slope, gh, opts);
    if norm <= 1.0 && most > 1.0 {
        return with_secants(norm, n, gh, u_new, err, u, slope, f0, at, opts);
    }
    norm
}

/// [`err_norm_over_tolerance`] where a slope decides.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_secants(
    norm: f64, n: usize, gh: f64, u_new: impl Fn(usize) -> f64, err: impl Fn(usize) -> f64,
    u: impl Fn(usize) -> f64, slope: impl Fn(usize) -> f64, f0: impl Fn(usize) -> f64,
    mut at: impl FnMut(usize, f64) -> f64, opts: &OdeSolverOptions,
) -> f64 {
    let mut acc = norm * norm * n as f64;
    for i in 0..n {
        let scale = scale_tol(opts.abstol, opts.reltol, u_new(i), u(i));
        let (e, damped) = (err(i) / scale, 1.0 + gh * slope(i).abs());
        // The states left out stay at or below 1 whatever their slope.
        if damped * e.abs() > 1.0 {
            let away = if u(i) < 0.0 { -scale } else { scale };
            let secant = (at(i, u(i) + away) - f0(i)).abs() / scale;
            let more = damped / (1.0 + gh * secant);
            if more > 1.0 {
                acc += (e * more) * (e * more) - e * e;
            }
        }
    }
    let seen = (acc / n as f64).sqrt();
    if seen > 1.0 {
        seen
    } else {
        norm
    }
}

/// The stage count of a Rosenbrock `method`'s workspace (`ode23s` stores only k₁ and k₂: k₃
/// feeds the error estimate and dies with the step).
fn stage_count(method: OdeMethod) -> usize {
    match method {
        OdeMethod::Rosenbrock23 => 2,
        OdeMethod::Rodas4 => RODAS4.stages,
        OdeMethod::Rodas5P => RODAS5P.stages,
        other @ (OdeMethod::Rk45 | OdeMethod::Vern7 | OdeMethod::Auto | OdeMethod::Linear) => {
            unreachable!("{other:?} does not use the Rosenbrock stepper")
        }
    }
}

/// Where `u_new` sits in a [`RosStepper`]'s carried state (`f0, jac, ft, u_tmp, u_new, err,
/// ks…, usable`).
pub fn ros_u_new_at(n: usize) -> usize {
    3 * n + n * n
}

/// Where the carried usability flag sits (see [`ros_u_new_at`]).
pub fn ros_usable_at(n: usize, method: OdeMethod) -> usize {
    ros_u_new_at(n) + 2 * n + stage_count(method) * n
}

/// The step start is `f0`/`J`/`f_t` at `(u, t)`, which an accepted step moves.
pub const START_KEPT_ON_ACCEPT: bool = false;

/// A [`RosStepper`]'s continuous extension (component `i`), `ks(j)` stage `j`'s component and
/// `u_new_i` the proposed state's.
#[inline(always)]
pub fn ros_interp<T: PkNum>(
    method: OdeMethod, ks: impl Fn(usize) -> T, theta: f64, u_old_i: T, u_new_i: T, dt: f64,
) -> T {
    match method {
        OdeMethod::Rodas4 => RODAS4.interpolate(theta, u_old_i, u_new_i, ks),
        OdeMethod::Rodas5P => RODAS5P.interpolate(theta, u_old_i, u_new_i, ks),
        // `ode23s`'s continuous extension (Shampine & Reichelt): a quadratic in `Θ` over
        // the two stage *derivatives*, exact at both ends (`Θ = 0 → y₀`;
        // `Θ = 1 → y₀ + h·k₂ = u_new`).
        _ => {
            let d = ROS23_GAMMA;
            let c1 = theta * (1.0 - theta) / (1.0 - 2.0 * d);
            let c2 = theta * (theta - 2.0 * d) / (1.0 - 2.0 * d);
            u_old_i + (ks(0) * T::from_f64(c1) + ks(1) * T::from_f64(c2)) * T::from_f64(dt)
        }
    }
}

/// The Rosenbrock family packaged as a [`Stepper`](super::solver::Stepper): workspace,
/// tableau, and the method's continuous extension. Everything else — step-size control, the
/// `saveat` contract, `min_dt` force-accept, soft sampling, event root-finding, statistics —
/// comes from the shared drivers in [`super::solver`], so a new consumer written against
/// `Stepper` gets every method at once and no method needs per-consumer wiring.
pub struct RosStepper<T> {
    ws: RosWorkspace<T>,
    method: OdeMethod,
    /// Whether the last attempt produced a usable `u_new` (false only on a singular `W`).
    usable: bool,
    /// A recording type's verdict on the last attempt's `W` (#2786): `1` or `0` as data,
    /// carried for the run's driver to read; every other type's is `usable`'s.
    usable_t: T,
    /// `(abstol, reltol)` of the solve a recording is made for ([`weigh`]).
    tol: (f64, f64),
    /// Whether `ws.f0` / `ws.jac` / `ws.ft` still describe the current `(u, t)`.
    ///
    /// Set once they are built and cleared in [`on_accept`](super::solver::Stepper::on_accept),
    /// which is the only event that moves `(u, t)`. A *rejected* attempt changes `dt` alone,
    /// so the retry reuses them and pays for the factorization only.
    jac_valid: bool,
}

impl<T: PkNum> RosStepper<T> {
    pub fn new(n: usize, method: OdeMethod) -> Self {
        let stages = stage_count(method);
        Self {
            ws: RosWorkspace::new(n, stages),
            method,
            usable: false,
            usable_t: T::from_f64(0.0),
            tol: (0.0, 0.0),
            jac_valid: false,
        }
    }
}

impl<T: PkNum> RosStepper<T> {
    /// [`Stepper::attempt`](super::solver::Stepper::attempt) over any [`StageRhs`], so the
    /// direct path is monomorphized and inlined; `rhs` keys the registrations.
    /// Non-recording: an attempt is judged on the value lane. A recording type records `StepBody::step`, which judges nothing; the `f64` driver runs it.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn attempt_with<R: StageRhs<T> + ?Sized>(
        &mut self, stage: &R, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T], t: f64,
        dt: f64, opts: &OdeSolverOptions,
    ) -> f64 {
        let gamma = method_gamma(self.method);
        let clock = StepClock::new(t, dt);
        // `(u, t)` only moves on an accepted step, so after a rejection `f0`, `J` and `f_t`
        // are still the ones this step start needs — see `RosWorkspace::refresh_jacobian`.
        if !self.jac_valid {
            self.ws.refresh_jacobian(stage, rhs, u, params, &clock);
            self.jac_valid = true;
        }

        let (method, tol) = (self.method, (opts.abstol, opts.reltol));
        let by = |ws: &RosWorkspace<T>| ws.weighed_by(u, &clock, method, tol);
        if self.ws.factor_w(&clock, gamma, by).is_err() {
            // Singular `W`: no stage could be solved, so there is no `u_new` to score or to
            // force-accept. The driver shrinks `dt`, or gives up at `min_dt`.
            self.usable = false;
            return f64::INFINITY;
        }
        self.usable = true;
        match self.method {
            OdeMethod::Rosenbrock23 => self.ws.ros23_stages(stage, u, params, &clock),
            OdeMethod::Rodas4 => self.ws.rodas_stages(stage, u, params, &clock, &RODAS4),
            OdeMethod::Rodas5P => self.ws.rodas_stages(stage, u, params, &clock, &RODAS5P),
            other @ (OdeMethod::Rk45 | OdeMethod::Vern7 | OdeMethod::Auto | OdeMethod::Linear) => {
                unreachable!("{other:?} does not use the Rosenbrock stepper")
            }
        }
        let RosWorkspace { n, jac, f0, u_new, err, u_tmp, f_tmp, .. } = &mut self.ws;
        let n = *n;
        // The stages are done with `u_tmp` and `f_tmp`: every read-out is off `u_new` and `ks`.
        let at = |i: usize, x: f64| {
            u_tmp[..n].copy_from_slice(&u[..n]);
            u_tmp[i] = T::from_f64(x);
            stage.call(u_tmp, params, clock.start(), f_tmp);
            f_tmp[i].plain()
        };
        err_norm_over_tolerance(
            n,
            self.method,
            dt,
            |i| u_new[i].plain(),
            |i| err[i].plain(),
            |i| u[i].plain(),
            |i| jac[i * n + i].plain(),
            |i| f0[i].plain(),
            at,
            opts,
        )
    }
}

impl<T: PkNum> super::solver::StepBody<T> for RosStepper<T> {
    fn set_tolerances(&mut self, opts: &OdeSolverOptions) {
        self.tol = (opts.abstol, opts.reltol);
    }
    fn start(
        &mut self, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T],
        clock: &StepClock<T>,
    ) {
        self.ws.refresh_jacobian(rhs, rhs, u, params, clock);
        self.jac_valid = true;
    }
    fn step(
        &mut self, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T],
        clock: &StepClock<T>,
    ) {
        self.jac_valid = true;
        let gamma = method_gamma(self.method);
        let (method, tol) = (self.method, self.tol);
        if T::RECORDS_BRANCHES {
            // A singular `W` is a rejected attempt at run time, not a different recording.
            let by = self.ws.weighed_by(u, clock, method, tol);
            self.usable_t = self.ws.factor_w_flag(clock, gamma, &by);
            self.usable = true;
        } else {
            let by = |ws: &RosWorkspace<T>| ws.weighed_by(u, clock, method, tol);
            self.usable = self.ws.factor_w(clock, gamma, by).is_ok();
            self.usable_t = T::from_f64(if self.usable { 1.0 } else { 0.0 });
            if !self.usable {
                return;
            }
        }
        match self.method {
            OdeMethod::Rosenbrock23 => self.ws.ros23_stages(rhs, u, params, clock),
            OdeMethod::Rodas4 => self.ws.rodas_stages(rhs, u, params, clock, &RODAS4),
            OdeMethod::Rodas5P => self.ws.rodas_stages(rhs, u, params, clock, &RODAS5P),
            other @ (OdeMethod::Rk45 | OdeMethod::Vern7 | OdeMethod::Auto | OdeMethod::Linear) => {
                unreachable!("{other:?} does not use the Rosenbrock stepper")
            }
        }
    }
    fn carried_into(&self, out: &mut Vec<T>) {
        let w = &self.ws;
        out.clear();
        for v in [&w.f0, &w.jac, &w.ft, &w.u_tmp, &w.u_new, &w.err].into_iter().chain(w.ks.iter()) {
            out.extend_from_slice(v);
        }
        out.push(self.usable_t);
    }
    fn set_carried(&mut self, v: &[T]) {
        let w = &mut self.ws;
        let mut at = 0;
        for dst in [&mut w.f0, &mut w.jac, &mut w.ft, &mut w.u_tmp, &mut w.u_new, &mut w.err]
            .into_iter()
            .chain(w.ks.iter_mut())
        {
            let m = dst.len();
            dst.copy_from_slice(&v[at..at + m]);
            at += m;
        }
        // A recording type (#2786) reads its carried state as variables: its step decides
        // `usable` itself (the factorization's guarded verdict), never from a carried value.
        self.usable = T::RECORDS_BRANCHES || v[at].plain() == 1.0;
        self.jac_valid = true;
    }
}

impl<T: PkNum> super::solver::Stepper<T> for RosStepper<T> {
    fn attempt(
        &mut self, rhs: &crate::ode::solver::RhsG<'_, T>, u: &[T], params: &[T], t: f64, dt: f64,
        opts: &OdeSolverOptions,
    ) -> f64 {
        // A registered `f64` right-hand side runs its machine code directly at every stage
        // and Jacobian column: the same values, without the closures.
        if let Some(direct) = registered_direct(rhs) {
            return self.attempt_with(&DirectCall { direct, rhs }, rhs, u, params, t, dt, opts);
        }
        self.attempt_with(rhs, rhs, u, params, t, dt, opts)
    }

    fn u_new(&self) -> &[T] {
        &self.ws.u_new
    }

    fn interpolate_component(&self, theta: f64, u_old: &[T], dt: f64, i: usize) -> T {
        let ks = &self.ws.ks;
        ros_interp(self.method, |j| ks[j][i], theta, u_old[i], self.ws.u_new[i], dt)
    }

    fn on_accept(&mut self) {
        // `(u, t)` has moved, so the cached `f0` / `J` / `f_t` describe the previous step.
        self.jac_valid = START_KEPT_ON_ACCEPT;
    }

    fn err_exp(&self) -> f64 {
        method_err_exp(self.method)
    }

    fn attempt_usable(&self) -> bool {
        self.usable
    }
}

#[cfg(test)]
#[path = "rosenbrock_tests.rs"]
pub mod tests;
