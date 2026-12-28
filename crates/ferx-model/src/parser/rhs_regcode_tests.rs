//! `rhs_regcode` is a translation of the interpreter, so its tests are bit-identity tests:
//! every value the compiled program writes must be the interpreter's, bit for bit, on
//! `f64` and on the dual types the adjoint records over.
use super::super::{
    eval_statements_g, eval_statements_indexed_with_stack, parse_model_string, ModelTimeGuard,
    OdeRhsProgram,
};
use super::{RhsLayout, RhsRegProgram};
use crate::sens::dual2::Dual2;
use crate::sens::num::vm::VmNum;
use crate::sens::num::PkNum;

/// xorshift64*, so the generated programs are the same on every run.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random expression over the RHS's names, using every operation the compiler
/// translates (and literals that hit the guards: a near-zero divisor, `ln` and `sqrt` of a
/// non-positive value, `0^x`).
fn expr(rng: &mut Rng, names: &[&str], depth: usize) -> String {
    if depth == 0 || rng.below(4) == 0 {
        return match rng.below(6) {
            0 => format!("{:.6}", rng.unit() * 4.0 - 1.0),
            1 => ["1e-40", "0", "2", "0.5", "-3"][rng.below(5)].to_string(),
            2 => "TIME".to_string(),
            _ => names[rng.below(names.len())].to_string(),
        };
    }
    let a = expr(rng, names, depth - 1);
    let b = expr(rng, names, depth - 1);
    match rng.below(16) {
        // An inline `if`, nested when an arm draws another, and the `min`/`max` that
        // desugar to one. An arm that ends in a leaf fuses with the op after the `if` on the
        // else path only (`x + (if (…) a else B)`), which `conditional` must reproduce.
        12 => format!("(if ({}) {a} else {b})", cond(rng, names, depth - 1)),
        13 => format!("min({a}, {b})"),
        14 => format!("max({a}, {b})"),
        15 => format!("sqrt({a})"),
        0 => format!("({a} + {b})"),
        1 => format!("({a} - {b})"),
        2 => format!("({a} * {b})"),
        3 => format!("({a} / {b})"),
        4 => format!("({a} ^ 2)"),
        5 => format!("exp({a} / 8)"),
        6 => format!("ln({a})"),
        7 => format!("abs({a})"),
        8 => ["floor", "ceil", "round"][rng.below(3)].to_string() + &format!("({a})"),
        9 => format!("(-{a})"),
        10 => format!("(2 - {a})"),
        _ => format!("({a} * 3)"),
    }
}

/// A random condition: every comparison, the connectives and `present`, over operands that
/// are equal often enough (the seeds hold zeros) for `==`, `<=` and `>=` to split.
fn cond(rng: &mut Rng, names: &[&str], depth: usize) -> String {
    let d = depth.min(1);
    match rng.below(9) {
        0 => format!("({}) && ({})", cond(rng, names, 0), cond(rng, names, 0)),
        1 => format!("({}) || ({})", cond(rng, names, 0), cond(rng, names, 0)),
        2 => format!("!({})", cond(rng, names, 0)),
        3 => format!("present({})", expr(rng, names, d)),
        _ => {
            // A left operand opening with `(` parses as a parenthesised condition, so it
            // is a leaf.
            let op = ["<", "<=", ">", ">=", "==", "!="][rng.below(6)];
            format!("{} {op} {}", expr(rng, names, 0), expr(rng, names, d))
        }
    }
}

/// A model whose `[odes]` block is `odes`, parsed by the production parser.
fn program(odes: &str) -> OdeRhsProgram {
    program_states(3, odes)
}

/// [`program`] with `n` states `x1…xn` (observing `x2`).
fn program_states(n: usize, odes: &str) -> OdeRhsProgram {
    let states = (1..=n).map(|i| format!("x{i}")).collect::<Vec<_>>().join(", ");
    let text = format!(
        "[parameters]
  theta TVA(1.0, 0.01, 10.0)
  theta TVB(2.0, 0.01, 10.0)
           theta TVC(0.5, 0.01, 10.0)
  omega ETA_A ~ 0.1
  sigma S ~ 0.1 (sd)

         [individual_parameters]
  A = TVA * exp(ETA_A)
  B = TVB
  C = TVC

         [structural_model]
  ode(obs_cmt=x2, states=[{states}])

         [odes]
{odes}

[error_model]
  DV ~ proportional(S)
"
    );
    let model = parse_model_string(&text).unwrap_or_else(|e| {
        panic!(
            "{e}
{text}"
        )
    });
    model.ode_spec.unwrap().rhs_program.unwrap()
}

fn random_odes(rng: &mut Rng) -> String {
    let mut names = vec!["x1", "x2", "x3", "A", "B", "C"];
    let mut lines = Vec::new();
    // Local assignments: a later expression reads the assigned value, not the slot's
    // value on entry (the renaming `lower` does).
    for local in ["L1", "L2"] {
        if rng.below(2) == 0 {
            lines.push(format!("  {local} = {}", expr(rng, &names, 3)));
            names.push(local);
        }
    }
    for s in ["x1", "x2", "x3"] {
        lines.push(format!("  d/dt({s}) = {}", expr(rng, &names, 4)));
    }
    lines.join("\n")
}

/// Values that reach the guards: negatives, zeros, one tiny value.
fn seed_values(rng: &mut Rng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| match i % 5 {
            0 => rng.unit() * 6.0 - 3.0,
            1 => 0.0,
            2 => 1e-35,
            _ => rng.unit() * 3.0,
        })
        .collect()
}

fn layout(prog: &OdeRhsProgram) -> RhsLayout<'_> {
    RhsLayout {
        n_vars: prog.n_vars_total,
        state_count: prog.state_count,
        indiv_to_params_slot: &prog.indiv_to_params_slot,
        seed_slots: [prog.time_slot, prog.tafd_slot, prog.tad_slot, prog.macheps_slot],
    }
}

/// `vars` as the binding fills them from `u`, `params` and `seeds` (locals zero).
fn bind<T: VmNum>(prog: &OdeRhsProgram, u: &[T], params: &[T], seeds: &[T; 4]) -> Vec<T> {
    let mut vars = vec![T::from_f64(0.0); prog.n_vars_total];
    vars[..prog.state_count].copy_from_slice(&u[..prog.state_count]);
    for (i, &slot) in prog.indiv_to_params_slot.iter().enumerate() {
        vars[prog.state_count + i] = params[slot];
    }
    for (k, slot) in
        [prog.time_slot, prog.tafd_slot, prog.tad_slot, prog.macheps_slot].into_iter().enumerate()
    {
        if let Some(v) = vars.get_mut(slot) {
            *v = seeds[k];
        }
    }
    vars
}

fn bits_eq<T: VmNum>(a: &[T], b: &[T]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same_bits(y))
}

/// Compiled vs the generic interpreter on one `T`; whether the program compiled.
fn check_on<T: VmNum>(
    prog: &OdeRhsProgram, u: &[T], params: &[T], seeds: &[T; 4], label: &str,
) -> bool {
    let Ok(reg) = RhsRegProgram::compile(&prog.stmts, &layout(prog)) else {
        return false;
    };
    let mut vars = bind(prog, u, params, seeds);
    let (mut du_ref, mut du_reg) = (vec![T::from_f64(9.0); 3], vec![T::from_f64(9.0); 3]);
    let mut stack = Vec::new();
    let _time = ModelTimeGuard::enter(1.75);
    eval_statements_g::<T>(
        &prog.stmts,
        &[],
        &[],
        &[],
        &mut vars,
        Some(&mut du_ref),
        &mut stack,
        &[],
        &[],
    );
    let mut regs = vec![T::from_f64(0.0); reg.n_regs()];
    reg.run(u, params, seeds, &mut du_reg, &mut regs);
    assert!(bits_eq(&du_ref, &du_reg), "{label}: du differs");
    true
}

#[test]
fn compiled_rhs_is_the_interpreter_bit_for_bit_on_random_programs() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut compiled = 0;
    let n_params = crate::types::EXT_PARAMS_LEN;
    for case in 0..250 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let raw_u = seed_values(&mut rng, 3);
        let raw_p = seed_values(&mut rng, n_params);
        let raw_s = [1.75, rng.unit() * 5.0, rng.unit() * 2.0, f64::EPSILON];
        let label = format!("case {case}:\n{odes}");

        // f64 against the production `f64` interpreter (`eval_bytecode`'s lane VM), which
        // is the evaluator the scalar RHS replaced.
        if let Ok(reg) = RhsRegProgram::compile(&prog.stmts, &layout(&prog)) {
            let mut vars = bind(&prog, &raw_u, &raw_p, &raw_s);
            let (mut du_ref, mut du_reg) = (vec![9.0; 3], vec![9.0; 3]);
            let mut stack = Vec::new();
            let _time = ModelTimeGuard::enter(1.75);
            eval_statements_indexed_with_stack(
                &prog.stmts,
                &[],
                &[],
                &[],
                &mut vars,
                Some(&mut du_ref),
                &[],
                &mut stack,
            );
            let mut regs = vec![0.0; reg.n_regs()];
            reg.run(&raw_u, &raw_p, &raw_s, &mut du_reg, &mut regs);
            assert!(bits_eq(&du_ref, &du_reg), "{label}\nf64: du {du_ref:?} vs {du_reg:?}");
        }
        // The forward dual `Dual2` (value, tangents and the full Hessian all compared).
        let lift_1 = |x: &[f64]| -> Vec<Dual2<2>> {
            x.iter()
                .enumerate()
                .map(|(i, &v)| Dual2::<2>::var(v, i % 2) * Dual2::constant(0.5 + i as f64 / 7.0))
                .collect()
        };
        let (u1, p1, s1) = (lift_1(&raw_u), lift_1(&raw_p), lift_1(&raw_s));
        let s1: [Dual2<2>; 4] = [s1[0], s1[1], s1[2], s1[3]];
        compiled +=
            usize::from(check_on(&prog, &u1, &p1, &s1, &format!("{label}\nfirst-order seeds")));
        let lift_2 = |x: &[f64]| -> Vec<Dual2<2>> {
            x.iter()
                .enumerate()
                .map(|(i, &v)| {
                    let a = <Dual2<2> as PkNum>::var(v, i % 2);
                    a * a * Dual2::constant(0.25) + <Dual2<2> as PkNum>::var(0.3, (i + 1) % 2)
                })
                .collect()
        };
        let (u2, p2, s2) = (lift_2(&raw_u), lift_2(&raw_p), lift_2(&raw_s));
        let s2: [Dual2<2>; 4] = [s2[0], s2[1], s2[2], s2[3]];
        check_on(&prog, &u2, &p2, &s2, &format!("{label}\nsecond-order seeds"));
    }
    // The generator only emits translatable programs, so they all compile; a collapse
    // here means the compiler started declining and the test checks nothing.
    assert_eq!(compiled, 250, "only {compiled} programs compiled");
}

#[test]
fn a_program_outside_the_translatable_shape_is_not_compiled() {
    // The ops whose f64 meaning the generic primitives do not reproduce.
    for odes in [
        "  d/dt(x1) = tanh(x1)\n  d/dt(x2) = -x2\n  d/dt(x3) = 0",
        "  d/dt(x1) = inv_logit(x1)\n  d/dt(x2) = -x2\n  d/dt(x3) = 0",
        "  d/dt(x1) = logit(x1)\n  d/dt(x2) = -x2\n  d/dt(x3) = 0",
    ] {
        let prog = program(odes);
        assert!(RhsRegProgram::compile(&prog.stmts, &layout(&prog)).is_err(), "{odes}");
        assert!(prog.reg.is_none(), "{odes}");
    }
    // And the production program carries the compiled form when it translates, an inline
    // `if` included (#2680).
    let prog = program("  d/dt(x1) = -A * x1\n  d/dt(x2) = A * x1 - B * x2\n  d/dt(x3) = C");
    assert!(prog.reg.is_some());
    let prog = program("  d/dt(x1) = if (x1 < 1) A else B\n  d/dt(x2) = -x2\n  d/dt(x3) = 0");
    assert!(prog.reg.is_some());
    // `sqrt` translates (#2844).
    let prog = program("  d/dt(x1) = sqrt(x1)\n  d/dt(x2) = -x2\n  d/dt(x3) = 0");
    assert!(prog.reg.is_some());
}

/// The register code's result, with the native function switched off.
fn run_without_jit<T: VmNum>(reg: &RhsRegProgram, u: &[T], p: &[T], s: &[T; 4]) -> Vec<T> {
    let mut du = vec![T::from_f64(9.0); 3];
    let mut regs = vec![T::from_f64(0.0); reg.n_regs()];
    super::RHS_JIT_DISABLED.with(|c| c.set(true));
    reg.run(u, p, s, &mut du, &mut regs);
    super::RHS_JIT_DISABLED.with(|c| c.set(false));
    du
}

/// Native vs register code on one `T`.
fn check_native<T: VmNum>(reg: &RhsRegProgram, x: (&[T], &[T], &[T; 4]), label: &str) {
    assert!(
        reg.has_native::<T>(),
        "{label}: no native function for {}",
        std::any::type_name::<T>()
    );
    let want = run_without_jit(reg, x.0, x.1, x.2);
    let mut got = vec![T::from_f64(9.0); 3];
    let mut regs = vec![T::from_f64(0.0); reg.n_regs()];
    reg.run(x.0, x.1, x.2, &mut got, &mut regs);
    assert!(bits_eq(&want, &got), "{label}: native du differs ({})", std::any::type_name::<T>());
}

#[test]
fn native_rhs_is_the_register_code_bit_for_bit_on_random_programs() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let n_params = crate::types::EXT_PARAMS_LEN;
    for case in 0..250 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let reg = RhsRegProgram::compile(&prog.stmts, &layout(&prog))
            .unwrap_or_else(|e| panic!("case {case} did not compile ({e:?}):\n{odes}"));
        let raw_u = seed_values(&mut rng, 3);
        let raw_p = seed_values(&mut rng, n_params);
        let raw_s = [1.75, rng.unit() * 5.0, rng.unit() * 2.0, f64::EPSILON];
        let label = format!("case {case}:\n{odes}");
        let _time = ModelTimeGuard::enter(1.75);
        let raw = (&raw_u[..], &raw_p[..], &raw_s);
        check_native(&reg, raw, &label);
    }
}

/// The reverse pass of one program over one layout, two ways: interpreted, and as
/// forward-mode tangents of the same scalar code (`ir::interpret_tangent`, one input
/// direction at a time), the exact oracle. Returns the worst relative difference against
/// the oracle.
fn check_reverse(
    reg: &RhsRegProgram, layout: super::ir::Layout, rng: &mut Rng, label: &str,
) -> f64 {
    use super::ir;
    let w = layout.lanes();
    let fwd = ir::forward(&reg.code, reg.n_regs, layout);
    let rev = ir::reverse(&fwd);
    let n_params = crate::types::EXT_PARAMS_LEN;
    let lanes_of = |rng: &mut Rng, n: usize, first: &mut dyn FnMut(&mut Rng) -> f64| -> Vec<f64> {
        (0..n * w).map(|j| if j % w == 0 { first(rng) } else { rng.unit() * 2.0 - 1.0 }).collect()
    };
    let u = lanes_of(rng, 3, &mut |r: &mut Rng| r.unit() * 4.0 + 0.1);
    let p = lanes_of(rng, n_params, &mut |r: &mut Rng| r.unit() * 3.0 + 0.2);
    let mut sd = lanes_of(rng, 4, &mut |r: &mut Rng| r.unit() * 2.0);
    sd[3 * w] = f64::EPSILON;
    let du_bar: Vec<f64> = (0..3 * w).map(|_| rng.unit() * 2.0 - 1.0).collect();
    // Interpreted reverse pass.
    let (mut ub, mut pb, mut sb) = (vec![0.0; u.len()], vec![0.0; p.len()], vec![0.0; sd.len()]);
    {
        let (mut u_, mut p_, mut s_, mut du_) =
            (u.clone(), p.clone(), sd.clone(), vec![0.0; 3 * w]);
        let mut db = du_bar.clone();
        ir::interpret(
            &rev,
            &mut [&mut u_, &mut p_, &mut s_, &mut du_, &mut ub, &mut pb, &mut sb, &mut db],
        );
    }
    let du = vec![0.0; 3 * w];
    // The oracle: one forward tangent per input location.
    let mut worst = 0.0f64;
    let groups: [(usize, &Vec<f64>, &Vec<f64>); 3] = [(0, &u, &ub), (1, &p, &pb), (2, &sd, &sb)];
    for (g, xs, bar) in groups {
        for j in 0..xs.len() {
            let mut d =
                vec![vec![0.0; u.len()], vec![0.0; p.len()], vec![0.0; sd.len()], vec![0.0; 3 * w]];
            d[g][j] = 1.0;
            ir::interpret_tangent(&fwd, &[&u, &p, &sd, &du], &mut d);
            let want: f64 = d[3].iter().zip(&du_bar).map(|(a, b)| a * b).sum();
            let got = bar[j];
            // An overflowed value (an `exp` past `f64::MAX`) makes the forward tangent of an
            // input it does not read `0·∞ = NaN`, where the adjoint is an honest `0`. The
            // converse — a non-finite adjoint against a finite tangent, as a dead `if` arm
            // leaking into the reverse pass would give — is still a failure.
            if want.is_nan() {
                continue;
            }
            assert!(
                want.is_finite() == got.is_finite(),
                "{label}: input ({g}, {j}): reverse {got} vs forward {want}"
            );
            if want.is_finite() {
                let rel = (got - want).abs() / (1.0 + want.abs());
                worst = worst.max(rel);
            }
        }
    }
    worst
}

#[test]
fn the_reverse_pass_is_the_forward_tangents_transposed_on_random_programs() {
    use super::ir::Layout;
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let layouts = [
        Layout::F64,
        Layout { n: 2, m: 0, th: false, wide: false, tan: 0 },
        Layout { n: 8, m: 0, th: false, wide: true, tan: 0 },
        Layout { n: 2, m: 3, th: false, wide: false, tan: 0 },
        Layout { n: 2, m: 1, th: true, wide: false, tan: 0 },
    ];
    let mut worst = 0.0f64;
    for case in 0..60 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let reg = RhsRegProgram::compile(&prog.stmts, &layout(&prog))
            .unwrap_or_else(|e| panic!("case {case} did not compile ({e:?}):\n{odes}"));
        for &l in &layouts {
            let label = format!("case {case} {l:?}:\n{odes}");
            worst = worst.max(check_reverse(&reg, l, &mut rng, &label));
        }
    }
    // Measured: the reverse accumulation order against the forward one, rounding only.
    assert!(worst < 1e-12, "worst relative difference {worst:e}");
    eprintln!("reverse pass vs forward tangents: worst relative difference {worst:e}");
}

/// `ir::tangent_rows` (#2980) on random programs: its tangent-free instructions form a prefix —
/// none reads a tangent argument or a later value, so a multi-seed call may run them once —
/// and, run whole per seed, it gives each seed's output tangents as the independent forward
/// oracle (`ir::interpret_tangent`) does. A wrong partition (a tangent instruction left in the
/// prefix, a host call split) fails the first check; a wrong tangent rule or a misplaced
/// tangent argument the second.
#[test]
fn tangent_rows_split_the_primal_from_each_seeds_tangent_on_random_programs() {
    use super::ir::{self, Inst, Layout};
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    let n_params = crate::types::EXT_PARAMS_LEN;
    let layouts = [Layout::F64, Layout { n: 2, m: 0, th: false, wide: false, tan: 0 }];
    let (mut worst, mut checked) = (0.0f64, 0usize);
    for case in 0..60 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let reg = RhsRegProgram::compile(&prog.stmts, &layout(&prog))
            .unwrap_or_else(|e| panic!("case {case} did not compile ({e:?}):\n{odes}"));
        for &l in &layouts {
            let w = l.lanes();
            let fwd = ir::forward(&reg.code, reg.n_regs, l);
            let Some((rows, prefix)) = ir::tangent_rows(&fwd) else {
                continue;
            };
            let n = fwd.n_args;
            for (i, inst) in rows.insts[..prefix].iter().enumerate() {
                if let Inst::Load { arg, .. } | Inst::Store { arg, .. } = *inst {
                    assert!(
                        arg < n || arg == n + 2,
                        "case {case}: prefix instruction {i} reads tangent argument {arg}"
                    );
                }
                for x in ir::value_operands(inst) {
                    assert!(
                        (x as usize) < prefix,
                        "case {case}: prefix instruction {i} reads value {x} past the prefix"
                    );
                }
            }
            let lanes = |rng: &mut Rng, k: usize| -> Vec<f64> {
                (0..k * w).map(|_| rng.unit() * 2.0 + 0.1).collect()
            };
            let u = lanes(&mut rng, 3);
            let pv = lanes(&mut rng, n_params);
            let sd = vec![1.75, rng.unit() * 5.0, rng.unit() * 2.0, f64::EPSILON]
                .into_iter()
                .flat_map(|v| std::iter::once(v).chain(std::iter::repeat_n(0.0, w - 1)))
                .collect::<Vec<f64>>();
            for _seed in 0..3 {
                let tu: Vec<f64> = (0..u.len()).map(|_| rng.unit() * 2.0 - 1.0).collect();
                let tp: Vec<f64> = (0..pv.len()).map(|_| rng.unit() * 2.0 - 1.0).collect();
                let mut want = vec![tu.clone(), tp.clone(), vec![0.0; sd.len()], vec![0.0; 3 * w]];
                ir::interpret_tangent(&fwd, &[&u, &pv, &sd, &vec![0.0; 3 * w]], &mut want);
                let (mut u_, mut p_, mut s_, mut du) =
                    (u.clone(), pv.clone(), sd.clone(), vec![0.0; 3 * w]);
                let (mut tu_, mut tp_, mut ts, mut tdu) =
                    (tu.clone(), tp.clone(), vec![0.0; sd.len()], vec![0.0; 3 * w]);
                ir::interpret(
                    &rows,
                    &mut [
                        &mut u_, &mut p_, &mut s_, &mut du, &mut tu_, &mut tp_, &mut ts, &mut tdu,
                    ],
                );
                for (j, (&got, &exp)) in tdu.iter().zip(&want[3]).enumerate() {
                    if exp.is_nan() {
                        continue;
                    }
                    assert!(
                        got.is_finite() == exp.is_finite(),
                        "case {case} {l:?}: output tangent {j}: {got} vs {exp}"
                    );
                    if exp.is_finite() {
                        assert!(got.is_finite() && exp.is_finite());
                        worst = worst.max((got - exp).abs() / (1.0 + exp.abs()));
                    }
                }
                checked += 1;
            }
        }
    }
    // Every draw splits, dead-arm masks included (a forward needs none).
    assert!(checked == 360, "the fixture must exercise the split: {checked} seeds");
    eprintln!("tangent rows vs forward oracle: worst {worst:e} over {checked} seeds");
    assert!(worst < 1e-12, "worst relative difference {worst:e}");
}

/// A direction known to be zero is left out as the tangent is made ([`ir::tangent`]'s `zero`): the
/// same function, to the operation count, as making it and folding it away, and the same bits.
#[test]
fn a_direction_known_to_be_zero_is_never_made() {
    use super::ir::{self, Layout};
    use super::kernel_jit::fold_with;
    const K: usize = 3;
    let mut rng = Rng(0x5851_F42D_4C95_7F2D);
    let (mut fewer, mut live) = (0, 0);
    for case in 0..40 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let reg = RhsRegProgram::compile(&prog.stmts, &layout(&prog))
            .unwrap_or_else(|e| panic!("case {case} did not compile ({e:?}):\n{odes}"));
        let rev = ir::reverse(&ir::forward(&reg.code, reg.n_regs, Layout::F64));
        let lens = [3, crate::types::EXT_PARAMS_LEN, 4, 3].repeat(2);
        // Every third input tangent stays, the direction moving with the input.
        let zero = |arg: u8, off: u32| arg < 12 && (off as usize / K + off as usize % K) % K != 0;
        let made = |f: ir::Func| {
            let f = fold_with(&f, |arg, off| (arg >= 8 && zero(arg, off)).then_some(0.0));
            ir::dedup_calls(f, 0).0
        };
        let (dense, sparse) =
            (ir::tangent(&rev, K, 0, |_, _| false).0, ir::tangent(&rev, K, 0, zero).0);
        fewer += usize::from(sparse.insts.len() < dense.insts.len());
        let (dense, sparse) = (made(dense), made(sparse));
        // A fold shares its two constants with none of the function's own.
        let ops =
            |f: &ir::Func| f.insts.iter().filter(|i| !matches!(i, ir::Inst::Const(_))).count();
        assert_eq!(ops(&dense), ops(&sparse), "case {case}\n{odes}");
        let mut draw =
            |n: usize, lo: f64| -> Vec<f64> { (0..n).map(|_| rng.unit() * 3.0 + lo).collect() };
        let mut args: Vec<Vec<f64>> = lens.iter().map(|&n| draw(n, 0.2)).collect();
        args.extend(lens.iter().map(|&n| draw(K * n, -1.5)));
        for (arg, v) in args.iter_mut().enumerate().skip(8) {
            for (off, x) in v.iter_mut().enumerate() {
                if zero(arg as u8, off as u32) {
                    *x = 0.0;
                }
            }
        }
        let run = |f: &ir::Func| {
            let mut out = args.clone();
            ir::interpret(f, &mut out.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>());
            out
        };
        for (arg, (a, b)) in run(&dense).iter().zip(&run(&sparse)).enumerate() {
            for (off, (a, b)) in a.iter().zip(b).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "case {case} {arg}:{off}: {a} {b}\n{odes}");
                live += usize::from(arg >= 12 && *a != args[arg][off]);
            }
        }
    }
    assert_eq!(fewer, 40);
    assert!(live > 40, "the second-order adjoints must be written: {live}");
}

/// Forward-over-reverse (`ir::tangent` of `ir::reverse`) is the Hessian of `ū·f` applied
/// to a direction. The oracle derives the same entries a second way, forward-over-forward
/// (`ir::tangent` twice, which never runs the reverse pass): `∂²(ū·f)/∂uᵢ∂u_j` from a pair
/// of one-hot seeds. A wrong reverse rule, a wrong tangent rule or a tangent of the
/// reverse's own masking (`Func::live`) shows as a mismatch; the transform is also checked
/// against `ir::interpret_tangent` direction by direction.
#[test]
fn forward_over_reverse_is_the_hessian_on_random_programs() {
    use super::ir::{self, Layout};
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut worst = 0.0f64;
    for case in 0..40 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let reg = RhsRegProgram::compile(&prog.stmts, &layout(&prog))
            .unwrap_or_else(|e| panic!("case {case} did not compile ({e:?}):\n{odes}"));
        let l = Layout::F64;
        let fwd = ir::forward(&reg.code, reg.n_regs, l);
        let n_params = crate::types::EXT_PARAMS_LEN;
        let u: Vec<f64> = (0..3).map(|_| rng.unit() * 4.0 + 0.1).collect();
        let p: Vec<f64> = (0..n_params).map(|_| rng.unit() * 3.0 + 0.2).collect();
        let mut sd: Vec<f64> = (0..4).map(|_| rng.unit() * 2.0).collect();
        sd[3] = f64::EPSILON;
        let du_bar: Vec<f64> = (0..3).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let zeros = |n: usize| vec![0.0; n];
        // `ir::tangent` against the tangent interpreter, two directions at once.
        let t2 = ir::tangent(&fwd, 2, 0, |_, _| false).0;
        let mut dirs: Vec<Vec<f64>> = [3, n_params, 4, 3].iter().map(|&n| zeros(2 * n)).collect();
        for (a, d) in dirs.iter_mut().enumerate().take(3) {
            for (i, x) in d.iter_mut().enumerate() {
                *x = [0.5, -1.0, 0.0, 0.25, 1.5][(i + 3 * a) % 5];
            }
        }
        {
            let (mut u_, mut p_, mut s_, mut du_) = (u.clone(), p.clone(), sd.clone(), zeros(3));
            let [d0, d1, d2, d3] = &mut dirs[..] else { unreachable!() };
            ir::interpret(&t2, &mut [&mut u_, &mut p_, &mut s_, &mut du_, d0, d1, d2, d3]);
        }
        for j in 0..2 {
            let mut d: Vec<Vec<f64>> =
                dirs.iter().map(|v| v.iter().skip(j).step_by(2).copied().collect()).collect();
            d[3] = zeros(3);
            ir::interpret_tangent(&fwd, &[&u, &p, &sd, &zeros(3)], &mut d);
            for (o, want) in d[3].iter().enumerate() {
                let got = dirs[3][2 * o + j];
                if want.is_nan() {
                    continue;
                }
                let rel = (got - want).abs() / (1.0 + want.abs());
                assert!(rel < 1e-12, "case {case} dir {j} out {o}: {got} vs {want}\n{odes}");
            }
        }
        // Forward-over-reverse: row `i` of `H = ∂²(ū·f)/∂u²`, the tangent of `ū` along `eᵢ`.
        let rev = ir::reverse(&fwd);
        let fr = ir::tangent(&rev, 1, 0, |_, _| false).0;
        let ff = ir::tangent(&ir::tangent(&fwd, 1, 0, |_, _| false).0, 1, 0, |_, _| false).0;
        for i in 0..3 {
            let mut bufs: Vec<Vec<f64>> = vec![
                u.clone(),
                p.clone(),
                sd.clone(),
                zeros(3),
                zeros(3),
                zeros(n_params),
                zeros(4),
                du_bar.clone(),
            ];
            let mut tans: Vec<Vec<f64>> = bufs.iter().map(|b| zeros(b.len())).collect();
            tans[0][i] = 1.0;
            {
                let mut a: Vec<&mut [f64]> =
                    bufs.iter_mut().chain(tans.iter_mut()).map(|v| v.as_mut_slice()).collect();
                ir::interpret(&fr, &mut a);
            }
            for j in 0..3 {
                let got = tans[4][j];
                // Forward-over-forward: seed `u_j` inside, `uᵢ` outside.
                let mut b2: Vec<Vec<f64>> = vec![u.clone(), p.clone(), sd.clone(), zeros(3)];
                let mut t_in: Vec<Vec<f64>> = vec![zeros(3), zeros(n_params), zeros(4), zeros(3)];
                t_in[0][j] = 1.0;
                b2.extend(t_in);
                let mut t_out: Vec<Vec<f64>> = b2.iter().map(|b| zeros(b.len())).collect();
                t_out[0][i] = 1.0;
                b2.extend(t_out);
                {
                    let mut a: Vec<&mut [f64]> = b2.iter_mut().map(|v| v.as_mut_slice()).collect();
                    ir::interpret(&ff, &mut a);
                }
                // Argument 8 + 7: the outer tangent of the inner tangent of `du`.
                let want: f64 = b2[15].iter().zip(&du_bar).map(|(a, b)| a * b).sum();
                if !want.is_finite() {
                    continue;
                }
                assert!(
                    got.is_finite() && want.is_finite(),
                    "case {case} H[{i}][{j}]: {got} vs {want}\n{odes}"
                );
                worst = worst.max((got - want).abs() / (1.0 + want.abs()));
            }
        }
    }
    assert!(worst < 1e-11, "worst relative difference {worst:e}");
    eprintln!("forward-over-reverse vs forward-over-forward: worst relative difference {worst:e}");
}

#[test]
fn the_jit_switch_reads_the_environment_value() {
    use super::jit::enabled_by;
    assert!(enabled_by(None));
    assert!(enabled_by(Some("0")));
    assert!(!enabled_by(Some("1")));
}

/// `reg` at states `x[..3]` and parameters `A`, `B`, `C` = `x[3..]`, each input lifted to `T`
/// by `lift(value, index)`; every other parameter slot a constant.
fn rhs_at<T: VmNum>(
    prog: &OdeRhsProgram, reg: &RhsRegProgram, x: &[f64; 6], lift: &dyn Fn(f64, usize) -> T,
) -> Vec<T> {
    let u: Vec<T> = (0..3).map(|i| lift(x[i], i)).collect();
    let mut p = vec![T::from_f64(0.9); crate::types::EXT_PARAMS_LEN];
    for (k, &slot) in prog.indiv_to_params_slot.iter().take(3).enumerate() {
        p[slot] = lift(x[3 + k], 3 + k);
    }
    let z = T::from_f64(0.0);
    let s = [T::from_f64(1.75), z, z, T::from_f64(f64::EPSILON)];
    let mut du = vec![T::from_f64(9.0); 3];
    let mut regs = vec![z; reg.n_regs()];
    reg.run(&u, &p, &s, &mut du, &mut regs);
    du
}

/// The native code computes both arms of an `if`, so a dead arm's `NaN` is in the forward
/// values; its derivatives must still reach no input. `(x1 − 2)^B` at `x1 = 1.5` is a negative
/// base under a differentiated exponent — `NaN` — and the condition kills it. Over `f64`, a
/// first-order and a second-order layout: every input adjoint of the compiled reverse pass is
/// finite, `B`'s (read only in the dead arm) is exactly zero, and the native reverse pass is
/// the interpreted one bit for bit. The same through a taped block (the whole-call
/// recording), whose reverse rule is this reverse pass.
#[test]
fn a_dead_arm_leaks_no_nan_into_the_reverse_pass() {
    use super::ir::{self, Layout};
    let odes = "  d/dt(x1) = if (x1 > 1) A * x1 else (x1 - 2) ^ B
  d/dt(x2) = -x2
  d/dt(x3) = 0";
    let prog = program(odes);
    let reg = prog.reg.as_ref().expect("an `if` compiles");
    let n_params = crate::types::EXT_PARAMS_LEN;
    let b_slot = prog.indiv_to_params_slot[1];
    // The fixture's dead arm is `NaN` at this point.
    let dead = program("  d/dt(x1) = (x1 - 2) ^ B\n  d/dt(x2) = -x2\n  d/dt(x3) = 0");
    let p0: Vec<f64> = (0..n_params).map(|i| 0.7 + 0.31 * i as f64).collect();
    let s0 = [1.75, 0.0, 0.0, f64::EPSILON];
    let mut du = vec![0.0; 3];
    let mut regs = vec![0.0; dead.reg.as_ref().unwrap().n_regs()];
    let lifted = |v: f64| <Dual2<1> as PkNum>::var(v, 0);
    let mut du_d = vec![Dual2::<1>::constant(0.0); 3];
    let mut regs_d = vec![Dual2::<1>::constant(0.0); regs.len()];
    let p_d: Vec<_> = p0.iter().map(|&v| lifted(v)).collect();
    dead.reg.as_ref().unwrap().run(
        &[lifted(1.5), lifted(1.0), lifted(1.0)],
        &p_d,
        &[lifted(1.75), lifted(0.0), lifted(0.0), lifted(f64::EPSILON)],
        &mut du_d,
        &mut regs_d,
    );
    dead.reg.as_ref().unwrap().run(&[1.5, 1.0, 1.0], &p0, &s0, &mut du, &mut regs);
    assert!(du[0].is_nan() && du_d[0].value.is_nan(), "the dead arm must be NaN");

    let layouts = [
        Layout::F64,
        Layout { n: 2, m: 0, th: false, wide: false, tan: 0 },
        Layout { n: 2, m: 3, th: false, wide: false, tan: 0 },
    ];
    for layout in layouts {
        let w = layout.lanes();
        let spread = |vals: &[f64]| -> Vec<f64> {
            vals.iter()
                .enumerate()
                .flat_map(|(i, &v)| {
                    (0..w).map(move |j| if j == 0 { v } else { 0.25 + 0.5 * ((i + j) % 3) as f64 })
                })
                .collect()
        };
        let u = spread(&[1.5, 1.0, 1.0]);
        let p = spread(&p0);
        let sd = spread(&s0);
        let fwd = ir::forward(&reg.code, reg.n_regs, layout);
        let rev = ir::reverse(&fwd);
        let du_bar = vec![1.0; 3 * w];
        let (mut ub, mut pb, mut sb) =
            (vec![0.0; u.len()], vec![0.0; p.len()], vec![0.0; sd.len()]);
        {
            let (mut u_, mut p_, mut s_, mut du_) =
                (u.clone(), p.clone(), sd.clone(), vec![0.0; 3 * w]);
            let mut db = du_bar.clone();
            ir::interpret(
                &rev,
                &mut [&mut u_, &mut p_, &mut s_, &mut du_, &mut ub, &mut pb, &mut sb, &mut db],
            );
        }
        let all = || ub.iter().chain(&pb).chain(&sb);
        assert!(all().all(|a| a.is_finite()), "{layout:?}: a non-finite adjoint");
        assert!(
            pb[b_slot * w..(b_slot + 1) * w].iter().all(|&a| a == 0.0),
            "{layout:?}: `B` has a derivative through the dead arm"
        );
        // The live arm `A·x1` does reach `x1`: the masking keeps it.
        assert!(ub[0] != 0.0, "{layout:?}: the live arm lost its derivative");
    }
}

/// Exact derivatives across an `if` against central finite differences of the `f64` program,
/// on both sides of every condition, through the register code over `Dual2` (the full Hessian). `C` is read only by the conditions: its
/// derivatives are exactly zero, as the branch-wise RHS has none (#2649 is the integration's
/// concern, not the RHS's), and the differences agree since no step crosses a switch.
#[test]
fn derivatives_across_an_if_match_finite_differences() {
    let odes = "  d/dt(x1) = if (x1 * C < A) B * x1 * x1 else exp(B) * x2
  d/dt(x2) = -x2 * (if (x1 > C && x2 <= 1.5) A else B * B)
  d/dt(x3) = min(x1, x2) * A + max(x3, 1) * B";
    let prog = program(odes);
    let reg = prog.reg.as_ref().expect("an `if` compiles");
    // `[x1, x2, x3, A, B, C]`, the two points straddling every condition.
    let points = [[0.4, 1.2, 0.5, 2.0, 0.7, 1.1], [3.0, 1.4, 1.6, 0.9, 0.6, 1.3]];
    let f = |x: &[f64; 6]| rhs_at(&prog, reg, x, &|v, _| v);
    // Each condition takes each side across the two points.
    let sides =
        |x: &[f64; 6]| [x[0] * x[5] < x[3], x[0] > x[5] && x[1] <= 1.5, x[0] < x[1], x[2] > 1.0];
    let (s0, s1) = (sides(&points[0]), sides(&points[1]));
    assert!(s0.iter().zip(&s1).all(|(a, b)| a != b), "{s0:?} vs {s1:?}");
    let h = 1e-5;
    let h2 = 1e-4;
    let mut worst_g = 0.0f64;
    let mut worst_h = 0.0f64;
    for x in &points {
        let y = f(x);
        let x2 = rhs_at(&prog, reg, x, &|v, i| <Dual2<6> as PkNum>::var(v, i));
        let step = |d: &[(usize, f64)]| {
            let mut z = *x;
            for &(i, e) in d {
                z[i] += e;
            }
            f(&z)
        };
        for o in 0..3 {
            assert_eq!(x2[o].value.to_bits(), y[o].to_bits(), "value, Dual2");
            for i in 0..6 {
                let fd = (step(&[(i, h)])[o] - step(&[(i, -h)])[o]) / (2.0 * h);
                let got = x2[o].grad[i];
                assert!(got.is_finite() && fd.is_finite());
                worst_g = worst_g.max((got - fd).abs() / (1.0 + fd.abs()));
                if i == 5 {
                    assert_eq!(got, 0.0, "∂/∂C at {x:?}");
                }
                for j in 0..=i {
                    let fd = (step(&[(i, h2), (j, h2)])[o]
                        - step(&[(i, h2), (j, -h2)])[o]
                        - step(&[(i, -h2), (j, h2)])[o]
                        + step(&[(i, -h2), (j, -h2)])[o])
                        / (4.0 * h2 * h2);
                    let got = x2[o].hess[i][j];
                    assert!(got.is_finite() && fd.is_finite());
                    worst_h = worst_h.max((got - fd).abs() / (1.0 + fd.abs()));
                    if i == 5 {
                        assert_eq!(got, 0.0, "∂²/∂C∂· at {x:?}");
                    }
                }
            }
        }
    }
    // Measured: gradient 1.1e-11 (central differences at h = 1e-5), Hessian 2.2e-8 (second
    // differences at h = 1e-4, rounding-bound). The bounds keep ~10× headroom.
    eprintln!("derivatives across an if vs FD: gradient {worst_g:e}, Hessian {worst_h:e}");
    assert!(worst_g < 1e-10, "gradient vs FD {worst_g:e}");
    assert!(worst_h < 2e-7, "Hessian vs FD {worst_h:e}");
}

/// The hoisted pair (`prep` once per parameter set, `main` per call; what the steppers call)
/// on `if`s, against the register code. The first `if` reads parameters alone — every
/// instruction of it would be hoisted but for the rule that keeps an `if` out of `prep` — and
/// the second reads a state, with a hoisted value (`exp(A)`) in an arm. Parameter sets and
/// states straddle both conditions, on one cache.
#[test]
fn the_hoisted_pair_runs_an_if_bit_for_bit() {
    let odes = "  d/dt(x1) = (if (A < B) A / B else B / A) * x1
  d/dt(x2) = if (x1 < 1) exp(A) * x2 else C * x2
  d/dt(x3) = x2";
    let prog = program(odes);
    let reg = prog.reg.as_ref().expect("an `if` compiles");
    let native = reg.native_f64().expect("a hoisted pair");
    let mut cache = super::HoistCache::default();
    let s = [1.75, 0.0, 0.0, f64::EPSILON];
    let (a, b) = (prog.indiv_to_params_slot[0], prog.indiv_to_params_slot[1]);
    for (pa, pb) in [(0.5, 2.0), (3.0, 0.25)] {
        let mut p = vec![0.9; crate::types::EXT_PARAMS_LEN];
        p[a] = pa;
        p[b] = pb;
        for x1 in [0.3, 4.0] {
            let u = [x1, 1.5, 2.0];
            let want = run_without_jit(reg, &u, &p, &s);
            let mut got = vec![9.0; 3];
            assert!(native.run(&u, &p, &s, &mut got, &mut cache));
            assert!(bits_eq(&want, &got), "A {pa}, B {pb}, x1 {x1}: {want:?} vs {got:?}");
        }
    }
}

// ---- The RHS-route note (#2681) ---------------------------------------------------------

use super::super::{Bytecode, Op, Statement};
use super::{rhs_route_note, NativeCause, RhsConstruct, RhsRefusal, RhsRoute, RhsSite};

/// The note `program(odes)` reports, which must exist.
fn note(odes: &str) -> String {
    let prog = program(odes);
    assert!(prog.reg.is_none(), "{odes}");
    let (code, msg, _) = prog.route_note().unwrap_or_else(|| panic!("no note: {odes}"));
    assert_eq!(code, "W_ODE_RHS_INTERPRETED");
    assert!(msg.starts_with("W_ODE_RHS_INTERPRETED: "), "{msg}");
    msg
}

const REST: &str = "\n  d/dt(x2) = -x2\n  d/dt(x3) = 0";

/// One refusal per construct the `[odes]` parser can write, each named in the note with
/// the statement it is in — and, in the same test, a compiled program, which has none.
#[test]
fn each_parsable_refusal_names_its_construct_and_statement() {
    for (odes, construct, site) in [
        // An inline `if` compiles (#2680), so what an arm cannot translate is named as
        // itself, not as the `if`.
        ("  d/dt(x1) = if (x1 < 1) tanh(x1) else B", "`tanh`", "`d/dt(x1)`"),
        ("  d/dt(x1) = inv_logit(x1)", "`inv_logit`", "`d/dt(x1)`"),
        ("  d/dt(x1) = logit(x1)", "`logit`", "`d/dt(x1)`"),
        ("  d/dt(x1) = tanh(x1)", "`tanh`", "`d/dt(x1)`"),
        ("  d/dt(x1) = softplus(x1)", "`softplus`", "`d/dt(x1)`"),
        ("  d/dt(x1) = sin(x1)", "`sin`", "`d/dt(x1)`"),
        ("  d/dt(x1) = cos(x1)", "`cos`", "`d/dt(x1)`"),
        ("  d/dt(x1) = pnorm(x1)", "`pnorm`", "`d/dt(x1)`"),
        ("  d/dt(x1) = -boxcox(x1, 0.5)", "`boxcox`", "`d/dt(x1)`"),
        // The site is the assignment, not the derivative that reads it.
        ("  E = tanh(A)\n  d/dt(x1) = -E * x1", "`tanh`", "the assignment to `E`"),
        // A later statement: the first refusal in program order is the one named.
        (
            "  d/dt(x1) = -x1\n  d/dt(x2) = logit(x2) + sin(x1)\n  d/dt(x3) = 0",
            "`logit`",
            "`d/dt(x2)`",
        ),
        (
            "  if (A > 1) {\n    d/dt(x1) = -x1\n  } else {\n    d/dt(x1) = x1\n  }",
            "an `if (…) { … }` statement",
            "the [odes] block",
        ),
    ] {
        let odes =
            if odes.contains("d/dt(x3)") { odes.to_string() } else { format!("{odes}{REST}") };
        let msg = note(&odes);
        assert!(msg.contains(&format!("because of {construct} in {site}.")), "{odes}\n{msg}");
    }
    // The other side of the gate, an inline `if` included.
    // `sqrt` among them (#2844), so its removal from the refusals is pinned here too.
    for odes in [
        "  d/dt(x1) = -A * x1",
        "  d/dt(x1) = if (x1 < 1) A else B",
        "  d/dt(x1) = sqrt(x1)",
        "  E = sqrt(A)\n  d/dt(x1) = -E * x1",
    ] {
        let prog = program(&format!("{odes}{REST}"));
        assert!(prog.reg.is_some(), "{odes}");
        assert!(prog.route_note().is_none(), "{odes}: a compiled RHS with native code has no note");
    }
}

/// The refusals no `[odes]` block the parser accepts can write (θ, η and covariates are
/// rejected as undefined names there), on hand-built bytecode: each names its construct.
#[test]
fn each_unparsable_refusal_names_its_construct() {
    let prog = program(&format!("  d/dt(x1) = -A * x1{REST}"));
    let lay = layout(&prog);
    let refusal = |ops: Vec<Op>, constants: Vec<f64>| -> RhsRefusal {
        let mut bc = Bytecode::new();
        bc.max_stack = ops.len() + 1;
        bc.ops = ops;
        bc.constants = constants;
        RhsRegProgram::compile(&[Statement::DiffEqBc(0, bc)], &lay).expect_err("declined")
    };
    let x1 = Op::PushVar(0);
    for (ops, construct) in [
        (vec![x1, Op::PushConst(0), Op::Mod], "`mod`"),
        (vec![Op::PushTheta(0)], "a read of a θ"),
        (vec![Op::PushThetaGather(0)], "a read of a θ level"),
        (vec![Op::PushEta(0)], "a read of an η"),
        (vec![Op::PushCov(0)], "a read of a covariate"),
        (vec![Op::PushMixNum], "a read of the mixture class `MIXNUM`"),
        (vec![Op::PushNnOutput(0, 0)], "a read of a neural-network output"),
        (vec![Op::PushTime], "a read of the `TIME` built-in"),
        (vec![Op::PushVar(10_000)], "a read of a variable outside the RHS's slots"),
        // An `if` outside the shape the parser emits: a stray `Jump`, and a `JumpIfFalse`
        // with no `Jump` before its target.
        (vec![x1, Op::Jump(2)], "an inline `if`"),
        (vec![x1, Op::PushConst(0), Op::CmpLt, Op::JumpIfFalse(9)], "an inline `if`"),
        // Unbalanced: nothing left on the stack.
        (vec![], "a statement the RHS compiler does not translate"),
    ] {
        let r = refusal(ops.clone(), vec![2.0]);
        assert_eq!(r.site, RhsSite::Deriv(0), "{ops:?}");
        let named = r.named(|s| format!("v{s}"));
        assert_eq!(named.construct, construct, "{ops:?}");
        assert_eq!(named.site, "`d/dt(v0)`");
        let (_, msg, details) = rhs_route_note(RhsRoute::Interpreter(&named)).unwrap();
        assert!(msg.contains(&format!("because of {construct} in `d/dt(v0)`.")), "{msg}");
        assert_eq!(details["construct"], construct);
    }
}

/// A local read before the program assigns it is declined in `lower`, and named by the
/// local's own name.
#[test]
fn a_local_read_before_its_assignment_is_named() {
    let msg = note(&format!("  d/dt(x1) = -L * x1\n  L = A{REST}"));
    assert!(msg.contains("because of a read of `L` before it is assigned in `d/dt(x1)`."), "{msg}");
}

/// Each sentence of the interpreter note, deleted in turn, reddens one assertion here, on a
/// function and on an `if (…) { … }` statement alike.
#[test]
fn every_sentence_of_the_interpreter_note_is_pinned() {
    let block_msg = note(&format!(
        "  if (A > 1) {{\n    d/dt(x1) = -x1\n  }} else {{\n    d/dt(x1) = x1\n  }}{REST}"
    ));
    let tanh_msg = note(&format!("  d/dt(x1) = tanh(x1){REST}"));
    for msg in [&block_msg, &tanh_msg] {
        assert!(
            msg.contains(
                "the [odes] right-hand side runs on the bytecode interpreter, not compiled \
                 code, because of "
            ),
            "{msg}"
        );
        assert!(
            msg.contains(
                "The constructs that keep the interpreter are listed in the ODE models \
                 page of the documentation, under \"Native right-hand side\"."
            ),
            "{msg}"
        );
    }
    // The note ends with the pointer to the docs: nothing follows it.
    for msg in [&block_msg, &tanh_msg] {
        assert!(msg.ends_with("under \"Native right-hand side\"."), "{msg}");
    }
}

/// The register-code note: the cause decided in order (switch, host, program), one
/// sentence per cause, and the shared lead and closing sentences.
#[test]
fn every_native_cause_has_its_own_sentence() {
    assert_eq!(NativeCause::of(false, false), NativeCause::Disabled);
    assert_eq!(NativeCause::of(false, true), NativeCause::Disabled);
    assert_eq!(NativeCause::of(true, false), NativeCause::Host);
    assert_eq!(NativeCause::of(true, true), NativeCause::Declined);
    let causes = [
        (
            NativeCause::Disabled,
            "the environment variable `FERX_NO_RHS_JIT=1` switches native code off",
            "disabled",
        ),
        (NativeCause::Host, "Cranelift cannot generate code for this host", "host"),
        (
            NativeCause::Declined,
            "the native compiler did not build this program (it builds programs up to a \
             size limit)",
            "declined",
        ),
    ];
    for (cause, why, token) in causes {
        let (code, msg, details) = rhs_route_note(RhsRoute::RegisterCode(cause)).unwrap();
        assert_eq!(code, "W_ODE_RHS_NOT_NATIVE");
        assert!(
            msg.starts_with(
                "W_ODE_RHS_NOT_NATIVE: the [odes] right-hand side runs as register code \
                 rather than native code, because "
            ),
            "{msg}"
        );
        assert!(msg.contains(&format!("because {why}.")), "{msg}");
        for (other, other_why, _) in causes {
            if other != cause {
                assert!(!msg.contains(other_why), "{msg}");
            }
        }
        assert!(msg.ends_with(" The results are identical; only the speed differs."), "{msg}");
        assert_eq!(details["cause"], token);
        assert_eq!(details["route"], "register_code");
    }
    assert!(rhs_route_note(RhsRoute::Native).is_none());
}

/// A compiled program without its `f64` native function reports the register-code note;
/// with it, none — both sides on one program.
#[test]
fn a_compiled_rhs_without_native_code_reports_the_register_code() {
    let prog = program(&format!("  d/dt(x1) = -A * x1{REST}"));
    assert!(prog.route_note().is_none());
    let was = super::RHS_JIT_DISABLED.with(|c| c.replace(true));
    let note = prog.route_note();
    super::RHS_JIT_DISABLED.with(|c| c.set(was));
    let (code, _, details) = note.expect("no native code is reported");
    assert_eq!(code, "W_ODE_RHS_NOT_NATIVE");
    // The test switch is neither the environment variable nor the host.
    assert_eq!(details["cause"], "declined");
    assert!(matches!(RhsConstruct::Function("tanh"), RhsConstruct::Function(_)));
}

/// The native tangent layout (`OdeRhsProgram::native_jacobian`, one call) against the jet
/// fallback (`jet_jacobian`, one `DualT<1>` pass per direction), on random programs with and
/// without `TIME`, with the clock direction and without. Measured worst relative difference:
/// see the `eprintln`; the two evaluate the same operations in the same order, so the bound
/// is tight.
#[test]
fn the_native_tangent_jacobian_matches_the_jet_fallback() {
    let mut rng = Rng(0x2F0A_6C1D_83B7_55E1);
    let n_params = crate::types::EXT_PARAMS_LEN;
    let (mut checked, mut worst) = (0, 0.0_f64);
    for case in 0..120 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let u = seed_values(&mut rng, 3);
        let p = seed_values(&mut rng, n_params);
        let t = rng.unit() * 5.0;
        for clock in [false, true] {
            let Some(native) = prog.program_jacobian(clock) else {
                continue;
            };
            let (mut a, mut at) = (vec![0.0; 9], vec![0.0; 3]);
            let (mut b, mut bt) = (vec![0.0; 9], vec![0.0; 3]);
            assert!(native.eval(&u, &p, t, &mut a, &mut at), "case {case}");
            crate::ode::predictions::jet_jacobian(&prog, &u, &p, t, clock, &mut b, &mut bt);
            for (x, y) in a.iter().chain(&at).zip(b.iter().chain(&bt)) {
                if x.is_nan() && y.is_nan() {
                    continue;
                }
                assert!(x.is_finite() == y.is_finite(), "case {case}:\n{odes}\n{x} vs {y}");
                if x.is_finite() {
                    assert!(x.is_finite() && y.is_finite(), "case {case}: {x} vs {y}");
                    worst = worst.max((x - y).abs() / y.abs().max(1.0));
                }
            }
            checked += 1;
        }
    }
    eprintln!("native vs jet tangent Jacobian: worst relative difference {worst:e}");
    assert!(checked > 100, "only {checked} native cases");
    assert!(worst < 1e-12, "{worst:e}");
}

/// A `NativeJacobian` reuses its lane buffers across calls (only the values are rewritten; the
/// one-hot tangent lanes are laid out once): a second evaluation at other `(u, params, t)`
/// equals, bit for bit, a first evaluation on a fresh one — with and without the clock
/// direction. The fixture makes the reuse observable: a stale value lane, or a tangent lane
/// that was disturbed, changes the second Jacobian.
#[test]
fn a_reused_native_jacobian_equals_a_fresh_one_bit_for_bit() {
    let mut rng = Rng(0x51D0_77A3_19E4_C2B6);
    let n_params = crate::types::EXT_PARAMS_LEN;
    let mut compared = 0;
    for case in 0..60 {
        let odes = random_odes(&mut rng);
        let prog = program(&odes);
        let (u1, u2) = (seed_values(&mut rng, 3), seed_values(&mut rng, 3));
        let (p1, p2) = (seed_values(&mut rng, n_params), seed_values(&mut rng, n_params));
        let (t1, t2) = (rng.unit() * 5.0, rng.unit() * 5.0 + 5.0);
        for clock in [false, true] {
            let (Some(reused), Some(fresh)) =
                (prog.program_jacobian(clock), prog.program_jacobian(clock))
            else {
                continue;
            };
            let (mut j, mut jt) = (vec![0.0; 9], vec![0.0; 3]);
            assert!(reused.eval(&u1, &p1, t1, &mut j, &mut jt), "case {case}");
            let (mut a, mut at) = (vec![0.0; 9], vec![0.0; 3]);
            let (mut b, mut bt) = (vec![0.0; 9], vec![0.0; 3]);
            assert!(reused.eval(&u2, &p2, t2, &mut a, &mut at), "case {case}");
            assert!(fresh.eval(&u2, &p2, t2, &mut b, &mut bt), "case {case}");
            assert!(
                bits_eq(&a, &b) && bits_eq(&at, &bt),
                "case {case} clock={clock}:\n{odes}\nreused {a:?} {at:?}\nfresh  {b:?} {bt:?}"
            );
            compared += 1;
        }
    }
    assert!(compared > 50, "only {compared} native cases");
}

/// The QSS-TMDD shape that motivated compiling `sqrt` (#2844), plus a bare `sqrt` of a state
/// so the guard's inputs reach it directly. `x3` halves its terms in two different spellings
/// (`/ 2` and `0.5 *`), which the #2846 root rewrite does not match: these tests are about
/// `sqrt`, not that rewrite, and the rewrite's division would put `Dual2`'s `a · (1/b)` a ulp
/// off the `f64` value they compare bit for bit.
const SQRT_ODES: &str = "  d/dt(x1) = sqrt(x1)
  d/dt(x2) = sqrt(x2 - A) * B
  d/dt(x3) = (x3 - x2 - C) / 2 + 0.5 * sqrt((x3 - x2 - C) * (x3 - x2 - C) + 4 * C * x3)";

/// `sqrt` at its guard, on every route: the `f64` lane VM, the generic interpreter on the
/// duals, the register code and the native code, bit for bit — at a negative argument, `0`,
/// `−0.0`, a `NaN`, a tiny value and an ordinary one. And the guard's meaning, pinned on the
/// values: a negative or `NaN` argument floors to `+0`, `−0.0` passes through (the `v ≥ 0`
/// test, not `f64::max`, whose signed-zero result is not specified), and a non-positive
/// argument is a constant, with exactly zero jets — not the `inf · 0 = NaN` of a dual's own
/// `sqrt` at `0`, whose bits optimised code does not reproduce across routes (#2844).
/// (The tiny value is `1e-100`, not smaller: below ~`1e-123` a dual's `h2 = −0.25/s³`
/// overflows on every route alike, which is `sqrt`'s singularity, not the guard.)
#[test]
fn sqrt_at_its_guard_is_the_interpreter_bit_for_bit_on_every_route() {
    use crate::sens::dual2::Dual2;
    let prog = program(SQRT_ODES);
    let reg = prog.reg.as_ref().expect("`sqrt` compiles (#2844)");
    assert!(prog.route_note().is_none(), "{:?}", prog.route_note());
    let n_params = crate::types::EXT_PARAMS_LEN;
    let p: Vec<f64> = (0..n_params).map(|i| 0.4 + i as f64 / 5.0).collect();
    let s = [1.75, 0.0, 0.0, f64::EPSILON];
    for x in [-1.0, 0.0, -0.0, f64::NAN, 1e-100, 2.25] {
        let u = [x, x, x];
        let label = format!("x = {x:?}");
        // f64: the production lane VM against the register code.
        let mut vars = bind(&prog, &u, &p, &s);
        let (mut du_ref, mut du_reg) = (vec![9.0; 3], vec![9.0; 3]);
        let mut stack = Vec::new();
        let _time = ModelTimeGuard::enter(1.75);
        eval_statements_indexed_with_stack(
            &prog.stmts,
            &[],
            &[],
            &[],
            &mut vars,
            Some(&mut du_ref),
            &[],
            &mut stack,
        );
        let du_lane = du_ref.clone();
        let mut regs = vec![0.0; reg.n_regs()];
        super::RHS_JIT_DISABLED.with(|c| c.set(true));
        reg.run(&u, &p, &s, &mut du_reg, &mut regs);
        super::RHS_JIT_DISABLED.with(|c| c.set(false));
        assert!(
            bits_eq(&du_ref, &du_reg),
            "{label}: f64 lane VM {du_ref:?} vs register {du_reg:?}"
        );
        // f64: the generic interpreter agrees with the lane VM too.
        assert!(check_on(&prog, &u, &p, &s, &label));
        // The guard's meaning on `d/dt(x1) = sqrt(x1)`.
        let want = match x {
            v if v.is_nan() || v < 0.0 => 0.0f64,
            v => v.sqrt(),
        };
        assert_eq!(du_lane[0].to_bits(), want.to_bits(), "{label}: sqrt(x1)");
        let lift_2 = |v: &[f64]| -> Vec<Dual2<2>> {
            v.iter().enumerate().map(|(i, &v)| <Dual2<2> as PkNum>::var(v, i % 2)).collect()
        };
        let (u2, p2, s2) = (lift_2(&u), lift_2(&p), lift_2(&s));
        assert!(check_on(&prog, &u2, &p2, &[s2[0], s2[1], s2[2], s2[3]], &label));
        // The jets of `sqrt(x1)` on the register code over `Dual2`: zero where the argument
        // is not positive, live otherwise (the guard's constant has no derivative).
        let s24 = [s2[0], s2[1], s2[2], s2[3]];
        let mut du2 = vec![<Dual2<2> as PkNum>::from_f64(9.0); 3];
        let mut regs2 = vec![<Dual2<2> as PkNum>::from_f64(0.0); reg.n_regs()];
        reg.run(&u2, &p2, &s24, &mut du2, &mut regs2);
        let want2 = if x.is_nan() || x < 0.0 { 0.0 } else { x.sqrt() };
        assert_eq!(du2[0].value.to_bits(), want2.to_bits(), "{label}: Dual2 value");
        if x > 0.0 {
            assert!(du2[0].grad[0] > 0.0, "{label}: live jet {:?}", du2[0].grad);
        } else {
            assert!(
                du2[0].grad.iter().all(|g| g.to_bits() == 0)
                    && du2[0].hess.iter().flatten().all(|h| h.to_bits() == 0),
                "{label}: jets {:?}",
                du2[0].grad
            );
        }
        // Native against the register code on `f64`.
        let raw = (&u[..], &p[..], &s);
        check_native(reg, raw, &label);
    }
}

/// A binding quadratic's root as `[odes]` compiles it (#2846): `B + sqrt(B*B + C)`, rewritten
/// through `abs` and a division, with `B = x1 − x2` and the radicand's other term `4·C·x1`.
const ROOT_ODES: &str = "  d/dt(x1) = (x1 - x2) + sqrt((x1 - x2) * (x1 - x2) + 4 * C * x1)
  d/dt(x2) = 0
  d/dt(x3) = 0";

/// The rewritten root on every route, bit for bit, at finite inputs: `B < 0` where the root as
/// written cancels, `B < 0` and `B > 0` at ordinary scale, and `B = C = 0`, where the
/// rewrite's denominator is `0` too and the division guard must give `0` on every route.
/// (`NaN` is left out: there the rewrite's extra arithmetic leaves the `NaN`'s bits to the
/// build, as the ci-cov shard measured on this PR.)
#[test]
fn the_rewritten_quadratic_root_is_the_interpreter_bit_for_bit_on_every_route() {
    use crate::sens::dual2::Dual2;
    let prog = program(ROOT_ODES);
    let reg = prog.reg.as_ref().expect("the rewritten root compiles");
    assert!(prog.route_note().is_none(), "{:?}", prog.route_note());
    let p = vec![0.75; crate::types::EXT_PARAMS_LEN];
    let s = [1.75, 0.0, 0.0, f64::EPSILON];
    for (x1, x2) in [(0.4, 4e7), (1.0, 3.0), (3.0, 1.0), (0.0, 0.0)] {
        let u = [x1, x2, 0.0];
        let label = format!("x1 = {x1:?}, x2 = {x2:?}");
        let mut vars = bind(&prog, &u, &p, &s);
        let (mut du_lane, mut du_reg) = (vec![9.0; 3], vec![9.0; 3]);
        let _time = ModelTimeGuard::enter(1.75);
        eval_statements_indexed_with_stack(
            &prog.stmts,
            &[],
            &[],
            &[],
            &mut vars,
            Some(&mut du_lane),
            &[],
            &mut Vec::new(),
        );
        let mut regs = vec![0.0; reg.n_regs()];
        super::RHS_JIT_DISABLED.with(|c| c.set(true));
        reg.run(&u, &p, &s, &mut du_reg, &mut regs);
        super::RHS_JIT_DISABLED.with(|c| c.set(false));
        assert!(bits_eq(&du_lane, &du_reg), "{label}: lane VM {du_lane:?} vs register {du_reg:?}");
        assert!(check_on(&prog, &u, &p, &s, &label));
        let lift_2 = |v: &[f64]| -> Vec<Dual2<2>> {
            v.iter().enumerate().map(|(i, &v)| <Dual2<2> as PkNum>::var(v, i % 2)).collect()
        };
        let (u2, p2, s2) = (lift_2(&u), lift_2(&p), lift_2(&s));
        assert!(check_on(&prog, &u2, &p2, &[s2[0], s2[1], s2[2], s2[3]], &label));
        check_native(reg, (&u[..], &p[..], &s), &label);
        if (x1, x2) == (0.0, 0.0) {
            assert_eq!(du_lane[0].to_bits(), 0.0f64.to_bits(), "{label}: the 0/0 guard");
        }
        if x2 == 4e7 {
            // The program under test is the rewritten form: as written, this point keeps
            // ~5 digits (measured: rewritten 0, as written 6.6e-3).
            let (b, c) = (x1 - x2, 4.0 * 0.75 * x1);
            let exact = c / ((b * b + c).sqrt() - b);
            let rel = ((du_lane[0] - exact) / exact).abs();
            eprintln!("{label}: relative error {rel:.2e}");
            assert!(rel < 1e-14, "{label}: {} vs {exact} ({rel:.2e})", du_lane[0]);
        }
    }
}

/// The rewritten root's derivative where the root as written cancels (#2846): at
/// `B = 0.4 − 4e7`, the register code's `Dual2` jets against the derivative of `C / (S − B)`,
/// written without cancellation. The straddle is asserted too: the derivative of the root as
/// written, `B' + (B·B' + C'/2)/S`, evaluated in `f64` at the same point, is off by more than
/// 100× the bound, so a plan that differentiated the unrewritten form would fail here.
#[test]
fn the_rewritten_quadratic_roots_derivative_does_not_cancel() {
    use crate::sens::dual2::Dual2;
    let prog = program(ROOT_ODES);
    let reg = prog.reg.as_ref().expect("the rewritten root compiles");
    let pv = 0.75;
    let k = 4.0 * pv; // `C = k·x1`
    let (x1, x2) = (0.4, 4e7);
    let var = |v, i| <Dual2<2> as PkNum>::var(v, i);
    let c = |v| <Dual2<2> as PkNum>::from_f64(v);
    let u2 = [var(x1, 0), var(x2, 1), c(0.0)];
    let p2 = vec![c(pv); crate::types::EXT_PARAMS_LEN];
    let s2 = [c(1.75), c(0.0), c(0.0), c(f64::EPSILON)];
    let mut du2 = vec![c(9.0); 3];
    let mut regs2 = vec![c(0.0); reg.n_regs()];
    reg.run(&u2, &p2, &s2, &mut du2, &mut regs2);
    let (b, cq) = (x1 - x2, k * x1);
    let s = (b * b + cq).sqrt();
    let d = s - b; // `S + |B|`: no cancellation for `B < 0`
                   // `∂/∂x of C/(S − B)`, with `S' − B' = B'·(B − S)/S + C'/(2S)`.
    let exact = |db: f64, dc: f64| (dc * d - cq * (db * (b - s) / s + dc / (2.0 * s))) / (d * d);
    let as_written = |db: f64, dc: f64| db + (b * db + dc / 2.0) / s;
    // Measured: rewritten 0 and 1.3e-16 on the two axes; as written 5.7e-10 and 1.1e-1.
    const BOUND: f64 = 1e-14;
    let mut worst = 0.0f64;
    for (axis, (db, dc)) in [(1.0, k), (-1.0, 0.0)].into_iter().enumerate() {
        let (got, want) = (du2[0].grad[axis], exact(db, dc));
        assert!(got.is_finite() && want.is_finite(), "axis {axis}: {got} vs {want}");
        let rel = ((got - want) / want).abs();
        assert!(rel.is_finite(), "axis {axis}: {got} vs {want}");
        worst = worst.max(rel);
        let off = ((as_written(db, dc) - want) / want).abs();
        eprintln!("axis {axis}: rewritten {rel:.2e}, as written {off:.2e}");
        assert!(off > 100.0 * BOUND, "axis {axis}: the as-written form is off by only {off:.2e}");
    }
    assert!(worst < BOUND, "worst relative error {worst:.2e}");
}

/// A root nested in another root's `B` (#2846): written inline, each level holds three copies
/// of the one below, so the text grows 3^depth. The rewrite binds `B` and `C` once each, so
/// the compiled program grows by the same number of ops per level, and its value at a point
/// where nothing cancels is the nested root's. (Before `B` was bound, each level copied it
/// about ten times.)
#[test]
fn nested_roots_compile_to_a_program_linear_in_depth() {
    let level = |inner: &str| {
        let b = format!("({inner} - 3)");
        format!("({b} + sqrt({b} * {b} + 2 * x2))")
    };
    let ops = |depth: usize| -> (usize, f64) {
        let mut e = "x1".to_string();
        for _ in 0..depth {
            e = level(&e);
        }
        let prog = program(&format!("  d/dt(x1) = {e}\n  d/dt(x2) = 0\n  d/dt(x3) = 0"));
        let n = prog
            .stmts
            .iter()
            .map(|s| match s {
                Statement::AssignBc(_, bc) | Statement::DiffEqBc(_, bc) => bc.ops.len(),
                other => panic!("unexpected statement {other:?}"),
            })
            .sum();
        let reg = prog.reg.as_ref().expect("compiles");
        let p = vec![0.5; crate::types::EXT_PARAMS_LEN];
        let mut du = vec![9.0; 3];
        reg.run(
            &[7.0, 1.5, 0.0],
            &p,
            &[1.75, 0.0, 0.0, f64::EPSILON],
            &mut du,
            &mut vec![0.0; reg.n_regs()],
        );
        (n, du[0])
    };
    let (n1, n2, n3) = (ops(1), ops(2), ops(3));
    assert_eq!(n3.0 - n2.0, n2.0 - n1.0, "ops per level: {n1:?} {n2:?} {n3:?}");
    let mut want = 7.0f64;
    for _ in 0..3 {
        let b = want - 3.0;
        want = b + (b * b + 2.0 * 1.5).sqrt();
    }
    let rel = ((n3.1 - want) / want).abs();
    eprintln!("ops {} {} {}, depth-3 relative error {rel:.2e}", n1.0, n2.0, n3.0);
    assert!(rel < 1e-14, "{} vs {want}", n3.1);
}

/// `d/dt(x1) = <f>(x1)` recorded through `apply_unary` (the interpreter, over the recording
/// type) at `x1 = record_at`, then run at each `(at, [value, d/dx1, d²/dx1²])`: the plan's checks
/// hold and every lane matches.
fn assert_recorded_ode_unary_holds(f: &str, record_at: f64, cases: &[(f64, [f64; 3])]) {
    use super::kernel_jit::{begin, end, Tr};
    use crate::sens::num::vm::Layout;
    let prog = program(&format!("  d/dt(x1) = {f}(x1)\n  d/dt(x2) = 0\n  d/dt(x3) = 0"));
    let _rec = begin();
    let c = |v| <Tr as PkNum>::from_f64(v);
    let mut vars = bind(
        &prog,
        &[Tr::eta(0, record_at), c(0.0), c(0.0)],
        &vec![c(0.0); crate::types::EXT_PARAMS_LEN],
        &[c(1.75); 4],
    );
    let mut du = vec![c(0.0); 3];
    let _time = ModelTimeGuard::enter(1.75);
    eval_statements_g::<Tr>(
        &prog.stmts,
        &[],
        &[],
        &[],
        &mut vars,
        Some(&mut du),
        &mut vec![],
        &[],
        &[],
    );
    let rec = end(Some(vec![du[0].reg()])).expect("records");
    let lay = Layout { n: 1, m: 1, th: false, wide: false, tan: 0 };
    let plan = rec.plan(lay, 1, 0).expect("plans");
    let l = lay.lanes();
    for &(at, want) in cases {
        let mut du = vec![0.0; 2 * l];
        plan.forward_layout(lay, &[at, 1.0, 0.0], &[], &mut du).expect("runs");
        assert_eq!(du[l], 1.0, "{f}: the plan's checks hold at {at} (recorded at {record_at})");
        for (k, w) in want.iter().enumerate() {
            let rel = (du[k] - w).abs() / (1.0 + w.abs());
            assert!(rel < 1e-12, "{f}({at}) lane {k}: {} vs {w}", du[k]);
        }
    }
}

/// An `[odes]` `sqrt` recorded at a positive argument and run at zero or below holds the plan's
/// checks, with the VM's flat `+0` and zero jets to second order (#3002). With the guarded
/// branches in `Op::Sqrt` instead, each was a guard and the plan declined the segment.
#[test]
fn a_recorded_ode_sqrt_holds_at_a_non_positive_argument() {
    assert_recorded_ode_unary_holds(
        "sqrt",
        0.25,
        &[(0.36, [0.6, 1.0 / 1.2, -0.25 / 0.36f64.powf(1.5)]), (0.0, [0.0; 3]), (-0.25, [0.0; 3])],
    );
}

/// An `[odes]` `ln` recorded on either side of the VM's `1e-30` floor and run on the other holds
/// the plan's checks, flat below the floor (#3193). With `guard_floor`'s branch in `Op::Ln`
/// instead, it was a guard: `ln(KTR·TAD)`, recorded at a dose (`TAD = 0`), declined every
/// segment and sent 24 of 24 subjects to FD.
#[test]
fn a_recorded_ode_ln_holds_across_its_floor() {
    let floor = [1e-30f64.ln(), 0.0, 0.0];
    for record_at in [0.25, 0.0] {
        assert_recorded_ode_unary_holds(
            "ln",
            record_at,
            &[(0.5, [0.5f64.ln(), 2.0, -4.0]), (0.0, floor), (-0.25, floor)],
        );
    }
}

/// `sqrt`'s jets on the compiled routes against central finite differences of the `f64`
/// RHS: the register code (`Dual2`), at points
/// where every `sqrt` argument is positive, plus the reverse pass against forward tangents.
#[test]
fn sqrt_derivatives_match_finite_differences() {
    use crate::sens::dual2::Dual2;
    let prog = program(SQRT_ODES);
    let reg = prog.reg.as_ref().expect("`sqrt` compiles");
    // `[x1, x2, x3, A, B, C]`.
    let points = [[0.4, 1.2, 0.5, 0.3, 0.7, 1.1], [3.0, 2.4, 1.6, 0.9, 0.6, 1.3]];
    let f = |x: &[f64; 6]| rhs_at(&prog, reg, x, &|v, _| v);
    let h = 1e-5;
    let h2 = 1e-4;
    let mut worst_g = 0.0f64;
    let mut worst_h = 0.0f64;
    let mut live = 0usize;
    for x in &points {
        assert!(x[1] - x[3] > 0.0, "every sqrt argument is positive");
        let y = f(x);
        let x2 = rhs_at(&prog, reg, x, &|v, i| <Dual2<6> as PkNum>::var(v, i));
        let step = |d: &[(usize, f64)]| {
            let mut z = *x;
            for &(i, e) in d {
                z[i] += e;
            }
            f(&z)
        };
        for o in 0..3 {
            assert_eq!(x2[o].value.to_bits(), y[o].to_bits(), "value, Dual2");
            for i in 0..6 {
                let fd = (step(&[(i, h)])[o] - step(&[(i, -h)])[o]) / (2.0 * h);
                for got in [x2[o].grad[i]] {
                    assert!(got.is_finite() && fd.is_finite());
                    worst_g = worst_g.max((got - fd).abs() / (1.0 + fd.abs()));
                }
                for j in 0..=i {
                    let fd = (step(&[(i, h2), (j, h2)])[o]
                        - step(&[(i, h2), (j, -h2)])[o]
                        - step(&[(i, -h2), (j, h2)])[o]
                        + step(&[(i, -h2), (j, -h2)])[o])
                        / (4.0 * h2 * h2);
                    live += usize::from(fd.abs() > 1e-3);
                    for got in [x2[o].hess[i][j]] {
                        assert!(got.is_finite() && fd.is_finite());
                        worst_h = worst_h.max((got - fd).abs() / (1.0 + fd.abs()));
                    }
                }
            }
        }
    }
    // The second derivatives are genuinely non-zero (sqrt's curvature is under test).
    assert!(live > 10, "only {live} live Hessian entries");
    eprintln!("sqrt derivatives vs FD: gradient {worst_g:e}, Hessian {worst_h:e}");
    // Measured (macOS arm64): gradient 3.8e-11 (central differences at h = 1e-5), Hessian
    // 3.9e-8 (second differences at h = 1e-4, rounding-bound). The bounds keep ~10× headroom.
    assert!(worst_g < 4e-10, "gradient vs FD {worst_g:e}");
    assert!(worst_h < 4e-7, "Hessian vs FD {worst_h:e}");

    // The reverse pass (what a taped recording of the native block differentiates).
    use super::ir::Layout;
    let mut rng = Rng(0x5157_2844_0000_0001);
    let mut worst = 0.0f64;
    for l in [
        Layout::F64,
        Layout { n: 2, m: 0, th: false, wide: false, tan: 0 },
        Layout { n: 2, m: 1, th: true, wide: false, tan: 0 },
    ] {
        let w = check_reverse(reg, l, &mut rng, &format!("{l:?}"));
        assert!(w.is_finite(), "{l:?}: {w}");
        worst = worst.max(w);
    }
    assert!(worst < 1e-12, "reverse vs forward tangents {worst:e}");
}

/// Powers whose base is exactly zero: below 1 (a Hill term on a concentration that starts at
/// zero), through a parameter, and exactly 1.
const ZERO_BASE_POW_ODES: &str = "  d/dt(x1) = x1^0.56
  d/dt(x2) = x2^C
  d/dt(x3) = x3^1";

/// The native tangent Jacobian (`OdeRhsProgram::native_jacobian`, a Rosenbrock step's `J`) at a
/// zero base is the jet fallback's, bit for bit: the forward duals' slope there, `1` for `x¹`
/// (which is `x`) and `0` for every other exponent, finite. Taken
/// literally, `0.56·0^(−0.44)` is `inf`, and a zero tangent times it is `NaN`; that left `W`
/// singular at every step size, so `rodas5p`, `rosenbrock23` and `rodas4` could not take one
/// step from an oral dose on a Hill coefficient below 1 (#3158). At a positive base the two
/// still agree, the control. Dies when `powf_base_slope` drops its zero-base selection in
/// `rhs_ir::tangent` (the `NaN`), or takes it for every exponent (`x3^1`'s slope reads `0`).
#[test]
fn the_native_jacobian_of_a_power_at_a_zero_base_is_the_jets() {
    let prog = program(ZERO_BASE_POW_ODES);
    let n_params = crate::types::EXT_PARAMS_LEN;
    let p: Vec<f64> = (0..n_params).map(|i| 0.4 + i as f64 / 5.0).collect();
    let native = prog.program_jacobian(false).expect("powers compile natively");
    for x in [0.0, 0.7] {
        let u = [x, x, x];
        let (mut a, mut at) = (vec![9.0; 9], vec![9.0; 3]);
        let (mut b, mut bt) = (vec![9.0; 9], vec![9.0; 3]);
        assert!(native.eval(&u, &p, 1.0, &mut a, &mut at));
        crate::ode::predictions::jet_jacobian(&prog, &u, &p, 1.0, false, &mut b, &mut bt);
        assert!(a.iter().all(|v| v.is_finite()), "x = {x}: {a:?}");
        assert!(bits_eq(&a, &b) && bits_eq(&at, &bt), "x = {x}: native {a:?} vs jet {b:?}");
        if x == 0.0 {
            // `x¹ = x` keeps its slope; the others are flat at the zero base.
            let want = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
            assert!(bits_eq(&a, &want), "zero-base slopes: {a:?}");
        } else {
            assert!(a[0] > 0.0 && a[4] > 0.0 && a[8] == 1.0, "live slopes: {a:?}");
        }
    }
}

/// The reverse pass at a zero base takes the same zero slope as the forward tangent
/// (`powf_base_slope`), so its adjoint is finite (before #3158 it was `g·inf`), and `x¹`'s is
/// the seed itself. Dies when `rhs_ir::reverse` drops the zero-base selection.
#[test]
fn the_reverse_pass_of_a_power_at_a_zero_base_is_finite() {
    use super::ir;
    let prog = program(ZERO_BASE_POW_ODES);
    let reg = prog.reg.as_ref().expect("powers compile");
    let fwd = ir::forward(&reg.code, reg.n_regs, ir::Layout::F64);
    let rev = ir::reverse(&fwd);
    let n_params = crate::types::EXT_PARAMS_LEN;
    let mut u = vec![0.0; 3];
    let mut p: Vec<f64> = (0..n_params).map(|i| 0.4 + i as f64 / 5.0).collect();
    let (mut s, mut du) = (vec![1.0, 0.0, 0.0, f64::EPSILON], vec![0.0; 3]);
    let (mut ub, mut pb, mut sb) = (vec![0.0; 3], vec![0.0; n_params], vec![0.0; 4]);
    let mut db = vec![1.0; 3];
    ir::interpret(&rev, &mut [&mut u, &mut p, &mut s, &mut du, &mut ub, &mut pb, &mut sb, &mut db]);
    assert!(bits_eq(&ub, &[0.0, 0.0, 1.0]), "zero-base adjoints: {ub:?}");
    assert!(pb.iter().all(|v| v.is_finite()), "{pb:?}");
}

/// Every dual route has the derivatives of `xⁿ` at a zero base: `n(n−1)…(n−k+1)·0ⁿ⁻ᵏ`, with `0` for
/// an infinite power (an exponent below the order, #3158), and the value `powf`'s. Mutations that
/// redden it: any of `DualT::pow`, `Dual2::powd` or `Taylor::pow` constant at a zero base.
#[test]
fn every_dual_takes_the_power_rule_at_a_zero_base() {
    use crate::sens::jet::DualT;
    use crate::sens::taylor::Taylor;
    for (n, d) in [
        (0.0, [1.0, 0.0, 0.0, 0.0]),
        (0.56, [0.0; 4]),
        (1.0, [0.0, 1.0, 0.0, 0.0]),
        (1.6, [0.0; 4]),
        (2.0, [0.0, 0.0, 2.0, 0.0]),
        (3.0, [0.0, 0.0, 0.0, 6.0]),
        (4.0, [0.0; 4]),
    ] {
        let d2 = PkNum::pow(<Dual2<1> as PkNum>::var(0.0, 0), <Dual2<1> as PkNum>::from_f64(n));
        assert_eq!((d2.value, d2.grad[0], d2.hess[0][0]), (d[0], d[1], d[2]), "Dual2, n = {n}");
        type D2 = DualT<1, DualT<1, f64>>;
        let inner = <DualT<1, f64> as PkNum>::var(0.0, 0);
        let dt = PkNum::pow(D2 { v: inner, g: [PkNum::from_f64(1.0)] }, D2::from_f64(n));
        assert_eq!((dt.v.v, dt.g[0].v, dt.g[0].g[0]), (d[0], d[1], d[2]), "DualT, n = {n}");
        type S = Taylor<1, 3, 4>;
        let ty = PkNum::pow(<S as PkNum>::var(0.0, 0), <S as PkNum>::from_f64(n));
        // A Taylor coefficient is the derivative over `k!`.
        let want = [d[0], d[1], d[2] / 2.0, d[3] / 6.0];
        assert_eq!(ty.c[..], want, "Taylor, n = {n}");
    }
}

// ---- The written clock on reset data (#1978) ---------------------------------------------

/// Every `f64` and dual entry point of the `[odes]` RHS reads `TIME`/`T` as `t − offset`, the
/// offset at `params[TIME_OFFSET_SLOT]` (the dual's as an argument), and `TAFD`/`TAD` from
/// their anchors: at `t = 10` with offset and anchors `7.5` they write exactly what they
/// write at `t = 2.5` with `0`, bit for bit (`10 − 7.5 = 2.5` is exact). The compiled program
/// (closure, `DirectRhsF64::eval`, `BoundMain`, the dual `eval_rhs_at_offset`) and the
/// interpreted one (`tanh` keeps it off the compiler; it reads `TIME` through the
/// thread-local guard and `T` through its slot). Mutations, each reddens its entry point:
/// the bare `t` in `RhsBindingPlan::f64_seeds`, in `BoundMain::call`, in the interpreter's
/// `time`, in its `ModelTimeGuard`, or in `eval_rhs_at_offset`.
#[test]
fn every_rhs_entry_point_reads_the_written_clock() {
    use crate::types::{EXT_PARAMS_LEN, MAX_PK_PARAMS, TIME_OFFSET_SLOT};
    let compiled = "  d/dt(x1) = -A * (1 + 0.05 * T) * x1
  d/dt(x2) = A * x1 - B * (1 + 0.01 * TIME) * x2
  d/dt(x3) = C * (TAFD + 0.5 * TAD)";
    // A block `if` condition is the one place a bare `TIME` stays `Op::PushTime`'s
    // expression, read through the guard: written `2.5` is below `5`, engine `10` above.
    let interpreted = "  d/dt(x1) = -A * (1 + 0.05 * T) * x1
  d/dt(x2) = A * x1 - B * (1 + tanh(0.1 * TIME)) * x2
  if (TIME > 5.0) {
    d/dt(x3) = 0.0
  } else {
    d/dt(x3) = C * (TAFD + 0.5 * TAD)
  }";
    let ext = |clock: f64| {
        let mut p = vec![0.9; EXT_PARAMS_LEN];
        p[MAX_PK_PARAMS] = clock;
        p[MAX_PK_PARAMS + 1] = clock;
        p[TIME_OFFSET_SLOT] = clock;
        p
    };
    let (shifted, plain) = (ext(7.5), ext(0.0));
    let u = [1.3, 0.7, 0.2];
    for (odes, native) in [(compiled, true), (interpreted, false)] {
        let text = format!(
            "[parameters]
  theta TVA(1.0, 0.01, 10.0)
  theta TVB(2.0, 0.01, 10.0)
  theta TVC(0.5, 0.01, 10.0)
  omega ETA_A ~ 0.1
  sigma S ~ 0.1 (sd)
[individual_parameters]
  A = TVA * exp(ETA_A)
  B = TVB
  C = TVC
[structural_model]
  ode(obs_cmt=x2, states=[x1, x2, x3])
[odes]
{odes}
[error_model]
  DV ~ proportional(S)
"
        );
        let model = parse_model_string(&text).unwrap();
        let spec = model.ode_spec.as_ref().unwrap();
        let prog = spec.rhs_program.as_ref().unwrap();
        assert_eq!(prog.reg.is_some(), native, "{odes}");
        let closure = |p: &[f64], t: f64| {
            let mut du = vec![9.0; 3];
            (spec.rhs)(&u, p, t, &mut du);
            du
        };
        let want = closure(&plain, 2.5);
        assert!(want.iter().all(|v| v.is_finite()), "{want:?}");
        assert!(bits_eq(&closure(&shifted, 10.0), &want), "closure, {odes}");
        // Non-degenerate: the engine clock writes something else.
        assert!(!bits_eq(&closure(&plain, 10.0), &want), "the clock must matter, {odes}");
        if native {
            let direct = prog.direct_f64(spec.rhs.as_ref()).expect("native");
            let mut du = vec![9.0; 3];
            assert!(direct.eval(&u, &shifted, 10.0, &mut du));
            assert!(bits_eq(&du, &want), "DirectRhsF64::eval");
            let bound = direct.bind(&shifted, 3).expect("binds");
            let mut du = vec![9.0; 3];
            bound.call(&u, &shifted, 10.0, &mut du);
            assert!(bits_eq(&du, &want), "BoundMain::call");
        }
        let (mut vars, mut stack, mut du) = (Vec::new(), Vec::new(), vec![9.0; 3]);
        crate::sens::ode_provider::eval_rhs_at_offset::<f64>(
            prog, &u, &shifted, 10.0, 0.0, 7.5, 7.5, 7.5, &mut du, &mut vars, &mut stack,
        );
        assert!(bits_eq(&du, &want), "eval_rhs_at_offset, {odes}");
    }
}
