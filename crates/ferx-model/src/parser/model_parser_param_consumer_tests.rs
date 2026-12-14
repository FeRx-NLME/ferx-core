use super::{extract_blocks, param_consumers_of};

/// #3283: the consumer set keeps every value a consuming block reads, and drops its keys,
/// assignment targets, call names, directives, fixed option words, state labels, ODE
/// states and the `if`/`else` keywords.
/// Dies under: any one drop of `param_consumers_of` / `collect_value_tokens` removed
/// (its name appears in `got`), or widened to a value (its value is missing).
#[test]
fn param_consumers_are_the_values_read() {
    let consumers = |src: &str| {
        let mut got: Vec<String> =
            param_consumers_of(&extract_blocks(src).unwrap()).into_iter().collect();
        got.sort();
        got
    };
    let ode = "[structural_model]\n  ode(obs_cmt=central, states=[depot, central])\n\n\
               [odes]\n  d/dt(depot) = -KA * depot\n  \
               d/dt(central) = KA * depot - exp(KE) * central\n\n\
               [scaling]\n  y = central / V2 + if (X == 1) A else B\n  obs_scale = OS\n";
    assert_eq!(consumers(ode), ["A", "B", "KA", "KE", "OS", "V2", "X"]);
    let pk = "[structural_model]\n  pk one_cpt_iv(cl=CL, v=VC)\n";
    assert_eq!(consumers(pk), ["CL", "VC"]);
    #[cfg(feature = "markov")]
    {
        let markov = format!(
            "{pk}\n[markov_model]\n  type = dtmm\n  states = [s0=0, s1=1]\n  \
             transition s0 -> s1 = exp(LQ01)\n"
        );
        assert_eq!(consumers(&markov), ["CL", "LQ01", "VC"]);
    }
    #[cfg(feature = "survival")]
    {
        let event = format!("{pk}\n[event_model]\n  family = weibull\n  scale = H0\n");
        assert_eq!(consumers(&event), ["CL", "H0", "VC"]);
    }
}
