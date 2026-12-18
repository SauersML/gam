use gam_row_macros::row_program;

fn exponential_stack(x: f64) -> [f64; 5] {
    [x.exp(); 5]
}

row_program! {
    fn gated(x, y, z; open)
    emit [order2, third, fourth];
    leaves { exponential => exponential_stack }
    witnesses [];
    {
        let mut out = mul(x, y);
        if (open > 0.0) {
            out = compose(exponential, out);
            out = mul(out, z);
        }
        return out;
    }
}

row_program! {
    fn plain(x, y, z;)
    emit [order2, third, fourth];
    leaves { exponential => exponential_stack }
    witnesses [];
    {
        let point = mul(x, y);
        let grown = compose(exponential, point);
        return mul(grown, z);
    }
}

/// A gate assigns the channels of its target one after the other. An expression that reads the
/// target's other channels must read them as they were before the first of these assignments (#932).
#[test]
fn a_gate_reads_its_target_as_it_was_before_the_assignment() {
    let (u, v) = ([0.3, -1.1, 0.7], [0.9, 0.4, -0.2]);
    let (value, gradient, hessian, []) = gated_order2(0.6, -0.8, 1.3, 1.0);
    let (plain_value, plain_gradient, plain_hessian, []) = plain_order2(0.6, -0.8, 1.3);
    let agree = |channel: &str, gated: f64, plain: f64| {
        assert!((gated - plain).abs() <= 1e-15 * (1.0 + plain.abs()), "{channel}: {gated} {plain}");
    };
    agree("value", value, plain_value);
    for a in 0..3 {
        agree("gradient", gradient[a], plain_gradient[a]);
        for b in 0..3 {
            agree("order 2", hessian[a][b], plain_hessian[a][b]);
            let third = gated_third_contracted(0.6, -0.8, 1.3, 1.0, &u)[a][b];
            agree("order 3", third, plain_third_contracted(0.6, -0.8, 1.3, &u)[a][b]);
            let fourth = gated_fourth_contracted(0.6, -0.8, 1.3, 1.0, &u, &v)[a][b];
            agree("order 4", fourth, plain_fourth_contracted(0.6, -0.8, 1.3, &u, &v)[a][b]);
        }
    }
    let growth = (0.6_f64 * -0.8).exp();
    agree("slope along x", gradient[0], -0.8 * 1.3 * growth);
    agree("closed gate", gated_order2(0.6, -0.8, 1.3, 0.0).0, 0.6 * -0.8);
}
