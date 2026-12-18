//! Why the #784 block-local correction to the Laplace approximation could not be integrated.

/// Why a block could not be integrated at the orders asked for.
#[derive(Clone, Debug)]
pub enum BlockQuadratureRefusal {
    /// The memory governor did not admit a one-node chunk of the product rule (accumulators, rule
    /// tables and one node's target working set), or its size overflows `usize`. The rule is
    /// streamed, so the node count itself never meets the budget.
    WorkingMemory {
        axis_orders: Vec<usize>,
        /// `None` when the node count itself overflows `usize`.
        node_count: Option<usize>,
        reason: String,
    },
    /// The Gauss–Hermite rule of this order has a weight that underflows to zero.
    UnrepresentableOrder { axis: usize, order: usize },
    /// The axis was evaluated at every order through `max_representable_order` and is unresolved
    /// there, so no order is left to raise it to (#784). It is measured at that ceiling, not
    /// projected from a rate. `running_minimum` is the axis's smallest paired difference at any
    /// order.
    UnresolvableAtRepresentableOrders {
        order: usize,
        running_minimum: f64,
        max_representable_order: usize,
    },
    /// A cell of the one-axis composite rule had to be bisected, but its midpoint rounds onto an
    /// endpoint (#784). `lower_z` and `upper_z` are the cell's ends in the standard-normal
    /// coordinate, `cell_error` its Gauss–Kronrod error share.
    IndivisibleCompositeCell {
        lower_z: f64,
        upper_z: f64,
        cell_error: f64,
    },
    /// The one-axis composite rule misses what its caller resolves, but every cell's error share
    /// is inside its own rounding band: the spread that the arithmetic of the node masses and the
    /// target's excess can leave. The estimate is then noise, and bisecting would chase it without
    /// end (#784).
    /// `rounding_floor` is the sum of the cells' bands.
    CompositeRoundingFloor { cells: usize, rounding_floor: f64 },
    /// Any other failure: non-positive curvature, infeasible nodes, non-finite output, a malformed
    /// order list.
    Integration(String),
}

impl std::fmt::Display for BlockQuadratureRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WorkingMemory {
                axis_orders,
                node_count,
                reason,
            } => match node_count {
                Some(nodes) => write!(
                    f,
                    "the {nodes}-node product rule at axis orders {axis_orders:?} is not admitted by \
                     the memory budget: {reason}"
                ),
                None => write!(
                    f,
                    "the product rule at axis orders {axis_orders:?} has a node count that \
                     overflows usize: {reason}"
                ),
            },
            Self::UnrepresentableOrder { axis, order } => write!(
                f,
                "axis {axis} at Gauss–Hermite order {order} carries a weight that underflows to \
                 zero"
            ),
            Self::UnresolvableAtRepresentableOrders {
                order,
                running_minimum,
                max_representable_order,
            } => write!(
                f,
                "unresolved through the largest representable Gauss–Hermite order: the axis \
                 reached order {order} (of {max_representable_order}), and its smallest paired \
                 difference at any order was {running_minimum:.4e}"
            ),
            Self::IndivisibleCompositeCell {
                lower_z,
                upper_z,
                cell_error,
            } => write!(
                f,
                "the composite Gauss–Kronrod cell z ∈ [{lower_z:.6e}, {upper_z:.6e}] carries \
                 error {cell_error:.4e} and its midpoint rounds onto an endpoint, so it cannot \
                 be bisected"
            ),
            Self::CompositeRoundingFloor {
                cells,
                rounding_floor,
            } => write!(
                f,
                "every cell of the {cells}-cell composite Gauss–Kronrod partition carries an \
                 error share inside its rounding band (the bands sum to {rounding_floor:.4e}), \
                 so the remaining error is not measurable at working precision"
            ),
            Self::Integration(reason) => f.write_str(reason),
        }
    }
}

/// An order search that stopped with an axis still unresolved.
#[derive(Clone, Debug)]
pub struct BlockQuadratureOrderRefusal {
    /// The unresolved axis the search was raising when it stopped.
    pub axis: usize,
    /// The orders at which it stopped.
    pub axis_orders: Vec<usize>,
    /// That axis's paired difference there; `+∞` when no rule was evaluated.
    pub paired_error: f64,
    /// `min(|Δ_b|, next-order remainder)` there.
    pub resolution_target: f64,
    /// Why the next orders could not be evaluated.
    pub cause: BlockQuadratureRefusal,
}

impl std::fmt::Display for BlockQuadratureOrderRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "axis {} stayed unresolved at axis orders {:?} (paired difference {:.4e} against \
             resolution target {:.4e}): {}",
            self.axis, self.axis_orders, self.paired_error, self.resolution_target, self.cause
        )
    }
}
