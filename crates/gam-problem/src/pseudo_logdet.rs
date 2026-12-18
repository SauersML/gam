/// How the penalized Hessian's log-determinant and derivatives treat the
/// spectrum below the stability floor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PseudoLogdetMode {
    /// Keep every eigenpair, regularized smoothly.
    #[default]
    Smooth,
    /// Leave out the directions without curvature, from the log-determinant, its derivative traces and
    /// the solves: no penalty reaches them, and the other curvature is flat along them.
    HardPseudo,
    /// Require a positive definite Hessian and regularize nothing. This is what a Laplace
    /// approximation needs at a certified local mode; an indefinite stationary point is refused,
    /// since any repair would change the objective.
    PositiveDefinite,
}
