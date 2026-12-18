//! How the design of a collection moves with the length scales `ψ` of its smooths.
//!
//! A smooth gives up what it shares with the smooths it contains. With `X` its own columns and `C`
//! those of the others, its block is `D = X − C·R`, where `R` makes `CᵀD = 0`. A length scale that
//! moves `C` therefore moves `D` as well. With a prime and a dot for the derivatives in two of them,
//!
//! ```text
//! D′ = X′ − C′R − C R′                              CᵀD′ = −C′ᵀD
//! Ḋ′ = Ẋ′ − Ċ′R − C′Ṙ − ĊR′ − C Ṙ′                  CᵀḊ′ = −Ċ′ᵀD − C′ᵀḊ − ĊᵀD′
//! ```
//!
//! and [`FixedRowSpaceProjector::derivative_of_rest`] solves each line for the derivatives of `D`
//! and of `R`. The penalties of the smooth are those of `X` and stand still.

use super::*;
use crate::basis::{FixedRowSpaceProjector, ImplicitDesignPsiDerivative};
use gam_linalg::faer_ndarray::fast_atb;
use gam_problem::{
    CustomFamilyPsiDerivativeOperator, JointPsiDerivatives, PsiDerivative, PsiDerivativeMatrices,
    PsiDerivativePart,
};

/// The derivatives of a smooth's own columns `X` in its own coordinates.
pub enum OwnPsiDerivatives {
    Radial(ImplicitDesignPsiDerivative),
    Matrices(PsiDerivativeMatrices),
}

impl OwnPsiDerivatives {
    /// Those of `D`, whose `C` stands still.
    fn of_rest(
        self,
        gauge: Option<&SmoothCollectionGauge>,
    ) -> Result<Arc<dyn CustomFamilyPsiDerivativeOperator>, BasisError> {
        let Some(gauge) = gauge else { return Ok(self.of_own_columns()) };
        let projector =
            FixedRowSpaceProjector::from_constraint_block(gauge.constraint_block.view())?;
        Ok(match self {
            Self::Radial(operator) => Arc::new(operator.with_fixed_row_space_projection(projector)?),
            Self::Matrices(mut matrices) => {
                for matrix in matrices.values_mut() {
                    projector.project_matrix_in_place(matrix)?;
                }
                Arc::new(matrices)
            }
        })
    }

    fn of_own_columns(self) -> Arc<dyn CustomFamilyPsiDerivativeOperator> {
        match self {
            Self::Radial(operator) => Arc::new(operator),
            Self::Matrices(matrices) => Arc::new(matrices),
        }
    }
}

/// A smooth with coordinates of its own.
pub struct MovingSmooth {
    pub term: usize,
    /// How many coordinates it has.
    pub axes: usize,
    pub derivatives: OwnPsiDerivatives,
}

/// How the design moves with one coordinate `ψ`.
#[derive(Clone)]
pub struct PsiDesign {
    /// The derivatives of `columns` in all coordinates of the group.
    pub operator: Arc<dyn CustomFamilyPsiDerivativeOperator>,
    /// This coordinate in the operator.
    pub axis: usize,
    /// How many coordinates the group has.
    pub axes: usize,
    /// Coordinates of two groups have no mixed derivative.
    pub group: usize,
    pub columns: Range<usize>,
}

/// How the design moves with each coordinate of the `moving` smooths, in their order.
///
/// The smooths begin at the column `first_column` of the design.
pub fn psi_designs(
    termspecs: &[SmoothTermSpec],
    smooth: &SmoothDesign,
    first_column: usize,
    moving: Vec<MovingSmooth>,
) -> Result<Vec<PsiDesign>, BasisError> {
    let mut term_of_axis = Vec::new();
    let mut own: Vec<Option<(Range<usize>, OwnPsiDerivatives)>> =
        termspecs.iter().map(|_| None).collect();
    for MovingSmooth { term, axes, derivatives } in moving {
        let first = term_of_axis.len();
        term_of_axis.extend(std::iter::repeat_n(term, axes));
        own[term] = Some((first..first + axes, derivatives));
    }
    let axes = term_of_axis.len();

    // A smooth is in the group of every smooth it follows.
    let mut groups: Vec<usize> = (0..termspecs.len()).collect();
    let mut parts: Vec<Option<PsiDerivativePart>> = vec![None; termspecs.len()];
    for term in analyze_smooth_ownership(termspecs).ownership_order {
        let gauge = smooth.terms[term].collection_gauge.as_ref();
        let own = own[term].take();
        let mut follows = false;
        for &owner in gauge.iter().flat_map(|gauge| &gauge.chart.owner_terms) {
            if parts[owner].is_some() {
                follows = true;
                let joined = groups[owner];
                for group in groups.iter_mut().filter(|group| **group == joined) {
                    *group = term;
                }
            }
        }
        parts[term] = match gauge {
            Some(gauge) if follows => {
                let own = own.map(|(axes, derivatives)| PsiDerivativePart::Own {
                    operator: derivatives.of_own_columns(),
                    axes,
                });
                let matrices = follow(smooth, term, gauge, &parts, own.as_ref(), axes)?;
                Some(PsiDerivativePart::Matrices(matrices))
            }
            _ => own
                .map(|(axes, derivatives)| {
                    let operator = derivatives.of_rest(gauge)?;
                    Ok::<_, BasisError>(PsiDerivativePart::Own { operator, axes })
                })
                .transpose()?,
        };
    }

    let mut of_group = BTreeMap::new();
    for &term in &term_of_axis {
        let group = groups[term];
        if of_group.contains_key(&group) {
            continue;
        }
        let mut members: Vec<(Range<usize>, PsiDerivativePart)> = (0..termspecs.len())
            .filter(|&member| groups[member] == group)
            .filter_map(|member| {
                let columns = &smooth.terms[member].coeff_range;
                let columns = first_column + columns.start..first_column + columns.end;
                Some((columns, parts[member].take()?))
            })
            .collect();
        let start = members.iter().map(|(columns, _)| columns.start).min().unwrap_or(0);
        let end = members.iter().map(|(columns, _)| columns.end).max().unwrap_or(0);
        let (first, operator) = match members.as_slice() {
            [(_, PsiDerivativePart::Own { operator, axes })] => (axes.start, Arc::clone(operator)),
            _ => {
                for (columns, _) in &mut members {
                    *columns = columns.start - start..columns.end - start;
                }
                let rows = smooth.term_designs[term].nrows();
                let joint = JointPsiDerivatives::new(rows, end - start, members);
                (0, Arc::new(joint) as Arc<dyn CustomFamilyPsiDerivativeOperator>)
            }
        };
        let axes = term_of_axis.iter().filter(|&&other| groups[other] == group).count();
        let design = PsiDesign { operator, axis: 0, axes, group, columns: start..end };
        of_group.insert(group, (first, design));
    }
    let of_axis = |(axis, &term): (usize, &usize)| {
        let (first, design) = &of_group[&groups[term]];
        PsiDesign { axis: axis - first, ..design.clone() }
    };
    Ok(term_of_axis.iter().enumerate().map(of_axis).collect())
}

/// The derivatives of the block `D` of `term`, whose `C` moves. `parts` are those of the smooths
/// before it and `own` those of `X`.
fn follow(
    smooth: &SmoothDesign,
    term: usize,
    gauge: &SmoothCollectionGauge,
    parts: &[Option<PsiDerivativePart>],
    own: Option<&PsiDerivativePart>,
    axes: usize,
) -> Result<PsiDerivativeMatrices, BasisError> {
    use PsiDerivative::{First, Second};
    let block = gauge.constraint_block.view();
    let projector = FixedRowSpaceProjector::from_constraint_block(block)?;
    let design = smooth.term_designs[term]
        .try_to_dense_by_chunks("a smooth that follows a length scale")
        .map_err(BasisError::InvalidInput)?;
    let correction = &gauge.chart.correction;
    let (rows, columns) = design.dim();

    // `C′`, or `None` where it is zero.
    let moved_block = |derivative: PsiDerivative| -> Result<Option<Array2<f64>>, BasisError> {
        let mut moved: Option<Array2<f64>> = None;
        let mut end = block.ncols();
        for &owner in gauge.chart.owner_terms.iter().rev() {
            let start = end - smooth.term_designs[owner].ncols();
            if let Some(part) = &parts[owner]
                && let Some(matrix) = part.matrix(derivative)?
            {
                moved
                    .get_or_insert_with(|| Array2::zeros(block.dim()))
                    .slice_mut(s![.., start..end])
                    .assign(&matrix);
            }
            end = start;
        }
        Ok(moved)
    };
    let own_part = |derivative: PsiDerivative| match own {
        Some(own) => own.matrix(derivative),
        None => Ok(None),
    };
    // `X′` without the products `C′R`, each given as `C′`, `R` and `D`.
    let of_rest = |own: Option<Array2<f64>>,
                   products: &[(&Option<Array2<f64>>, &Array2<f64>, &Array2<f64>)]| {
        let mut rest = own.unwrap_or_else(|| Array2::zeros((rows, columns)));
        let mut owed = Array2::<f64>::zeros((block.ncols(), columns));
        for &(moved, correction, design) in products {
            if let Some(moved) = moved {
                rest -= &fast_ab(moved, correction);
                owed += &fast_atb(moved, design);
            }
        }
        projector.derivative_of_rest(rest, &owed)
    };

    /// `C′`, `D′` and `R′`.
    struct Moved {
        block: Option<Array2<f64>>,
        design: Array2<f64>,
        correction: Array2<f64>,
    }
    let mut first: Vec<Option<Moved>> = Vec::with_capacity(axes);
    for axis in 0..axes {
        let (block, own) = (moved_block(First(axis))?, own_part(First(axis))?);
        first.push((block.is_some() || own.is_some()).then(|| {
            let (design, correction) = of_rest(own, &[(&block, correction, &design)]);
            Moved { block, design, correction }
        }));
    }
    let mut matrices = Vec::new();
    for (i, a) in first.iter().enumerate() {
        for (j, b) in first.iter().enumerate().skip(i) {
            let (Some(a), Some(b)) = (a, b) else { continue };
            let (block, own) = (moved_block(Second(i, j))?, own_part(Second(i, j))?);
            if [&block, &own, &a.block, &b.block].iter().all(|part| part.is_none()) {
                continue;
            }
            let products = [
                (&block, correction, &design),
                (&a.block, &b.correction, &b.design),
                (&b.block, &a.correction, &a.design),
            ];
            matrices.push((Second(i, j), of_rest(own, &products).0));
        }
    }
    for (axis, moved) in first.into_iter().enumerate() {
        matrices.extend(moved.map(|moved| (First(axis), moved.design)));
    }
    PsiDerivativeMatrices::new(rows, columns, matrices)
}
