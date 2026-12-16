//! The effects of the levels of a factor, and of the combinations of levels of several factors.

use super::term_design::linear_function_mass;
use super::*;
use gam_linalg::matrix::{DenseDesignMatrix, RandomEffectOperator, SparseDesignMatrix};

/// One coefficient for each level of a factor, and one ridge for all of them: they are draws from
/// one Gaussian.
///
/// Several factors have a coefficient for each combination of their levels (a cell) that occurs
/// in the data. With numeric columns it is the slope of the cell in their product, so `x:g` gives
/// every level of `g` a slope in `x`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomEffectTermSpec {
    pub name: String,
    pub factor_cols: Vec<usize>,
    pub numeric_cols: Vec<usize>,
    /// The other terms of the model that describe a part of this one. Each is given by the
    /// factors it has, as places in `factor_cols`, and has none if it is in the numeric columns
    /// alone. The effects are then the deviations from what those terms can describe: beside
    /// `x:g`, `x` is the average slope of the levels, and no level of `g` is a reference.
    pub parents: Vec<Vec<usize>>,
    /// Whether the model has the effects of the same cells without the numeric columns, as `g`
    /// beside `x:g`. The slopes are then measured from the mean of `x`, and the effects of `g`
    /// are those at that mean. At `x = 0`, for a year the year 0, they could lie far outside the
    /// data, and the fit would depend on where `x` has its zero.
    pub beside_levels: bool,
    /// What the fit has fixed. A prediction must use the same cells.
    pub frozen: Option<FrozenCells>,
    /// Whether a level that the fit never saw is predicted from the prior, with the effect zero,
    /// instead of being refused.
    ///
    /// Only a genuine random effect, `group(g)` or `s(g, bs="re")`, does so. A fixed factor, a
    /// bare `g` or `factor(g)`, refuses such a level instead of giving it the average of the
    /// others (#2102, #2137). The schema does that for a factor of strings, and
    /// [`build_random_effect_block`] for one of numbers such as `factor(year)`.
    pub lenient_unseen: bool,
}

/// The cells of a fitted [`RandomEffectTermSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenCells {
    /// The levels of each cell, as the canonical bit patterns of their values in the order of
    /// `factor_cols`. The cells are sorted, so that they do not depend on the order of the rows.
    pub cells: Vec<Vec<u64>>,
    /// What is subtracted from the product of the numeric columns: its mean over the rows of the
    /// fit where the model has the effects of the cells themselves, and zero otherwise.
    pub center: f64,
    /// The mean square of the centred product over the rows of the fit, and one without numeric
    /// columns. It scales the ridge, so that the smoothing parameter has no units.
    pub function_mass: f64,
}

impl FrozenCells {
    /// The levels that the factor at `place` has in the cells.
    pub fn levels(&self, place: usize) -> Vec<u64> {
        let levels: BTreeSet<u64> = self.cells.iter().map(|cell| cell[place]).collect();
        levels.into_iter().collect()
    }
}

impl RandomEffectTermSpec {
    /// The effects of the levels of one factor.
    pub fn of_factor(name: impl Into<String>, column: usize, lenient_unseen: bool) -> Self {
        Self { lenient_unseen, ..Self::interaction(name, vec![column], Vec::new()) }
    }

    /// The effects of the cells of an interaction, in a model without other terms.
    pub fn interaction(
        name: impl Into<String>,
        factor_cols: Vec<usize>,
        numeric_cols: Vec<usize>,
    ) -> Self {
        Self {
            name: name.into(),
            factor_cols,
            numeric_cols,
            parents: Vec::new(),
            beside_levels: false,
            frozen: None,
            lenient_unseen: false,
        }
    }

    /// The effects of one factor as a fit to these levels has them.
    pub fn with_levels(self, levels: &[f64]) -> Self {
        let cells = levels.iter().map(|&level| vec![gam_data::canonical_level_bits(level)]).collect();
        Self { frozen: Some(FrozenCells { cells, center: 0.0, function_mass: 1.0 }), ..self }
    }

    /// The factor whose main effect this term is, or `None` for an interaction.
    pub fn main_effect_of(&self) -> Option<usize> {
        match self.factor_cols[..] {
            [column] if self.numeric_cols.is_empty() => Some(column),
            _ => None,
        }
    }

    /// The levels of the factors in a row of the data.
    pub fn cell(&self, row: ArrayView1<'_, f64>) -> Vec<u64> {
        self.factor_cols.iter().map(|&col| gam_data::canonical_level_bits(row[col])).collect()
    }

    /// The product of the numeric columns in a row of the data, and one without any.
    pub fn numeric_product(&self, row: ArrayView1<'_, f64>) -> f64 {
        self.numeric_cols.iter().map(|&col| row[col]).product()
    }

    /// What the slopes of the cells are measured from, for the product of the numeric columns in
    /// the rows of a fit ([`FrozenCells::center`]).
    fn center_of(&self, products: &Array1<f64>) -> f64 {
        if self.beside_levels { products.mean().unwrap_or(0.0) } else { 0.0 }
    }

    /// The cells with an effect that the data can tell. A cell where the product of the numeric
    /// columns is always at the center has none. Nor has one where it is constant, if the cell
    /// also has an effect of its own, unless the effects are draws: then both have a share in it.
    pub(crate) fn observed_cells(&self, data: ArrayView2<'_, f64>) -> BTreeSet<Vec<u64>> {
        let products: Array1<f64> = data.outer_iter().map(|row| self.numeric_product(row)).collect();
        let center = self.center_of(&products);
        let mut first_product = BTreeMap::new();
        let mut observed = BTreeSet::new();
        for (row, &product) in data.outer_iter().zip(&products) {
            let cell = self.cell(row);
            let without_effect = if self.beside_levels && !self.lenient_unseen {
                *first_product.entry(cell.clone()).or_insert(product)
            } else {
                center
            };
            if product != without_effect {
                observed.insert(cell);
            }
        }
        observed
    }

    /// The levels of the parents that a cell belongs to.
    fn parent_levels(&self, cell: &[u64]) -> impl Iterator<Item = ParentLevel> {
        self.parents.iter().enumerate().map(move |(parent, places)| {
            (parent, places.iter().map(|&place| cell[place]).collect())
        })
    }

    /// The places in `cells` of those that a coefficient is named after.
    ///
    /// Parents can describe as many cells exactly as they have directions. The first such cells
    /// get no coefficient, and every other coefficient is its cell's difference from them: for
    /// `x:g` beside `x`, the slope of a level less that of the first level. What the design then
    /// has is only the part of that difference that the parents leave, which is the same
    /// whichever cells come first.
    pub(crate) fn named_cells(&self, cells: &[Vec<u64>]) -> Vec<usize> {
        // A cell is a row with a one at each of its parents' levels, and gets a name if the rows
        // before it span it. They are kept in echelon form, each at its first level and divided
        // by its entry there, so that a row has few entries however many cells there are.
        let mut echelon = BTreeMap::<ParentLevel, BTreeMap<ParentLevel, f64>>::new();
        let spanned = |cell: &Vec<u64>| {
            let mut row: BTreeMap<ParentLevel, f64> =
                self.parent_levels(cell).map(|level| (level, 1.0)).collect();
            while let Some((first, value)) = row.pop_first() {
                let Some(earlier) = echelon.get(&first) else {
                    row.values_mut().for_each(|entry| *entry /= value);
                    echelon.insert(first, row);
                    return false;
                };
                for (level, weight) in earlier {
                    let entry = row.get(level).copied().unwrap_or(0.0) - value * weight;
                    // The entries are ratios of small whole numbers, so this one is roundoff.
                    if entry.abs() <= f64::EPSILON.sqrt() {
                        row.remove(level);
                    } else {
                        row.insert(level.clone(), entry);
                    }
                }
            }
            true
        };
        let named: Vec<bool> = cells.iter().map(spanned).collect();
        (0..cells.len()).filter(|&at| named[at]).collect()
    }

    /// Refuses an interaction whose effects take more than `limit` bytes. They are kept as a matrix
    /// of the cells by the named ones where the parents connect all cells, as `a` and `b` do for
    /// `a:b`, and the penalty is one of the named cells by themselves in any case.
    fn fits_in(&self, limit: usize, cells: usize, named: usize) -> Result<(), BasisError> {
        let bytes = crate::basis::dense_design_bytes(cells, named);
        if self.parents.is_empty() || bytes <= limit {
            return Ok(());
        }
        crate::bail_invalid_basis!(
            "`{}` has {named} coefficients. As deviations from the other terms with the same \
             factors they need a matrix of {:.1} GB, and this machine allows {:.1} GB for one. Put \
             the combinations into one column and use group() on it, or leave those terms out",
            self.name,
            bytes as f64 / 1e9,
            limit as f64 / 1e9
        );
    }

    /// The effect of every cell as a combination of the coefficients, given by their places in
    /// `named` and their weights. `None` when each cell has a coefficient of its own.
    ///
    /// The effects are what the parents leave of the named cells, `I − P` with the projection `P`
    /// onto the parents' levels. It connects two cells only where they share such a level,
    /// directly or through other cells: for `school:class` beside `school`, the classes of one
    /// school.
    fn effects(&self, cells: &[Vec<u64>], named: &[usize]) -> Option<Vec<Vec<(usize, f64)>>> {
        if self.parents.is_empty() {
            return None;
        }
        let mut members = BTreeMap::<ParentLevel, Vec<usize>>::new();
        for (at, cell) in cells.iter().enumerate() {
            for level in self.parent_levels(cell) {
                members.entry(level).or_default().push(at);
            }
        }
        let coefficient_at: BTreeMap<usize, usize> =
            named.iter().enumerate().map(|(coefficient, &at)| (at, coefficient)).collect();
        let mut effects = vec![Vec::new(); cells.len()];
        let mut connected = vec![false; cells.len()];
        for start in 0..cells.len() {
            if std::mem::replace(&mut connected[start], true) {
                continue;
            }
            let mut group = vec![start];
            let mut levels = BTreeSet::new();
            let mut next = 0;
            while next < group.len() {
                for level in self.parent_levels(&cells[group[next]]) {
                    if !levels.contains(&level) {
                        let new = members[&level].iter().copied();
                        group.extend(new.filter(|&at| !std::mem::replace(&mut connected[at], true)));
                        levels.insert(level);
                    }
                }
                next += 1;
            }
            let mut described = Vec::new();
            for level in &levels {
                let of_level = |at: &usize| members[level].binary_search(at).is_ok();
                let indicator = group.iter().map(|at| f64::from(u8::from(of_level(at)))).collect();
                extend_orthonormal(&mut described, indicator);
            }
            let named: Vec<(usize, usize)> = (0..group.len())
                .filter_map(|place| Some((place, *coefficient_at.get(&group[place])?)))
                .collect();
            let directions =
                Array2::from_shape_fn((group.len(), described.len()), |(at, k)| described[k][at]);
            let places: Vec<usize> = named.iter().map(|&(place, _)| place).collect();
            let projection = gam_linalg::faer_ndarray::fast_abt(
                &directions,
                &directions.select(ndarray::Axis(0), &places),
            );
            for (row, &at) in group.iter().enumerate() {
                effects[at] = named
                    .iter()
                    .zip(projection.row(row))
                    .map(|(&(place, coefficient), &along)| {
                        (coefficient, f64::from(u8::from(place == row)) - along)
                    })
                    .collect();
            }
        }
        Some(effects)
    }

    /// The cell that each coefficient of the fitted term is named after.
    pub fn coefficient_cells(&self) -> Option<Vec<Vec<u64>>> {
        let cells = &self.frozen.as_ref()?.cells;
        Some(self.named_cells(cells).into_iter().map(|at| cells[at].clone()).collect())
    }
}

/// A parent, as its place in [`RandomEffectTermSpec::parents`], and a level of each of its factors.
type ParentLevel = (usize, Vec<u64>);

/// Adds the part of `vector` that lies outside the span of an orthonormal `basis` to it. Returns
/// whether there was one.
///
/// The vectors here hold zeros and ones, so what is left of a dependent one is roundoff and of any
/// other a sizeable part. The second pass removes what the first leaves by cancellation.
fn extend_orthonormal(basis: &mut Vec<Array1<f64>>, mut vector: Array1<f64>) -> bool {
    let length = vector.dot(&vector).sqrt();
    for _ in 0..2 {
        for direction in basis.iter() {
            let along = direction.dot(&vector);
            vector.scaled_add(-along, direction);
        }
    }
    let rest = vector.dot(&vector).sqrt();
    if rest <= f64::EPSILON.sqrt() * length {
        return false;
    }
    basis.push(vector / rest);
    true
}

/// A [`RandomEffectTermSpec`] on the rows of some data.
#[derive(Debug, Clone)]
pub struct RandomEffectBlock {
    /// The cell of each row, or `None` where the fit had no such cell. Its effect is then zero.
    pub cell_of_row: Vec<Option<usize>>,
    /// The number of coefficients.
    pub width: usize,
    /// The cell that each coefficient is named after ([`RandomEffectTermSpec::named_cells`]).
    named: Vec<usize>,
    pub frozen: FrozenCells,
    /// The centred product of the numeric columns in each row, if there are any.
    product: Option<Array1<f64>>,
    /// The effect of every cell as a combination of the coefficients
    /// ([`RandomEffectTermSpec::effects`]).
    effects: Option<Vec<Vec<(usize, f64)>>>,
}

impl RandomEffectBlock {
    pub fn design(&self) -> Result<DesignBlock, BasisError> {
        if self.product.is_none() && self.effects.is_none() {
            let levels = RandomEffectOperator::new(self.cell_of_row.clone(), self.width);
            return Ok(DesignBlock::RandomEffect(Arc::new(levels)));
        }
        let rows = self.cell_of_row.len();
        let product = self.product.clone().unwrap_or_else(|| Array1::ones(rows));
        let entries_of = |cell: &Option<usize>| match (cell, &self.effects) {
            (None, _) => 0,
            (Some(_), None) => 1,
            (Some(cell), Some(effects)) => effects[*cell].len(),
        };
        let entries: usize = self.cell_of_row.iter().map(entries_of).sum();
        if entries as f64 > BLOCK_SPARSE_MAX_DENSITY * (rows * self.width) as f64 {
            return Ok(DesignBlock::Dense(DenseDesignMatrix::from(self.columns(product.view()))));
        }
        let mut triplets = Vec::with_capacity(entries);
        self.for_each_entry(product.view(), |row, column, value| {
            triplets.push(Triplet::new(row, column, value));
        });
        let sparse = SparseColMat::try_new_from_triplets(rows, self.width, &triplets)
            .map_err(|error| BasisError::SparseCreation(format!("the cells: {error:?}")))?;
        Ok(DesignBlock::Sparse(SparseDesignMatrix::new(sparse)))
    }

    fn for_each_entry(
        &self,
        product: ArrayView1<'_, f64>,
        mut entry: impl FnMut(usize, usize, f64),
    ) {
        for (row, (&cell, &product)) in self.cell_of_row.iter().zip(product).enumerate() {
            let Some(cell) = cell else { continue };
            match &self.effects {
                None => entry(row, cell, product),
                Some(effects) => {
                    for &(column, weight) in &effects[cell] {
                        entry(row, column, product * weight);
                    }
                }
            }
        }
    }

    /// The design with `product` in the place of the product of the numeric columns. A derivative
    /// of that product gives the derivative of the design.
    pub(super) fn columns(&self, product: ArrayView1<'_, f64>) -> Array2<f64> {
        let mut columns = Array2::zeros((self.cell_of_row.len(), self.width));
        self.for_each_entry(product, |row, column, value| columns[[row, column]] = value);
        columns
    }

    /// The sum of the squared effects of the cells, for the coefficients at `columns`.
    pub(super) fn penalty(&self, columns: Range<usize>) -> BlockwisePenalty {
        match &self.effects {
            None => BlockwisePenalty::ridge(columns, self.frozen.function_mass),
            Some(effects) => {
                // With the effects `E = (I − P)N` of the named cells `N`, and `I − P` a
                // projection, `EᵀE = NᵀE`: their rows of `E`.
                let mut squares = Array2::zeros((self.width, self.width));
                for (mut row, &cell) in squares.outer_iter_mut().zip(&self.named) {
                    for &(coefficient, weight) in &effects[cell] {
                        row[coefficient] = weight * self.frozen.function_mass;
                    }
                }
                gam_linalg::matrix::symmetrize_in_place(&mut squares);
                BlockwisePenalty::new(columns, squares)
            }
        }
    }
}

pub fn build_random_effect_block(
    data: ArrayView2<'_, f64>,
    spec: &RandomEffectTermSpec,
) -> Result<RandomEffectBlock, BasisError> {
    for &col in spec.factor_cols.iter().chain(&spec.numeric_cols) {
        validate_term_feature_column_finite(data, "random-effect", &spec.name, col)?;
    }
    let product = match spec.numeric_cols[..] {
        [] => None,
        _ => Some(column_product(data, &spec.numeric_cols)?),
    };
    let frozen = match &spec.frozen {
        Some(frozen) => frozen.clone(),
        None => {
            let center = product.as_ref().map_or(0.0, |product| spec.center_of(product));
            FrozenCells {
                cells: spec.observed_cells(data).into_iter().collect(),
                center,
                function_mass: match &product {
                    Some(product) => linear_function_mass((product - center).view(), &spec.name)?,
                    None => 1.0,
                },
            }
        }
    };
    let product = product.map(|product| product - frozen.center);
    if frozen.cells.is_empty() {
        crate::bail_invalid_basis!("random-effect term '{}' has no observed levels", spec.name);
    }
    let place_of: BTreeMap<&[u64], usize> =
        frozen.cells.iter().enumerate().map(|(at, cell)| (cell.as_slice(), at)).collect();
    if place_of.len() != frozen.cells.len() {
        crate::bail_invalid_basis!("random-effect term '{}' has a level twice", spec.name);
    }
    let cell_of_row: Vec<Option<usize>> =
        data.outer_iter().map(|row| place_of.get(spec.cell(row).as_slice()).copied()).collect();
    if let Some(col) = spec.main_effect_of()
        && !spec.lenient_unseen
        && let Some(row) = cell_of_row.iter().position(Option::is_none)
    {
        crate::bail_invalid_basis!(
            "unseen level '{}' in fixed factor column '{}' at row {row}; the factor's levels \
             were fixed at fit time and an out-of-vocabulary level cannot be predicted \
             (use group({}) for a random effect that tolerates held-out levels)",
            data[[row, col]],
            spec.name,
            spec.name
        );
    }
    let named = spec.named_cells(&frozen.cells);
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    spec.fits_in(policy.max_single_materialization_bytes, frozen.cells.len(), named.len())?;
    let effects = spec.effects(&frozen.cells, &named);
    Ok(RandomEffectBlock { cell_of_row, width: named.len(), named, frozen, product, effects })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn levels_of_first_column(lenient_unseen: bool) -> RandomEffectTermSpec {
        RandomEffectTermSpec::of_factor("year", 0, lenient_unseen)
    }

    /// #2145: `0.0` and `-0.0` are one level, in the rows of the fit and in those of a prediction.
    #[test]
    fn signed_zeros_are_one_level() {
        let data = array![[-0.0_f64], [0.0], [1.0], [-0.0], [1.0]];
        let block = build_random_effect_block(data.view(), &levels_of_first_column(true)).unwrap();
        assert_eq!((block.width, block.cell_of_row), (2, vec![Some(0), Some(0), Some(1), Some(0), Some(1)]));

        let fitted = levels_of_first_column(true).with_levels(&[0.0, 1.0]);
        let block = build_random_effect_block(array![[-0.0_f64], [1.0]].view(), &fitted).unwrap();
        assert_eq!(block.cell_of_row, [Some(0), Some(1)]);
    }

    /// #2102, #2137: a level that the fit never saw has the effect zero in a random effect. A
    /// fixed factor refuses it, and names it as the user wrote it.
    #[test]
    fn an_unseen_level_is_refused_by_a_fixed_factor_alone() {
        let data = array![[2000.0_f64], [1999.0]];
        let random = levels_of_first_column(true).with_levels(&[2000.0, 2001.0]);
        let block = build_random_effect_block(data.view(), &random).expect("a held-out group");
        assert_eq!(block.cell_of_row, [Some(0), None]);

        let fixed = levels_of_first_column(false).with_levels(&[2000.0, 2001.0]);
        let refusal = build_random_effect_block(data.view(), &fixed).expect_err("unseen").to_string();
        assert!(refusal.contains("unseen level '1999' in fixed factor column 'year'"), "{refusal}");
        let seen = array![[2001.0_f64], [2000.0]];
        let block = build_random_effect_block(seen.view(), &fixed).expect("both levels are known");
        assert_eq!(block.cell_of_row, [Some(1), Some(0)]);

        // The fit takes its levels from its own rows, so that it never refuses one.
        let block = build_random_effect_block(data.view(), &levels_of_first_column(false)).unwrap();
        assert_eq!(block.width, 2);
    }

    /// `x` in column 0, factors with 3 and 2 levels in columns 1 and 2, and no row at `(2, 1)`.
    fn incomplete_cross() -> Array2<f64> {
        let rows: Vec<[f64; 3]> = (0..30)
            .map(|i| [1.0 + (i as f64).sin(), (i % 3) as f64, (i / 3 % 2) as f64])
            .filter(|row| row[1..] != [2.0, 1.0])
            .collect();
        Array2::from_shape_fn((rows.len(), 3), |(i, j)| rows[i][j])
    }

    fn cells_of(factor_cols: &[usize], numeric_cols: &[usize], parents: &[Vec<usize>]) -> RandomEffectTermSpec {
        RandomEffectTermSpec {
            factor_cols: factor_cols.to_vec(),
            numeric_cols: numeric_cols.to_vec(),
            parents: parents.to_vec(),
            ..RandomEffectTermSpec::interaction("cells", Vec::new(), Vec::new())
        }
    }

    fn effects_of(block: &RandomEffectBlock) -> Array2<f64> {
        let mut effects = Array2::zeros((block.frozen.cells.len(), block.width));
        for (at, entries) in block.effects.as_ref().expect("a parent").iter().enumerate() {
            entries.iter().for_each(|&(column, weight)| effects[[at, column]] = weight);
        }
        effects
    }

    /// Beside `x`, the slopes of `x:g` are deviations from their average. The penalty is their sum
    /// of squares, so it does not know which level came first.
    #[test]
    fn slopes_beside_their_average_are_deviations_from_it() {
        let data = incomplete_cross();
        let block = build_random_effect_block(data.view(), &cells_of(&[1], &[0], &[vec![]])).unwrap();
        let effects = effects_of(&block);
        let wanted = array![[-1.0, -1.0], [2.0, -1.0], [-1.0, 2.0]] / 3.0;
        assert!((&effects - &wanted).iter().all(|gap| gap.abs() < 1e-14), "{effects}");

        let coefficients = array![0.7, -0.4];
        let penalty = block.penalty(0..2);
        let slopes = effects.dot(&coefficients);
        let energy = coefficients.dot(&penalty.local.dot(&coefficients));
        assert!((energy - slopes.dot(&slopes) * block.frozen.function_mass).abs() < 1e-13);

        let design = block.columns(data.column(0));
        for (row, fitted) in design.dot(&coefficients).iter().enumerate() {
            let wanted = data[[row, 0]] * slopes[data[[row, 1]] as usize];
            assert!((fitted - wanted).abs() < 1e-14, "row {row}");
        }
    }

    /// Beside `g` the slopes of `x:g` do not know where `x` has its zero, and a level with a single
    /// value of `x` has none.
    #[test]
    fn slopes_beside_the_levels_do_not_depend_on_the_zero_of_x() {
        let columns_from = |start: f64| {
            let mut data = incomplete_cross();
            for mut row in data.outer_iter_mut() {
                row[0] = if row[1] == 2.0 { start } else { row[0] + start };
            }
            let spec =
                RandomEffectTermSpec { beside_levels: true, ..cells_of(&[1], &[0], &[vec![]]) };
            let block = build_random_effect_block(data.view(), &spec).unwrap();
            assert_eq!((block.frozen.cells.len(), block.width), (2, 1), "from {start}");
            let replay = RandomEffectTermSpec { frozen: Some(block.frozen.clone()), ..spec };
            let columns = |block: &RandomEffectBlock| {
                block.columns(block.product.as_ref().expect("a numeric column").view())
            };
            let again = build_random_effect_block(data.view(), &replay).unwrap();
            assert_eq!(columns(&again), columns(&block), "a prediction uses the center of the fit");
            columns(&block)
        };
        let gap = columns_from(2000.0) - columns_from(0.0);
        assert!(gap.iter().all(|gap| gap.abs() < 1e-10), "{gap}");
    }

    /// The cells of `g:h` beside `g` and `h` leave the average of every level of either to them,
    /// also where a combination never occurs. Together they describe every cell.
    #[test]
    fn cells_leave_their_parents_effects_to_the_parents() {
        let data = incomplete_cross();
        let beside = [(vec![vec![0], vec![1]], 1), (vec![vec![0]], 2), (vec![vec![1]], 3), (vec![], 5)];
        for (parents, width) in beside {
            let spec = cells_of(&[1, 2], &[], &parents);
            let block = build_random_effect_block(data.view(), &spec).unwrap();
            assert_eq!((block.frozen.cells.len(), block.width), (5, width), "{parents:?}");
            if parents.is_empty() {
                continue;
            }
            let effects = effects_of(&block);
            for (at, places) in parents.iter().enumerate() {
                let place = places[0];
                for level in block.frozen.levels(place) {
                    let of_level = |cell: &usize| block.frozen.cells[*cell][place] == level;
                    let sum = (0..5)
                        .filter(of_level)
                        .fold(Array1::<f64>::zeros(width), |sum, cell| sum + effects.row(cell));
                    assert!(sum.iter().all(|value| value.abs() < 1e-14), "parent {at}: {sum}");
                }
            }
            // Every direction of the coefficients has a penalty.
            let gram = gam_linalg::faer_ndarray::fast_ata(&effects);
            let gap = &gram - &block.penalty(0..width).local;
            assert!(gap.iter().all(|gap| gap.abs() < 1e-14), "{parents:?}: {gap}");
            let mut independent = Vec::new();
            for row in gram.outer_iter() {
                assert!(extend_orthonormal(&mut independent, row.to_owned()), "{parents:?}");
            }
        }
    }

    /// Which cells get a name is what a dense orthogonalization of their rows says, for three
    /// factors beside all pairs of them, with cells missing.
    #[test]
    fn a_cell_has_a_name_where_the_cells_before_it_describe_it() {
        for skip in 2..9_u64 {
            let cells: Vec<Vec<u64>> = (0..60_u64)
                .filter(|at| at % skip != 1)
                .map(|at| vec![at / 15, at / 5 % 3, at % 5])
                .collect();
            for parents in [vec![vec![0, 1], vec![0, 2], vec![1, 2]], vec![vec![0], vec![1, 2]]] {
                let spec = cells_of(&[0, 1, 2], &[], &parents);
                let levels: BTreeSet<ParentLevel> =
                    cells.iter().flat_map(|cell| spec.parent_levels(cell)).collect();
                let mut before = Vec::new();
                let wanted: Vec<usize> = (0..cells.len())
                    .filter(|&at| {
                        let own: Vec<ParentLevel> = spec.parent_levels(&cells[at]).collect();
                        let row = levels.iter().map(|level| f64::from(u8::from(own.contains(level))));
                        !extend_orthonormal(&mut before, row.collect())
                    })
                    .collect();
                assert!(!wanted.is_empty() && wanted.len() < cells.len(), "without 1 of {skip}");
                assert_eq!(spec.named_cells(&cells), wanted, "{parents:?} without 1 of {skip}");
            }
        }
    }

    #[test]
    fn an_interaction_that_does_not_fit_into_memory_is_refused_before_it_is_built() {
        let beside = cells_of(&[0, 1], &[], &[vec![0], vec![1]]);
        assert!(beside.fits_in(8 * 100 * 81, 100, 81).is_ok());
        let refusal = beside.fits_in(8 * 100 * 81 - 1, 100, 81).unwrap_err().to_string();
        assert!(refusal.contains("81 coefficients") && refusal.contains("group()"), "{refusal}");
        // Without parents each cell has a coefficient of its own, and there is no matrix.
        assert!(cells_of(&[0, 1], &[], &[]).fits_in(0, 10_000, 10_000).is_ok());
    }

    /// The classes of a school are connected with each other only, so that a row of the design has
    /// as many entries as its school has classes with a name, and not one for each class of all.
    #[test]
    fn classes_within_schools_have_a_sparse_design() {
        let (schools, classes) = (200, 5);
        let data = Array2::from_shape_fn((2 * schools * classes, 2), |(row, column)| {
            let class = row % (schools * classes);
            (if column == 0 { class / classes } else { class }) as f64
        });
        let block = build_random_effect_block(data.view(), &cells_of(&[0, 1], &[], &[vec![0]])).unwrap();
        assert_eq!((block.frozen.cells.len(), block.width), (schools * classes, schools * (classes - 1)));
        let DesignBlock::Sparse(design) = block.design().unwrap() else {
            panic!("a dense design");
        };
        assert_eq!(design.val().len(), data.nrows() * (classes - 1));
        let columns = block.columns(Array1::ones(data.nrows()).view());
        assert_eq!(*design.to_dense_arc(), columns);
        for (row, &cell) in block.cell_of_row.iter().enumerate() {
            let sum = columns.row(row).sum();
            let named = block.named.contains(&cell.expect("a cell of the fit"));
            let wanted = if named { 1.0 / classes as f64 } else { 1.0 / classes as f64 - 1.0 };
            assert!((sum - wanted).abs() < 1e-14, "row {row}: {sum}");
        }
    }
}
