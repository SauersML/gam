use ndarray::Array2;

/// Add `rho_block` to the leading block of an outer Hessian, where there is one.
pub fn add_rho_block_dense_to_hessian(
    hessian: &mut Option<Array2<f64>>,
    rho_block: &Array2<f64>,
) -> Result<(), String> {
    let (k, columns) = rho_block.dim();
    if k != columns {
        return Err(format!("rho-block Hessian update must be square, got {k}x{columns}"));
    }
    if let Some(h) = hessian {
        if k > h.nrows() || k > h.ncols() {
            return Err(format!(
                "rho-block Hessian update shape mismatch: got {k}x{k}, outer Hessian is {}x{}",
                h.nrows(),
                h.ncols()
            ));
        }
        let mut block = h.slice_mut(ndarray::s![..k, ..k]);
        block += rho_block;
    }
    Ok(())
}
