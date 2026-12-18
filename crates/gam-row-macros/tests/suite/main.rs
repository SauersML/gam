//! The rows that the macros generate, against the same derivatives written by hand.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod binomial_ls_rows;
#[cfg(test)]
mod cause_specific_rows;
#[cfg(test)]
mod gaussian_rows;
#[cfg(test)]
mod rigid_bms_rows;
#[cfg(test)]
mod sls_rows;
