//! The error for a family that was given the wrong number of parameter blocks. It lives here so
//! that a crate below `gam-models` can convert it into its own error type.

/// A family that needs `expected` parameter blocks was given `got`.
pub struct BlockCountMismatch {
    /// The family's or term's name, which starts the message.
    pub family: String,
    pub expected: usize,
    pub got: usize,
}

impl BlockCountMismatch {
    /// For example `"FooFamily expects 2 blocks, got 1"`.
    pub fn message(&self) -> String {
        let unit = if self.expected == 1 {
            "block"
        } else {
            "blocks"
        };
        format!(
            "{} expects {} {unit}, got {}",
            self.family, self.expected, self.got
        )
    }
}

impl From<BlockCountMismatch> for String {
    fn from(err: BlockCountMismatch) -> String {
        err.message()
    }
}
