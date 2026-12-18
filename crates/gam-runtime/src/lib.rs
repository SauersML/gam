mod cgroup_memory;
pub mod fingerprint;
pub mod host_memory_pool;

pub mod loop_progress;
pub mod parallel;
pub mod resource;
pub mod span;
pub mod test_support;

/// The message of a panic payload: `&'static str` and `String` are what `panic!`, `unwrap` and
/// `expect` produce; anything else is reported as a non-string payload.
pub fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&'static str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}
