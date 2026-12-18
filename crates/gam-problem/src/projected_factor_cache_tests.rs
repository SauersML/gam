#![cfg(test)]
//! [`ProjectedFactorCache`] under the rayon pool.

use super::*;
use std::sync::mpsc;
use std::time::Duration;

/// A producer that runs pool work can be handed a task that asks for its own key. That task must
/// not wait for the producer, which is suspended below it on the same thread.
#[test]
fn a_task_handed_to_the_producer_does_not_wait_for_it() {
    let (done_tx, done_rx) = mpsc::channel();
    // On a thread of its own, so a cache that waits fails this test instead of hanging it.
    std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool of one worker");
        let cache = ProjectedFactorCache::default();
        let key = ProjectedFactorKey::synthetic(7);
        let values: Vec<f64> = pool.install(|| {
            (0..2usize)
                .into_par_iter()
                .map(|task| {
                    let value = cache.get_or_insert_with(key, || {
                        // A product that waits for its own pieces does this.
                        rayon::yield_now();
                        Array2::from_elem((1, 1), task as f64)
                    });
                    value[[0, 0]]
                })
                .collect()
        });
        done_tx
            .send((values, cache.lock().entries.len()))
            .expect("the test waits for both tasks");
    });
    let (values, entries) = done_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("two tasks that share a key both finish");
    assert_eq!(values[0], values[1], "both tasks share the value that was kept");
    assert_eq!(entries, 1);
}
