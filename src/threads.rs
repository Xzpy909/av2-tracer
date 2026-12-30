//! Threads that share the work of the decoder or the encoder.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{available_parallelism, scope, Builder};

/// One thread for each CPU core.
pub(crate) fn default_threads() -> usize {
    available_parallelism().map_or(1, |count| count.get())
}

/// Locks a mutex. The data is still fine after a panic somewhere else.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A limited number of threads that work together.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Threads {
    count: usize,
}

impl Threads {
    pub fn new(count: usize) -> Self {
        Threads { count: count.max(1) }
    }

    pub fn count(self) -> usize {
        self.count
    }

    /// Does pieces of work, and gives the results in the same order. A piece may wait for those
    /// before it.
    pub fn in_parallel<I: Send, R: Send>(
        self,
        items: Vec<I>,
        work: impl Fn(I) -> R + Sync,
    ) -> Vec<R> {
        let count = self.count.min(items.len());
        if count < 2 {
            return items.into_iter().map(work).collect();
        }
        let results: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
        let items = Mutex::new(items.into_iter().zip(&results));
        let run = || loop {
            let next = lock(&items).next();
            let Some((item, result)) = next else { break };
            *lock(result) = Some(work(item));
        };
        scope(|scope| {
            for _ in 1..count {
                let thread = Builder::new().name("av2-tracer".into()).spawn_scoped(scope, run);
                if thread.is_err() {
                    // The threads that are there do all the work.
                    break;
                }
            }
            run();
        });
        let inside = |result: Mutex<_>| result.into_inner().unwrap_or_else(PoisonError::into_inner);
        results.into_iter().map(|result| inside(result).expect("all work is done")).collect()
    }
}

/// Something that one thread makes while others wait for parts of it.
#[derive(Default)]
pub(crate) struct Shared<T> {
    state: Mutex<SharedState<T>>,
    changed: Condvar,
}

#[derive(Default)]
struct SharedState<T> {
    value: T,
    has_failed: bool,
}

impl<T> Shared<T> {
    pub fn new(value: T) -> Self {
        let state = Mutex::new(SharedState { value, has_failed: false });
        Shared { state, changed: Condvar::new() }
    }

    /// Changes the value, and lets the others know.
    pub fn change(&self, change: impl FnOnce(&mut T)) {
        change(&mut lock(&self.state).value);
        self.changed.notify_all();
    }

    /// Waits until something can be found in the value.
    pub fn wait_for<R>(&self, mut find: impl FnMut(&mut T) -> Option<R>) -> R {
        let mut state = lock(&self.state);
        loop {
            if let Some(found) = find(&mut state.value) {
                return found;
            }
            assert!(!state.has_failed, "another thread has panicked");
            state = self.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Lets the others know that the value will never be complete.
    pub fn fail(&self) {
        lock(&self.state).has_failed = true;
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn results_are_in_order() {
        for count in [0, 1, 3, 100] {
            let results = Threads::new(count).in_parallel((0..50).collect(), |i: usize| i * i);
            assert!(results.into_iter().eq((0..50).map(|i| i * i)));
        }
    }

    /// Each piece of work needs parts of the one before. There are never more threads at work than
    /// allowed.
    #[test]
    fn rows_stay_behind_those_above() {
        for count in [1, 2, 3, 8] {
            let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let rows: Vec<Shared<usize>> = (0..7).map(|_| Shared::default()).collect();
            let work = |row: usize| {
                most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                for step in 1..=9 {
                    if let Some(above) = row.checked_sub(1).map(|above| &rows[above]) {
                        above.wait_for(|&mut above| (above >= (step + 1).min(9)).then_some(()));
                    }
                    std::thread::sleep(Duration::from_micros(100));
                    rows[row].change(|steps| *steps = step);
                }
                now.fetch_sub(1, Ordering::SeqCst);
                row
            };
            let results = Threads::new(count).in_parallel((0..rows.len()).collect(), work);
            assert_eq!(results, [0, 1, 2, 3, 4, 5, 6]);
            assert!((1..=count).contains(&most.load(Ordering::SeqCst)));
        }
    }

    /// If something panics, so do those that wait for it. Nobody waits forever.
    #[test]
    fn panics_are_passed_on() {
        for count in 1..4 {
            let part = |i: usize| assert!(i != 7);
            let result = catch_unwind(|| Threads::new(count).in_parallel((0..10).collect(), part));
            assert!(result.is_err());
        }
        let shared = Shared::new(0);
        scope(|scope| {
            let waiting = || shared.wait_for(|&mut value| (value > 1).then_some(value));
            let waiting = scope.spawn(move || catch_unwind(AssertUnwindSafe(waiting)));
            shared.change(|value| *value = 1);
            shared.fail();
            assert!(waiting.join().unwrap().is_err());
        });
        // What is already there can still be used.
        assert_eq!(shared.wait_for(|&mut value| (value > 0).then_some(value)), 1);
    }
}
