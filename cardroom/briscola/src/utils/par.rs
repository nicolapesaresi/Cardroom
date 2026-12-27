//! `par_map`: maps `0..n` in parallel with rayon when the `parallel` feature is
//! on, sequentially otherwise (e.g. for targets without threads). Results keep
//! index order.
//!
//! Each task runs with its own RNG seed, drawn from the caller's generator before
//! the tasks start (see `crate::rng`): a seeded caller gets the same results
//! whatever the thread count or scheduling.

use crate::rng;

pub fn par_map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    let seeds: Vec<u64> = (0..n).map(|_| rng::next_u64()).collect();
    let task = |i: usize| rng::scoped(seeds[i], || f(i));
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..n).into_par_iter().map(task).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).map(task).collect()
    }
}

/// Threads `par_map` spreads over (1 without the `parallel` feature).
pub fn current_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

/// Runs `f(index, item)` on every item, in parallel like `par_map` (one seed per task).
pub fn par_for_each_mut<T: Send>(items: &mut [T], f: impl Fn(usize, &mut T) + Sync + Send) {
    let seeds: Vec<u64> = (0..items.len()).map(|_| rng::next_u64()).collect();
    let task = |(i, item): (usize, &mut T)| rng::scoped(seeds[i], || f(i, item));
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        items.par_iter_mut().enumerate().for_each(task);
    }
    #[cfg(not(feature = "parallel"))]
    {
        items.iter_mut().enumerate().for_each(task);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_caller_gets_identical_parallel_results() {
        let run = || {
            rng::scoped(5, || par_map(64, |i| (i, rng::next_u64(), rng::random_range(0..1000))))
        };
        assert_eq!(run(), run());
    }
}
