//! The random number source for the whole crate: one fast RNG per thread,
//! seeded from system entropy unless a seed is given.
//!
//! Reproducible parallel runs: every independent task (a benchmark round, a game
//! move, a search tree) runs inside `scoped(seed, ...)` with a seed derived from
//! the run's base seed by `derive`. Which thread runs a task then does not matter,
//! and the thread's own stream is restored afterwards.

use std::cell::RefCell;
use std::ops::Range;

use rand::rngs::SmallRng;
use rand::seq::{IndexedRandom, SliceRandom};
use rand::{Rng, RngExt, SeedableRng};

thread_local! {
    static RNG: RefCell<SmallRng> = RefCell::new(SmallRng::from_rng(&mut rand::rng()));
}

/// Reseeds this thread's generator.
pub fn seed(seed: u64) {
    RNG.with(|r| *r.borrow_mut() = SmallRng::seed_from_u64(seed));
}

/// Runs `f` with this thread's generator seeded by `seed`, then restores the
/// previous generator state.
pub fn scoped<R>(seed: u64, f: impl FnOnce() -> R) -> R {
    let prev = RNG.with(|r| std::mem::replace(&mut *r.borrow_mut(), SmallRng::seed_from_u64(seed)));
    let out = f();
    RNG.with(|r| *r.borrow_mut() = prev);
    out
}

/// Runs `f` with this thread's generator.
pub fn with<T>(f: impl FnOnce(&mut SmallRng) -> T) -> T {
    RNG.with(|r| f(&mut r.borrow_mut()))
}

pub fn next_u64() -> u64 {
    with(|r| r.next_u64())
}

pub fn random_range(range: Range<usize>) -> usize {
    with(|r| r.random_range(range))
}

pub fn shuffle<T>(items: &mut [T]) {
    with(|r| items.shuffle(r))
}

pub fn choose<T>(items: &[T]) -> Option<&T> {
    with(|r| items.choose(r))
}

/// A seed for a sub-task, mixed from a base seed and the task's coordinates
/// (e.g. round, game, move) with SplitMix64 steps.
pub fn derive(base: u64, parts: &[u64]) -> u64 {
    parts.iter().fold(splitmix(base), |acc, &p| splitmix(acc ^ splitmix(p.wrapping_add(0x9E37_79B9_7F4A_7C15))))
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_is_reproducible_and_restores_the_thread_stream() {
        seed(7);
        let expected_after = {
            let _ = next_u64();
            next_u64()
        };
        seed(7);
        let _ = next_u64();
        let a = scoped(42, || (next_u64(), random_range(0..1000)));
        let b = scoped(42, || (next_u64(), random_range(0..1000)));
        assert_eq!(a, b);
        assert_eq!(next_u64(), expected_after, "outer stream untouched by scoped calls");
    }

    #[test]
    fn derived_seeds_differ_per_coordinate() {
        let seeds = [derive(1, &[0]), derive(1, &[1]), derive(2, &[0]), derive(1, &[0, 0]), derive(1, &[])];
        for i in 0..seeds.len() {
            for j in i + 1..seeds.len() {
                assert_ne!(seeds[i], seeds[j]);
            }
        }
        assert_eq!(derive(1, &[3, 4]), derive(1, &[3, 4]));
    }
}
