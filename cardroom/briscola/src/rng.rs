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

/// A generator a task keeps between turns (e.g. one per interleaved game), so the
/// task's random stream does not depend on what else runs on the thread.
pub type Stream = SmallRng;

pub fn stream(seed: u64) -> Stream {
    SmallRng::seed_from_u64(seed)
}

/// Runs `f` with `stream` as this thread's generator (its state advances), then
/// restores the thread's own generator.
pub fn using<R>(stream: &mut Stream, f: impl FnOnce() -> R) -> R {
    RNG.with(|r| std::mem::swap(&mut *r.borrow_mut(), stream));
    let out = f();
    RNG.with(|r| std::mem::swap(&mut *r.borrow_mut(), stream));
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

/// Uniform in [0, 1).
pub fn unit_f64() -> f64 {
    (next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Standard normal (Box–Muller).
pub fn normal() -> f64 {
    let u1 = 1.0 - unit_f64(); // (0, 1]
    let u2 = unit_f64();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Gamma(shape, 1) (Marsaglia–Tsang; shape < 1 via the U^(1/shape) boost).
pub fn gamma(shape: f64) -> f64 {
    assert!(shape > 0.0, "gamma shape must be positive");
    if shape < 1.0 {
        return gamma(shape + 1.0) * unit_f64().max(f64::MIN_POSITIVE).powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal();
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = unit_f64();
        if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

/// Symmetric Dirichlet(alpha) sample of dimension `n`.
pub fn dirichlet(alpha: f64, n: usize) -> Vec<f64> {
    let g: Vec<f64> = (0..n).map(|_| gamma(alpha)).collect();
    let s: f64 = g.iter().sum();
    g.into_iter().map(|x| x / s).collect()
}

/// Index drawn with probability proportional to `weights` (all ≥ 0, not all 0).
pub fn weighted_index(weights: &[f64]) -> usize {
    let total: f64 = weights.iter().sum();
    let mut x = unit_f64() * total;
    for (i, &w) in weights.iter().enumerate() {
        if x < w {
            return i;
        }
        x -= w;
    }
    weights.iter().rposition(|&w| w > 0.0).expect("some positive weight")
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
    #[test]
    fn distributions_have_the_right_moments() {
        super::scoped(7, || {
            let n = 40_000;
            let g: Vec<f64> = (0..n).map(|_| super::gamma(0.5)).collect();
            let mean = g.iter().sum::<f64>() / n as f64;
            assert!((mean - 0.5).abs() < 0.02, "gamma(0.5) mean {}", mean);
            let g: Vec<f64> = (0..n).map(|_| super::gamma(3.0)).collect();
            assert!((g.iter().sum::<f64>() / n as f64 - 3.0).abs() < 0.05);
            let d = super::dirichlet(1.0, 3);
            assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12 && d.iter().all(|&x| x > 0.0));
            let mut counts = [0usize; 3];
            for _ in 0..n {
                counts[super::weighted_index(&[1.0, 0.0, 3.0])] += 1;
            }
            assert_eq!(counts[1], 0);
            assert!((counts[2] as f64 / n as f64 - 0.75).abs() < 0.02);
        });
    }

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
