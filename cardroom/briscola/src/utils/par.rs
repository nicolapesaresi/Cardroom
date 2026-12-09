//! `par_map`: maps `0..n` in parallel with rayon when the `parallel` feature is
//! on, sequentially otherwise (e.g. for targets without threads). Results keep
//! index order.

#[cfg(feature = "parallel")]
pub fn par_map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    use rayon::prelude::*;
    (0..n).into_par_iter().map(f).collect()
}

#[cfg(not(feature = "parallel"))]
pub fn par_map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    (0..n).map(f).collect()
}
