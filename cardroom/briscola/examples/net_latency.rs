//! Single-thread latency of the Rust network inference, one observation per call (as
//! in the search) and in small batches.
//!   cargo run --release --features onnx --example net_latency -- model.onnx [model2.onnx ...]
use std::hint::black_box;
use std::time::Instant;

use briscola::env::encoding::{OBS_SIZE, encode};
use briscola::env::env::BriscolaEnv;
use briscola::nn::Evaluator;
use briscola::nn::onnx::OnnxEvaluator;
use briscola::rng;

fn main() {
    rng::seed(0);
    let mut obs = vec![];
    for _ in 0..64 {
        let mut env = BriscolaEnv::new();
        for _ in 0..rng::random_range(0..30) {
            let l = env.get_legal_actions();
            env.step(l[rng::random_range(0..l.len())]);
        }
        obs.extend(encode(&env.get_obs()));
    }
    println!("model,batch,us_per_call,us_per_sample");
    for path in std::env::args().skip(1) {
        let ev = OnnxEvaluator::load(&path).expect("model");
        for batch in [1usize, 8, 32] {
            let calls = 20_000 / batch;
            let x = &obs[..batch * OBS_SIZE];
            for _ in 0..200 {
                black_box(ev.evaluate_batch(x));
            }
            let t = Instant::now();
            for _ in 0..calls {
                black_box(ev.evaluate_batch(black_box(x)));
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / calls as f64;
            println!("{},{},{:.1},{:.1}", path.rsplit('/').next().unwrap(), batch, us, us / batch as f64);
        }
    }
}
