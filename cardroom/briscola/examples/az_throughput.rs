//! AZ-ISMCTS search speed: simulations per second per thread and in total, by number of
//! concurrent searches (one per thread, as in self-play), over fixed positions.
//! Then batched self-play (leaves batched across games): simulations/s and games/s by
//! batch size, on all threads.
//!   cargo run --release --features onnx --example az_throughput -- model.onnx [sims]
use std::time::Instant;

use briscola::agents::algorithms::budget::Budget;
use briscola::agents::algorithms::az::{AzParams, search};
use briscola::env::env::BriscolaEnv;
use briscola::nn::Evaluator;
use briscola::nn::onnx::OnnxEvaluator;
use briscola::rng;
use briscola::utils::az_games::{AzConfig, self_play};
use briscola::utils::par::par_map;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.first().expect("usage: az_throughput model.onnx [sims]");
    let sims: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(400);
    rng::seed(0);
    let ev = OnnxEvaluator::load(model).expect("model");
    let positions: Vec<BriscolaEnv> = (0..36)
        .map(|k| {
            let mut env = BriscolaEnv::new();
            for _ in 0..(k % 3) * 15 {
                let l = env.get_legal_actions();
                env.step(l[rng::random_range(0..l.len())]);
            }
            env
        })
        .collect();
    let max = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("threads,sims_per_s_total,sims_per_s_per_thread,us_per_sim");
    for threads in [1usize, 2, 4, 6, 8, 12, 16, 18].into_iter().filter(|&t| t <= max) {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let evr: &dyn Evaluator = &ev;
        let n_searches = threads * 4;
        let t = Instant::now();
        pool.install(|| {
            par_map(n_searches, |i| {
                search(&positions[i % positions.len()].get_obs(), evr, Budget::Iterations(sims), &AzParams::default()).simulations
            })
        });
        let total = (n_searches * sims) as f64 / t.elapsed().as_secs_f64();
        println!("{},{:.0},{:.0},{:.1}", threads, total, total / threads as f64, 1e6 * threads as f64 / total);
    }

    println!("\nself-play: batch,games,sims_per_s,games_per_s,seconds");
    for batch in [1usize, 8, 16, 32, 64] {
        let cfg = AzConfig { full_sims: sims, fast_sims: sims, ..AzConfig::self_play() };
        let n_games = max * batch.max(2);
        let t = Instant::now();
        let (_, games) = self_play(&ev, n_games, &cfg, batch, 1);
        let dt = t.elapsed().as_secs_f64();
        let total_sims: u64 = games.iter().map(|g| g.simulations).sum();
        println!("{},{},{:.0},{:.2},{:.1}", batch, n_games, total_sims as f64 / dt, n_games as f64 / dt, dt);
    }
}
