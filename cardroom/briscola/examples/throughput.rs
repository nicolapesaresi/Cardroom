//! ISMCTS search speed: iterations per second per move, by thread count and game
//! phase. Run on an otherwise idle machine.
//!   cargo run --release --example throughput -- [iterations] [--seed N]
use std::time::Instant;

use briscola::agents::algorithms::budget::Budget;
use briscola::agents::generic::BriscolaAgent;
use briscola::agents::ismcts::ISMCTSAgent;
use briscola::env::env::BriscolaEnv;
use briscola::rng;
use briscola::utils::cli::{init_seed, positional};

const POSITIONS_PER_PHASE: usize = 10;
const PHASES: [(&str, usize); 3] = [("early", 0), ("mid", 16), ("late", 30)]; // plies played

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    init_seed(&args);
    let iterations: usize = positional(&args).first().and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let threads: Vec<usize> = [1, 2, 4, 8, 12, 16, 18, 24, 32].into_iter().filter(|&t| t <= max_threads).collect();

    // fixed positions, reused for every thread count
    let positions: Vec<(&str, BriscolaEnv)> = PHASES
        .iter()
        .flat_map(|&(name, plies)| {
            (0..POSITIONS_PER_PHASE).map(move |_| {
                let mut env = BriscolaEnv::new();
                for _ in 0..plies {
                    let legal = env.get_legal_actions();
                    env.step(legal[rng::random_range(0..legal.len())]);
                }
                (name, env)
            })
        })
        .collect();

    println!("threads,phase,iterations_per_s,ms_per_{}_iterations", iterations);
    for &t in &threads {
        let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(iterations)).with_threads(t);
        for &(phase, _) in &PHASES {
            let mut secs = 0.0;
            for (_, env) in positions.iter().filter(|(p, _)| *p == phase) {
                let start = Instant::now();
                agent.select_action(env.get_obs());
                secs += start.elapsed().as_secs_f64();
            }
            let per_move = secs / POSITIONS_PER_PHASE as f64;
            println!("{},{},{:.0},{:.1}", t, phase, iterations as f64 / per_move, per_move * 1000.0);
        }
    }
}
