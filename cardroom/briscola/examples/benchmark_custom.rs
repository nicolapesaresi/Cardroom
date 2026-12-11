// Edit the agents vec below to choose which agents play, then run with:
//   cargo run --release --example benchmark_custom -- [n_rounds] [--threads N] [--seed N]
#![allow(unused_imports)]

use briscola::agents::bot::BotAgent;
use briscola::agents::generic::BriscolaAgent;
use briscola::agents::human::HumanAgent;
use briscola::agents::mcts::MCTSAgent;
use briscola::agents::random::RandomAgent;
use briscola::utils::benchmark::benchmark_n_games;
use briscola::utils::cli::{init_seed, init_threads, positional};

const DEFAULT_N_ROUNDS: usize = 100;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    init_threads(&args);
    init_seed(&args);
    let n_rounds: usize = positional(&args).first().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_N_ROUNDS);

    let agents: Vec<Box<dyn BriscolaAgent>> = vec![
        // MCTS options: .with_exploration(c), .with_tie_tolerance(t), .with_threads(n)
        Box::new(MCTSAgent::new("mcts500".to_string(), 500)),
        Box::new(MCTSAgent::new("mcts5k".to_string(), 5000)),
        // Box::new(BotAgent::default()),
        // Box::new(RandomAgent::default()),
        // Box::new(HumanAgent::default()),
    ];

    benchmark_n_games(agents, n_rounds, false);
}
