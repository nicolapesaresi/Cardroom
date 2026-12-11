//! Paired-deal benchmark between two agents.
//!   cargo run --release --example benchmark -- <agent0> <agent1> [n_rounds] [--csv] [--threads N] [--seed N]
use briscola::agents::utils::make_agent;
use briscola::utils::benchmark::benchmark_n_games;
use briscola::utils::cli::{flag, init_seed, init_threads, positional};

const DEFAULT_N_ROUNDS: usize = 100;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos = positional(&args);
    if pos.len() < 2 {
        eprintln!("Usage: benchmark <agent0> <agent1> [n_rounds] [--csv] [--threads N] [--seed N]");
        eprintln!("Available agents: bot, random, mcts[:N|:Nms], ismcts[:N|:Nms], ismcts-bot[:N|:Nms]");
        std::process::exit(1);
    }
    init_threads(&args);
    init_seed(&args);
    let n_rounds = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_N_ROUNDS);
    let agents = vec![make_agent(pos[0]), make_agent(pos[1])];
    benchmark_n_games(agents, n_rounds, flag(&args, "--csv"));
}
