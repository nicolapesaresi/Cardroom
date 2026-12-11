//! Grades an agent's endgame play (last three tricks) against exact minimax.
//!   cargo run --release --example endgame_eval -- <agent> [n_endgames] [--csv] [--threads N] [--seed N]
use briscola::agents::utils::make_agent;
use briscola::utils::endgame::evaluate_n_endgames;
use briscola::utils::cli::{flag, init_seed, init_threads, positional};

const DEFAULT_N_ENDGAMES: usize = 500;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos = positional(&args);
    if pos.is_empty() {
        eprintln!("Usage: endgame_eval <agent> [n_endgames] [--csv] [--threads N]");
        eprintln!("Available agents: bot, random, mcts[:N|:Nms], ismcts[:N|:Nms], ismcts-bot[:N|:Nms]");
        std::process::exit(1);
    }
    init_threads(&args);
    init_seed(&args);
    let n_endgames = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_N_ENDGAMES);
    let agent = make_agent(pos[0]);
    evaluate_n_endgames(agent.as_ref(), n_endgames, flag(&args, "--csv"));
}
