use super::bot::BotAgent;
use super::generic::BriscolaAgent;
use super::mcts::MCTSAgent;
use super::random::RandomAgent;
use crate::agents::human::HumanAgent;

/// Builds an agent from its CLI name. `mcts:N` builds MCTS with N simulations.
pub fn make_agent(name: &str) -> Box<dyn BriscolaAgent> {
    if let Some(sims) = name.strip_prefix("mcts:") {
        match sims.parse::<usize>() {
            Ok(n) => return Box::new(MCTSAgent::new(format!("MCTS{}", n), n)),
            Err(_) => {
                eprintln!("Invalid simulation count in '{}'", name);
                std::process::exit(1);
            }
        }
    }
    match name {
        "human" => Box::new(HumanAgent::default()),
        "bot" => Box::new(BotAgent::default()),
        "random" => Box::new(RandomAgent::default()),
        "mcts" => Box::new(MCTSAgent::default()),
        _ => {
            eprintln!("Unknown agent '{}'. Available: human, bot, random, mcts, mcts:<simulations>", name);
            std::process::exit(1);
        }
    }
}
