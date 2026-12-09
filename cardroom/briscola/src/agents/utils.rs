use super::algorithms::budget::Budget;
use super::bot::BotAgent;
use super::generic::BriscolaAgent;
use super::ismcts::{ISMCTSAgent, Rollout};
use super::mcts::MCTSAgent;
use super::random::RandomAgent;
use crate::agents::human::HumanAgent;

const AVAILABLE: &str = "human, bot, random, mcts[:<N|Nms>], ismcts[:<N|Nms>], ismcts-bot[:<N|Nms>]";

/// Builds an agent from its CLI name. `mcts:N` / `ismcts:N` set N iterations,
/// `mcts:Nms` / `ismcts:Nms` a time limit of N milliseconds per move.
/// `ismcts-bot` is ISMCTS with Bot-rule playouts instead of random ones.
pub fn make_agent(name: &str) -> Box<dyn BriscolaAgent> {
    if let Some((kind @ ("mcts" | "ismcts" | "ismcts-bot"), spec)) = name.split_once(':') {
        let Some(budget) = Budget::parse(spec) else {
            eprintln!("Invalid budget in '{}': use N (iterations) or Nms (milliseconds), N > 0", name);
            std::process::exit(1);
        };
        return match kind {
            "mcts" => Box::new(MCTSAgent::new(format!("MCTS{}", budget.label()), 0).with_budget(budget)),
            "ismcts" => Box::new(ISMCTSAgent::new(format!("ISMCTS{}", budget.label()), budget)),
            _ => Box::new(
                ISMCTSAgent::new(format!("ISMCTSBot{}", budget.label()), budget).with_rollout(Rollout::Bot),
            ),
        };
    }
    match name {
        "human" => Box::new(HumanAgent::default()),
        "bot" => Box::new(BotAgent::default()),
        "random" => Box::new(RandomAgent::default()),
        "mcts" => Box::new(MCTSAgent::default()),
        "ismcts" => Box::new(ISMCTSAgent::default()),
        "ismcts-bot" => Box::new(ISMCTSAgent::default().with_rollout(Rollout::Bot)),
        _ => {
            eprintln!("Unknown agent '{}'. Available: {}", name, AVAILABLE);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case("mcts", "MCTS")]
    #[case("mcts:300", "MCTS300")]
    #[case("mcts:200ms", "MCTS200ms")]
    #[case("ismcts", "ISMCTS")]
    #[case("ismcts:300", "ISMCTS300")]
    #[case("ismcts:200ms", "ISMCTS200ms")]
    #[case("ismcts-bot:300", "ISMCTSBot300")]
    fn cli_names_build_the_right_agent(#[case] spec: &str, #[case] name: &str) {
        assert_eq!(make_agent(spec).name(), name);
    }
}
