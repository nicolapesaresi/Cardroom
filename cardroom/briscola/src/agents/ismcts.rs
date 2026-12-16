//! ISMCTS agent: single-observer Information Set MCTS (`algorithms::ismcts`), optionally
//! with belief-weighted determinization (`belief`) and keyed opponent statistics
//! (`algorithms::infoset`).

use std::sync::Arc;

use super::BriscolaAgent;
use super::algorithms::budget::Budget;
use super::algorithms::infoset::InfoModel;
use super::algorithms::ismcts::{Params, best_card, parallel_search_with, slot_of};
use super::belief::{BeliefModel, root_sampler};
use crate::env::env::BriscolaObs;
use crate::env::player::BriscolaAction;

pub use super::algorithms::ismcts::Rollout;

pub struct ISMCTSAgent {
    name: String,
    budget: Budget,
    exploration_c: f64,
    margin_weight: f64,
    threads: usize,
    rollout: Rollout,
    /// Opponent-hand beliefs and the weight of the uniform hand mixed in.
    belief: Option<(Arc<dyn BeliefModel>, f64)>,
    info: InfoModel,
}

impl Default for ISMCTSAgent {
    fn default() -> Self {
        Self::new("ISMCTS".to_string(), Self::DEFAULT_BUDGET)
    }
}

impl ISMCTSAgent {
    pub const DEFAULT_BUDGET: Budget = Budget::Iterations(1000);

    pub fn new(name: String, budget: Budget) -> Self {
        Self { name, budget, exploration_c: 0.7, margin_weight: 0.05, threads: 1, rollout: Rollout::Random, belief: None, info: InfoModel::default() }
    }

    /// UCB exploration constant (rewards are roughly in [0, 1]).
    pub fn with_exploration(mut self, c: f64) -> Self {
        self.exploration_c = c;
        self
    }

    /// Weight of the point margin (scaled to [-1, 1]) added to the win/draw/loss reward.
    pub fn with_margin_weight(mut self, w: f64) -> Self {
        self.margin_weight = w;
        self
    }

    /// Number of independent trees searched in parallel (root parallelization).
    /// Without the `parallel` feature they run one after the other.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    pub fn with_rollout(mut self, rollout: Rollout) -> Self {
        self.rollout = rollout;
        self
    }

    /// Belief-weighted determinization: opponent hands sampled from `model`'s beliefs at
    /// the root, mixed with the uniform hand with probability `eps`.
    pub fn with_belief(mut self, model: Arc<dyn BeliefModel>, eps: f64) -> Self {
        self.belief = Some((model, eps));
        self
    }

    /// Opponent modelling (`algorithms::infoset`): hand-keyed opponent nodes.
    pub fn with_info(mut self, info: InfoModel) -> Self {
        self.info = info;
        self
    }

    pub(crate) fn params(&self) -> Params {
        Params { c: self.exploration_c, margin_weight: self.margin_weight, rollout: self.rollout, seat_draws: false, info: self.info }
    }
}

impl BriscolaAgent for ISMCTSAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        let hand = &obs.player.hand;
        if hand.len() <= 1 {
            return BriscolaAction::Card0;
        }
        let sampler = self.belief.as_ref().map(|(m, eps)| root_sampler(&obs, m.as_ref(), *eps));
        let stats = parallel_search_with(&obs, self.budget, self.threads, self.params(), sampler.as_ref());
        match best_card(&stats) {
            Some(card) => slot_of(hand, card),
            None => BriscolaAction::Card0, // no iteration fitted in the budget
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::env::BriscolaEnv;

    const KEYED: InfoModel = InfoModel { keyed: true };

    #[test]
    fn agent_plays_full_games_legally_sequential_and_threaded() {
        for threads in [1, 3] {
            let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(64)).with_threads(threads);
            let mut env = BriscolaEnv::new();
            while !env.done {
                let a = agent.select_action(env.get_obs());
                assert!(env.get_legal_actions().contains(&a));
                env.step(a);
            }
            assert_eq!(env.players.iter().map(|p| p.points).sum::<i32>(), 120);
        }
    }

    /// With the deck empty the game is perfect information: the searched move
    /// must reach the best achievable result (win/draw/loss) under minimax.
    /// Catches perspective errors at opponent nodes and card-to-slot mistakes.
    #[test]
    fn endgame_moves_are_result_optimal() {
        use crate::agents::algorithms::minimax::action_values;
        let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(3000));
        let mut checked = 0;
        while checked < 30 {
            let mut env = BriscolaEnv::new();
            while !env.dealer.deck.is_empty() {
                env.step(BriscolaAction::Card0);
            }
            // decide at a random point of the last three tricks
            for _ in 0..crate::rng::random_range(0..4) {
                env.step(BriscolaAction::Card0);
            }
            let values = action_values(&env);
            let best = values.iter().map(|&(_, v)| v.signum()).max().unwrap();
            let worst = values.iter().map(|&(_, v)| v.signum()).min().unwrap();
            if best == worst {
                continue; // every move reaches the same result: not informative
            }
            let chosen = agent.select_action(env.get_obs());
            let chosen_value = values.iter().find(|&&(a, _)| a == chosen).unwrap().1;
            assert_eq!(chosen_value.signum(), best, "values {:?}, chose {:?}", values, chosen);
            checked += 1;
        }
    }

    /// A time-limited agent answers within its limit (plus slack), also threaded.
    #[test]
    fn time_budget_bounds_thinking_time() {
        use std::time::{Duration, Instant};
        let obs = BriscolaEnv::new().get_obs();
        for threads in [1, 2] {
            let agent = ISMCTSAgent::new("t".into(), Budget::Time(Duration::from_millis(50))).with_threads(threads);
            let start = Instant::now();
            agent.select_action(obs.clone());
            let elapsed = start.elapsed();
            assert!(elapsed >= Duration::from_millis(50), "stopped early: {:?}", elapsed);
            // generous slack: debug builds and parallel test runs are slow
            assert!(elapsed < Duration::from_millis(1000), "overran: {:?}", elapsed);
        }
    }

    #[test]
    fn keyed_plays_full_games_legally() {
        for threads in [1, 2] {
            let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(64)).with_threads(threads).with_info(KEYED);
            let mut env = BriscolaEnv::new();
            while !env.done {
                let a = agent.select_action(env.get_obs());
                assert!(env.get_legal_actions().contains(&a));
                env.step(a);
            }
        }
    }

    /// With the deck empty nothing is hidden: keyed search must still find result-optimal
    /// endgame moves.
    #[test]
    fn keyed_keeps_endgame_moves_result_optimal() {
        use crate::agents::algorithms::minimax::action_values;
        let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(4000)).with_info(KEYED);
        let mut checked = 0;
        while checked < 15 {
            let mut env = BriscolaEnv::new();
            while !env.dealer.deck.is_empty() {
                env.step(BriscolaAction::Card0);
            }
            for _ in 0..crate::rng::random_range(0..4) {
                env.step(BriscolaAction::Card0);
            }
            let values = action_values(&env);
            let best = values.iter().map(|&(_, v)| v.signum()).max().unwrap();
            let worst = values.iter().map(|&(_, v)| v.signum()).min().unwrap();
            if best == worst {
                continue;
            }
            let chosen = agent.select_action(env.get_obs());
            let chosen_value = values.iter().find(|&&(a, _)| a == chosen).unwrap().1;
            assert_eq!(chosen_value.signum(), best, "values {:?}, chose {:?}", values, chosen);
            checked += 1;
        }
    }

    #[test]
    fn empty_budget_still_returns_a_legal_move() {
        let env = BriscolaEnv::new();
        let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(0));
        assert!(env.get_legal_actions().contains(&agent.select_action(env.get_obs())));
    }
}
