use std::time::Instant;

use super::BriscolaAgent;
use super::algorithms::budget::Budget;
use super::algorithms::mcts::{parallel_search, search};
use crate::env::env::BriscolaObs;
use crate::env::player::BriscolaAction;

/// Flat Monte Carlo search with UCB1 at the root (determinized).
///
/// Every iteration samples a fresh determinization of the hidden cards from the
/// observation, picks a root action with UCB1 and finishes the game with a
/// uniformly random playout.
///
/// The reward is the game result only (win = 1, draw = 0.5, loss = 0). The final
/// point margin is tracked as a secondary statistic and used solely to break ties
/// between actions whose win rates are within `tie_tolerance`.
///
/// With `threads > 1` the simulation budget is split across independent root
/// searches run in parallel (root parallelization) and their statistics merged.
/// A time budget applies to every search; without the `parallel` feature the
/// searches run one after the other.
pub struct MCTSAgent {
    name: String,
    budget: Budget,
    exploration_c: f32,
    tie_tolerance: f32,
    threads: usize,
}

impl Default for MCTSAgent {
    fn default() -> Self {
        Self::new("MCTS".to_string(), Self::DEFAULT_SIMULATIONS)
    }
}

impl MCTSAgent {
    pub const DEFAULT_SIMULATIONS: usize = 500;

    pub fn new(name: String, simulations: usize) -> Self {
        Self {
            name,
            budget: Budget::Iterations(simulations),
            exploration_c: std::f32::consts::SQRT_2,
            tie_tolerance: 0.0,
            threads: 1,
        }
    }

    /// UCB1 exploration constant (rewards are in [0, 1]).
    pub fn with_exploration(mut self, c: f32) -> Self {
        self.exploration_c = c;
        self
    }

    /// Win-rate difference under which two actions count as tied and the
    /// average point margin decides.
    pub fn with_tie_tolerance(mut self, tolerance: f32) -> Self {
        self.tie_tolerance = tolerance;
        self
    }

    /// Replaces the simulation count, e.g. with a time limit.
    pub fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Number of parallel root searches the simulation budget is split into.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }
}

impl BriscolaAgent for MCTSAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        let stats = if self.threads <= 1 {
            search(&obs, self.budget, Instant::now(), self.exploration_c)
        } else {
            parallel_search(&obs, self.budget, self.exploration_c, self.threads)
        };
        stats.best_action(self.tie_tolerance)
    }
}
