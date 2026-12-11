use std::time::Instant;

use super::algorithms::budget::Budget;
use super::generic::BriscolaAgent;
use crate::env::env::{BriscolaEnv, BriscolaObs, BriscolaResult};
use crate::env::player::BriscolaAction;
use crate::env::utils::env_from_obs;
use crate::utils::par::par_map;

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

/// Per-action statistics at the root, indexed by action index (hand slot).
#[derive(Clone, Debug)]
struct RootStats {
    n_actions: usize,
    total_visits: u32,
    visits: [u32; 3],
    wins: [f32; 3],
    margins: [f32; 3],
}

impl RootStats {
    fn new(n_actions: usize) -> Self {
        Self { n_actions, total_visits: 0, visits: [0; 3], wins: [0.0; 3], margins: [0.0; 3] }
    }

    fn update(&mut self, action: usize, win: f32, margin: f32) {
        self.total_visits += 1;
        self.visits[action] += 1;
        self.wins[action] += win;
        self.margins[action] += margin;
    }

    fn merge(mut self, other: Self) -> Self {
        debug_assert_eq!(self.n_actions, other.n_actions);
        self.total_visits += other.total_visits;
        for a in 0..self.n_actions {
            self.visits[a] += other.visits[a];
            self.wins[a] += other.wins[a];
            self.margins[a] += other.margins[a];
        }
        self
    }

    fn win_rate(&self, action: usize) -> f32 {
        if self.visits[action] == 0 { return f32::NEG_INFINITY; }
        self.wins[action] / self.visits[action] as f32
    }

    fn avg_margin(&self, action: usize) -> f32 {
        if self.visits[action] == 0 { return f32::NEG_INFINITY; }
        self.margins[action] / self.visits[action] as f32
    }

    /// UCB1 selection; untried actions are played first, in slot order.
    fn select_ucb(&self, c: f32) -> usize {
        if let Some(a) = (0..self.n_actions).find(|&a| self.visits[a] == 0) {
            return a;
        }
        let ln_n = (self.total_visits as f32).ln();
        (0..self.n_actions)
            .map(|a| (a, self.win_rate(a) + c * (ln_n / self.visits[a] as f32).sqrt()))
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap()
            .0
    }

    /// Highest win rate; among actions within `tolerance` of it, highest average
    /// point margin; remaining ties go to the most visited action.
    fn best_action(&self, tolerance: f32) -> BriscolaAction {
        let best_win = (0..self.n_actions)
            .map(|a| self.win_rate(a))
            .fold(f32::NEG_INFINITY, f32::max);
        let threshold = best_win - tolerance - 1e-6;
        let best = (0..self.n_actions)
            .filter(|&a| self.win_rate(a) >= threshold)
            .max_by(|&x, &y| {
                self.avg_margin(x)
                    .total_cmp(&self.avg_margin(y))
                    .then(self.visits[x].cmp(&self.visits[y]))
            })
            .unwrap();
        BriscolaAction::from_idx(best)
    }
}

fn search(obs: &BriscolaObs, budget: Budget, start: Instant, c: f32) -> RootStats {
    let root_player = obs.current_player_id;
    let n_actions = obs.player.hand.len();
    let mut stats = RootStats::new(n_actions);
    if n_actions <= 1 {
        return stats; // forced move, nothing to search
    }

    let mut clock = budget.start_at(start);
    while clock.tick() {
        let action = stats.select_ucb(c);
        let mut env = env_from_obs(obs);
        env.step(BriscolaAction::from_idx(action));
        rollout(&mut env);
        let (win, margin) = outcome(&env, root_player);
        stats.update(action, win, margin);
    }
    stats
}

fn parallel_search(obs: &BriscolaObs, budget: Budget, c: f32, threads: usize) -> RootStats {
    let n_actions = obs.player.hand.len();
    if n_actions <= 1 {
        return RootStats::new(n_actions);
    }
    let start = Instant::now(); // one deadline for every search
    par_map(threads, |t| search(obs, budget.split(t, threads), start, c))
        .into_iter()
        .fold(RootStats::new(n_actions), RootStats::merge)
}

/// Plays uniformly random moves until the game ends.
fn rollout(env: &mut BriscolaEnv) {
    while !env.done {
        env.step(random_action(env));
    }
}

/// (win reward, point margin) of a finished game from `player`'s perspective.
fn outcome(env: &BriscolaEnv, player: usize) -> (f32, f32) {
    let win = match (env.result, player) {
        (BriscolaResult::Draw, _) => 0.5,
        (BriscolaResult::P0Win, 0) | (BriscolaResult::P1Win, 1) => 1.0,
        (BriscolaResult::P0Win, _) | (BriscolaResult::P1Win, _) => 0.0,
        (BriscolaResult::InProgress, _) => panic!("Result requested before the simulation finished."),
    };
    let margin = (env.players[player].points - env.players[1 - player].points) as f32;
    (win, margin)
}

#[inline]
fn random_action(env: &BriscolaEnv) -> BriscolaAction {
    let n = env.players[env.current_player_id].hand.len();
    BriscolaAction::from_idx(crate::rng::random_range(0..n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats_with(entries: &[(u32, f32, f32)]) -> RootStats {
        let mut s = RootStats::new(entries.len());
        for (a, &(visits, wins, margins)) in entries.iter().enumerate() {
            s.visits[a] = visits;
            s.wins[a] = wins;
            s.margins[a] = margins;
            s.total_visits += visits;
        }
        s
    }

    #[test]
    fn ucb_tries_every_action_before_revisiting() {
        let mut s = RootStats::new(3);
        let mut seen = vec![];
        for _ in 0..3 {
            let a = s.select_ucb(std::f32::consts::SQRT_2);
            seen.push(a);
            s.update(a, 1.0, 10.0); // a "great" result must not stop exploration
        }
        seen.sort();
        assert_eq!(seen, vec![0, 1, 2]);
    }

    #[test]
    fn best_action_prefers_higher_win_rate_over_margin() {
        // action 0: 60% wins, small margin; action 1: 50% wins, huge margin
        let s = stats_with(&[(100, 60.0, 100.0), (100, 50.0, 5000.0)]);
        assert_eq!(s.best_action(0.0), BriscolaAction::Card0);
    }

    #[test]
    fn best_action_breaks_exact_ties_by_margin() {
        // both always win; action 2 wins by more
        let s = stats_with(&[(50, 50.0, 500.0), (50, 50.0, 900.0), (50, 50.0, 2000.0)]);
        assert_eq!(s.best_action(0.0), BriscolaAction::Card2);
    }

    #[test]
    fn tie_tolerance_lets_margin_decide_near_ties() {
        // 0.80 vs 0.79 win rate: margin decides only with a tolerance >= 0.01
        let s = stats_with(&[(100, 80.0, 100.0), (100, 79.0, 2000.0)]);
        assert_eq!(s.best_action(0.0), BriscolaAction::Card0);
        assert_eq!(s.best_action(0.02), BriscolaAction::Card1);
    }

    #[test]
    fn merge_sums_statistics() {
        let a = stats_with(&[(1, 1.0, 10.0), (2, 0.5, -4.0)]);
        let b = stats_with(&[(3, 2.0, 6.0), (4, 1.0, 8.0)]);
        let m = a.merge(b);
        assert_eq!(m.total_visits, 10);
        assert_eq!(m.visits[..2], [4, 6]);
        assert_eq!(m.wins[..2], [3.0, 1.5]);
        assert_eq!(m.margins[..2], [16.0, 4.0]);
    }

    #[test]
    fn search_spends_exact_budget_sequential_and_parallel() {
        let env = BriscolaEnv::new();
        let obs = env.get_obs();
        assert_eq!(search(&obs, Budget::Iterations(301), Instant::now(), 1.4).total_visits, 301);
        assert_eq!(parallel_search(&obs, Budget::Iterations(301), 1.4, 4).total_visits, 301);
    }

    #[test]
    fn agent_plays_full_games_with_threads() {
        let agent = MCTSAgent::new("t".into(), 64).with_threads(3);
        let mut env = BriscolaEnv::new();
        while !env.done {
            let a = agent.select_action(env.get_obs());
            assert!(env.get_legal_actions().contains(&a));
            env.step(a);
        }
        assert_eq!(env.players.iter().map(|p| p.points).sum::<i32>(), 120);
    }

    /// A time-limited agent answers within its limit (plus slack), also threaded.
    #[test]
    fn time_budget_bounds_thinking_time() {
        use std::time::{Duration, Instant};
        let obs = BriscolaEnv::new().get_obs();
        for threads in [1, 2] {
            let agent = MCTSAgent::new("t".into(), 1).with_budget(Budget::Time(Duration::from_millis(50))).with_threads(threads);
            let start = Instant::now();
            agent.select_action(obs.clone());
            let elapsed = start.elapsed();
            assert!(elapsed >= Duration::from_millis(50), "stopped early: {:?}", elapsed);
            // generous slack: debug builds and parallel test runs are slow
            assert!(elapsed < Duration::from_millis(1000), "overran: {:?}", elapsed);
        }
    }
}
