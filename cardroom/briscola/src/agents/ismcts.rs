//! Single-observer Information Set MCTS (Cowling, Powley & Whitehouse 2012).
//!
//! One tree is grown over what the searching player can observe: a node is the
//! sequence of cards played since the root, and edges are keyed by card identity
//! (not hand slot). Every iteration samples a fresh determinization of the hidden
//! cards (opponent hand and deck order) and descends the tree using only the
//! cards available in that determinization ("subset-armed" bandit: UCB uses how
//! often a child was *available* instead of the parent's visit count).
//!
//! Card draws are not tree nodes: the determinization fixes them, so a node
//! merges information sets that differ only in the searcher's own draws. This
//! keeps the tree small but can mislead deeper choices.
//!
//! No minimax is used anywhere: the endgame is searched like the rest.

use std::time::Instant;


use super::algorithms::budget::Budget;
use super::bot::BotAgent;
use super::generic::BriscolaAgent;
use crate::env::cards::BriscolaCard;
use crate::env::env::{BriscolaEnv, BriscolaObs, BriscolaResult};
use crate::env::player::BriscolaAction;
use crate::env::utils::env_from_obs;
use crate::utils::par::par_map;

/// Move policy used to finish the game from a newly expanded node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rollout {
    /// Uniformly random cards.
    Random,
    /// `BotAgent`'s rules (without its minimax endgame).
    Bot,
}

pub struct ISMCTSAgent {
    name: String,
    budget: Budget,
    exploration_c: f64,
    margin_weight: f64,
    threads: usize,
    rollout: Rollout,
}

impl Default for ISMCTSAgent {
    fn default() -> Self {
        Self::new("ISMCTS".to_string(), Self::DEFAULT_BUDGET)
    }
}

impl ISMCTSAgent {
    pub const DEFAULT_BUDGET: Budget = Budget::Iterations(1000);

    pub fn new(name: String, budget: Budget) -> Self {
        Self { name, budget, exploration_c: 0.7, margin_weight: 0.05, threads: 1, rollout: Rollout::Random }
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

    fn params(&self) -> Params {
        Params { c: self.exploration_c, margin_weight: self.margin_weight, rollout: self.rollout, seat_draws: false }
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
        let stats = parallel_search(&obs, self.budget, self.threads, self.params());
        match best_card(&stats) {
            Some(card) => slot_of(hand, card),
            None => BriscolaAction::Card0, // no iteration fitted in the budget
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Params {
    pub c: f64,
    pub margin_weight: f64,
    pub rollout: Rollout,
    /// Step with `step_with_seat_draws` (cheaters with a known deck order).
    pub seat_draws: bool,
}

/// Statistics of a root move (a card of the searcher's hand).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CardStats {
    pub card: u8,
    pub visits: u32,
    pub wins: f64,
    pub margins: f64,
}

impl CardStats {
    fn mean_win(&self) -> f64 { self.wins / self.visits.max(1) as f64 }
    fn mean_margin(&self) -> f64 { self.margins / self.visits.max(1) as f64 }
}

const ROOT: usize = 0;
const NO_CARD: u8 = u8::MAX;

#[derive(Clone, Debug)]
pub(crate) struct Node {
    /// Card played to reach this node (`NO_CARD` at the root).
    pub card: u8,
    /// Player who played `card`; statistics are from their point of view.
    pub mover: usize,
    pub children: Vec<usize>,
    pub visits: u32,
    /// Iterations in which this node's card was playable at its parent.
    pub avail: u32,
    /// Sum of win/draw/loss rewards (1 / 0.5 / 0) for `mover`.
    pub wins: f64,
    /// Sum of final point margins for `mover`.
    pub margins: f64,
}

impl Node {
    fn new(card: u8, mover: usize) -> Self {
        Self { card, mover, children: vec![], visits: 0, avail: 0, wins: 0.0, margins: 0.0 }
    }

    fn value(&self, margin_weight: f64) -> f64 {
        let n = self.visits as f64;
        self.wins / n + margin_weight * self.margins / (n * 120.0)
    }
}

pub(crate) struct Tree {
    pub nodes: Vec<Node>,
}

impl Tree {
    fn new(root_player: usize) -> Self {
        // the root "mover" is whoever moved before the searcher: unused for selection
        Self { nodes: vec![Node::new(NO_CARD, 1 - root_player)] }
    }

    /// One ISMCTS iteration on a fresh determinization of `obs`.
    fn iterate(&mut self, obs: &BriscolaObs, p: Params) {
        self.iterate_on(env_from_obs(obs), p);
    }

    /// One iteration on the given determinization.
    fn iterate_on(&mut self, mut env: BriscolaEnv, p: Params) {
        let mut path = vec![ROOT];
        let mut node = ROOT;

        // selection + expansion
        while !env.done {
            let mover = env.current_player_id;
            let hand: Vec<u8> = env.players[mover].hand.iter().map(BriscolaCard::id).collect();

            let mut best: Option<(usize, f64)> = None;
            for i in 0..self.nodes[node].children.len() {
                let child = self.nodes[node].children[i];
                if !hand.contains(&self.nodes[child].card) {
                    continue;
                }
                let ch = &mut self.nodes[child];
                ch.avail += 1;
                let ucb = ch.value(p.margin_weight)
                    + p.c * ((ch.avail as f64).ln() / ch.visits as f64).sqrt();
                if best.is_none_or(|(_, b)| ucb > b) {
                    best = Some((child, ucb));
                }
            }

            let untried: Vec<u8> = hand
                .iter()
                .copied()
                .filter(|&c| !self.nodes[node].children.iter().any(|&ch| self.nodes[ch].card == c))
                .collect();

            if let Some(&card) = crate::rng::choose(&untried) {
                let mut child = Node::new(card, mover);
                child.avail = 1;
                self.nodes.push(child);
                let id = self.nodes.len() - 1;
                self.nodes[node].children.push(id);
                let a = slot_of(&env.players[mover].hand, card);
                step(&mut env, a, p);
                path.push(id);
                break;
            }

            let (child, _) = best.expect("a non-terminal node has an available move");
            let a = slot_of(&env.players[mover].hand, self.nodes[child].card);
            step(&mut env, a, p);
            path.push(child);
            node = child;
        }

        rollout(&mut env, p);

        // backpropagation, each node from its mover's point of view
        for id in path {
            let n = &mut self.nodes[id];
            let (win, margin) = outcome(&env, n.mover);
            n.visits += 1;
            n.wins += win;
            n.margins += margin;
        }
    }

    fn root_stats(&self) -> Vec<CardStats> {
        self.nodes[ROOT]
            .children
            .iter()
            .map(|&c| {
                let n = &self.nodes[c];
                CardStats { card: n.card, visits: n.visits, wins: n.wins, margins: n.margins }
            })
            .collect()
    }
}

/// Grows one tree for `obs` within `budget`.
pub(crate) fn search(obs: &BriscolaObs, budget: Budget, start: Instant, p: Params) -> Tree {
    let mut tree = Tree::new(obs.current_player_id);
    let mut clock = budget.start_at(start);
    while clock.tick() {
        tree.iterate(obs, p);
    }
    tree
}

/// Root parallelization: `threads` independent trees, root statistics merged per card.
pub(crate) fn parallel_search(obs: &BriscolaObs, budget: Budget, threads: usize, p: Params) -> Vec<CardStats> {
    let start = Instant::now(); // one deadline for every tree
    let per_tree = par_map(threads, |t| search(obs, budget.split(t, threads), start, p).root_stats());
    let mut merged: Vec<CardStats> = vec![];
    for stats in per_tree.into_iter().flatten() {
        match merged.iter_mut().find(|m| m.card == stats.card) {
            Some(m) => {
                m.visits += stats.visits;
                m.wins += stats.wins;
                m.margins += stats.margins;
            }
            None => merged.push(stats),
        }
    }
    merged
}

/// What a cheating searcher sees beyond its own observation (evaluation reference only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reveal {
    /// The opponent's hand; the order of the unseen deck stays random.
    Hand,
    /// Everything: opponent's hand and deck order (perfect-information search).
    All,
}

/// Cheating ISMCTS: same search, but determinizations come from the true state, so the
/// hidden cards it is shown are always right. Upper reference for what knowing the
/// opponent's hand (`Hand`) or the whole deal (`All`) is worth. Never a training agent.
#[derive(Clone, Debug)]
pub struct CheatAgent {
    pub reveal: Reveal,
    pub budget: Budget,
    pub exploration_c: f64,
    pub margin_weight: f64,
}

impl CheatAgent {
    pub fn new(reveal: Reveal, budget: Budget) -> Self {
        Self { reveal, budget, exploration_c: 0.7, margin_weight: 0.05 }
    }

    /// The move for the player to act in the true state `env`.
    pub fn select(&self, env: &BriscolaEnv) -> BriscolaAction {
        let hand = &env.players[env.current_player_id].hand;
        if hand.len() <= 1 {
            return BriscolaAction::Card0;
        }
        // simulate the draw rule of the real game: in evaluation games (`step_with_seat_draws`)
        // each seat draws a fixed deck position, which a known deck order must respect
        let p = Params { c: self.exploration_c, margin_weight: self.margin_weight, rollout: Rollout::Random, seat_draws: true };
        let mut tree = Tree::new(env.current_player_id);
        let mut clock = self.budget.start_at(Instant::now());
        while clock.tick() {
            let mut d = env.clone();
            if self.reveal == Reveal::Hand && d.dealer.deck.len() > 1 {
                crate::rng::shuffle(&mut d.dealer.deck[1..]); // deck[0], the face-up trump, is drawn last
            }
            tree.iterate_on(d, p);
        }
        match best_card(&tree.root_stats()) {
            Some(card) => slot_of(hand, card),
            None => BriscolaAction::Card0,
        }
    }
}

/// Most visited card; ties broken by mean reward, then mean margin.
fn best_card(stats: &[CardStats]) -> Option<u8> {
    stats
        .iter()
        .max_by(|a, b| {
            a.visits
                .cmp(&b.visits)
                .then(a.mean_win().total_cmp(&b.mean_win()))
                .then(a.mean_margin().total_cmp(&b.mean_margin()))
        })
        .map(|s| s.card)
}

/// Hand slot holding the card with identity `card`.
fn slot_of(hand: &[BriscolaCard], card: u8) -> BriscolaAction {
    let idx = hand.iter().position(|c| c.id() == card).expect("card not in hand");
    BriscolaAction::from_idx(idx)
}

fn step(env: &mut BriscolaEnv, action: BriscolaAction, p: Params) {
    if p.seat_draws { env.step_with_seat_draws(action) } else { env.step(action) }
}

fn rollout(env: &mut BriscolaEnv, p: Params) {
    while !env.done {
        let action = match p.rollout {
            Rollout::Random => {
                let n = env.players[env.current_player_id].hand.len();
                BriscolaAction::from_idx(crate::rng::random_range(0..n))
            }
            Rollout::Bot => BotAgent::rule_action(env),
        };
        step(env, action, p);
    }
}

/// (win/draw/loss reward, point margin) of a finished game for `player`.
fn outcome(env: &BriscolaEnv, player: usize) -> (f64, f64) {
    let win = match env.result.winner_idx() {
        None if env.result == BriscolaResult::Draw => 0.5,
        Some(w) if w == player => 1.0,
        Some(_) => 0.0,
        None => panic!("result requested before the game finished"),
    };
    let margin = (env.players[player].points - env.players[1 - player].points) as f64;
    (win, margin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::env::BriscolaEnv;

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

    fn params() -> Params {
        ISMCTSAgent::default().params()
    }

    #[test]
    fn search_spends_exact_budget_sequential_and_parallel() {
        let obs = BriscolaEnv::new().get_obs();
        let tree = search(&obs, Budget::Iterations(301), Instant::now(), params());
        assert_eq!(tree.nodes[ROOT].visits, 301);
        assert_eq!(tree.root_stats().iter().map(|s| s.visits).sum::<u32>(), 301);

        let merged = parallel_search(&obs, Budget::Iterations(301), 4, params());
        assert_eq!(merged.iter().map(|s| s.visits).sum::<u32>(), 301);
        assert!(merged.len() <= 3, "one entry per root card");
    }

    #[test]
    fn every_node_was_available_at_least_as_often_as_visited() {
        let mut env = BriscolaEnv::new();
        for _ in 0..7 {
            env.step(BriscolaAction::Card0); // mid-game, both players' hands partly unknown
        }
        let tree = search(&env.get_obs(), Budget::Iterations(2000), Instant::now(), params());
        assert!(tree.nodes.len() > 50, "tree grows below the root");
        for n in &tree.nodes[1..] {
            assert!(n.avail >= n.visits, "avail {} < visits {}", n.avail, n.visits);
        }
        // children of opponent nodes are only playable in some determinizations
        assert!(tree.nodes[1..].iter().any(|n| n.avail > n.visits));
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
    fn empty_budget_still_returns_a_legal_move() {
        let env = BriscolaEnv::new();
        let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(0));
        assert!(env.get_legal_actions().contains(&agent.select_action(env.get_obs())));
    }
}
