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
//!
//! With a hand sampler (`agents::belief`), determinizations sample the opponent's hand
//! from a belief model's beliefs at the root instead of uniformly.
//!
//! The agents built on this search are `agents::ismcts` and `agents::cheat`.

use std::collections::HashMap;
use std::time::Instant;

use super::budget::Budget;
use super::infoset::{InfoModel, mask};
use crate::agents::belief::HandSampler;
use crate::agents::bot::BotAgent;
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

#[derive(Clone, Copy)]
pub(crate) struct Params {
    pub c: f64,
    pub margin_weight: f64,
    pub rollout: Rollout,
    /// Step with `step_with_seat_draws` (cheaters with a known deck order).
    pub seat_draws: bool,
    /// How the opponent's information is modelled (`algorithms::infoset`).
    pub info: InfoModel,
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

/// Bandit statistics of one move, from its mover's point of view.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub visits: u32,
    /// Iterations in which the move was playable (and its mover was choosing by UCB).
    pub avail: u32,
    /// Sum of win/draw/loss rewards (1 / 0.5 / 0) for the mover.
    pub wins: f64,
    /// Sum of final point margins for the mover.
    pub margins: f64,
}

impl Stats {
    fn value(&self, margin_weight: f64) -> f64 {
        let n = self.visits as f64;
        self.wins / n + margin_weight * self.margins / (n * 120.0)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    /// Card played to reach this node (`NO_CARD` at the root).
    pub card: u8,
    /// Player who played `card`; statistics are from their point of view.
    pub mover: usize,
    pub children: Vec<usize>,
    pub s: Stats,
}

impl Node {
    fn new(card: u8, mover: usize) -> Self {
        Self { card, mover, children: vec![], s: Stats::default() }
    }
}

/// Weight (pseudo-visits, at most) of the shared statistics in a keyed opponent decision:
/// a hand seen for the first time plays like the shared node, its own results take over
/// as they accumulate.
const KEYED_PRIOR: f64 = 10.0;

/// UCB of a keyed opponent move: its hand's statistics plus the shared ones scaled down to
/// at most `KEYED_PRIOR` visits.
fn blended_ucb(k: Stats, shared: Stats, p: Params) -> f64 {
    let w = (shared.visits as f64).min(KEYED_PRIOR);
    let scale = w / shared.visits as f64; // shared.visits > 0 here
    let n = k.visits as f64 + w;
    let value = (k.wins + scale * shared.wins) / n + p.margin_weight * (k.margins + scale * shared.margins) / (n * 120.0);
    let avail = (k.avail as f64 + w).max(n);
    value + p.c * (avail.ln() / n).sqrt()
}

/// One step of an iteration's path: the node reached and, for an opponent move keyed by
/// its hand, (parent, hand mask) of the keyed statistics.
type Step = (usize, Option<(usize, u64)>);

pub(crate) struct Tree {
    pub nodes: Vec<Node>,
    root_player: usize,
    /// Opponent move statistics per (parent node, opponent hand mask, card) (`info.keyed`).
    keyed: HashMap<(usize, u64, u8), Stats>,
}

impl Tree {
    pub(crate) fn new(root_player: usize) -> Self {
        // the root "mover" is whoever moved before the searcher: unused for selection
        Self { nodes: vec![Node::new(NO_CARD, 1 - root_player)], root_player, keyed: HashMap::new() }
    }

    /// One ISMCTS iteration on a fresh determinization of `obs` (uniform, or from `sampler`).
    fn iterate(&mut self, obs: &BriscolaObs, p: Params, sampler: Option<&HandSampler>) {
        let env = match sampler {
            Some(s) => s.determinize(obs),
            None => env_from_obs(obs),
        };
        self.iterate_on(env, p);
    }

    fn child(&mut self, node: usize, card: u8, mover: usize) -> usize {
        if let Some(&c) = self.nodes[node].children.iter().find(|&&c| self.nodes[c].card == card) {
            return c;
        }
        self.nodes.push(Node::new(card, mover));
        let id = self.nodes.len() - 1;
        self.nodes[node].children.push(id);
        id
    }

    /// Statistics of the move from `node` with `card`; keyed by the mover's hand if `key`.
    fn stats(&self, node: usize, card: u8, key: Option<u64>) -> Stats {
        match key {
            Some(m) => self.keyed.get(&(node, m, card)).copied().unwrap_or_default(),
            None => self.nodes[node]
                .children
                .iter()
                .find(|&&c| self.nodes[c].card == card)
                .map_or(Stats::default(), |&c| self.nodes[c].s),
        }
    }

    fn stats_mut(&mut self, parent: usize, child: usize, key: Option<u64>) -> &mut Stats {
        match key {
            Some(m) => {
                let card = self.nodes[child].card;
                self.keyed.entry((parent, m, card)).or_default()
            }
            None => &mut self.nodes[child].s,
        }
    }

    /// One iteration on the given determinization.
    pub(crate) fn iterate_on(&mut self, mut env: BriscolaEnv, p: Params) {
        let root = self.root_player;
        let mut path: Vec<Step> = vec![(ROOT, None)];
        let mut node = ROOT;

        // selection + expansion
        while !env.done {
            let mover = env.current_player_id;
            let hand: Vec<u8> = env.players[mover].hand.iter().map(BriscolaCard::id).collect();
            let key = (p.info.keyed && mover != root).then(|| mask(hand.iter().copied()));

            let mut best: Option<(u8, f64)> = None;
            let mut untried = vec![];
            for &card in &hand {
                // novelty is public: a move never tried from this node by any hand
                if self.stats(node, card, None).visits == 0 {
                    untried.push(card);
                    continue;
                }
                let child = self.child(node, card, mover);
                self.nodes[child].s.avail += 1;
                let shared = self.nodes[child].s;
                let ucb = match key {
                    None => shared.value(p.margin_weight) + p.c * ((shared.avail as f64).ln() / shared.visits as f64).sqrt(),
                    Some(_) => {
                        let k = self.stats_mut(node, child, key);
                        k.avail += 1;
                        blended_ucb(*k, shared, p)
                    }
                };
                if best.is_none_or(|(_, b)| ucb > b) {
                    best = Some((card, ucb));
                }
            }
            if let Some(&card) = crate::rng::choose(&untried) {
                let child = self.child(node, card, mover);
                self.nodes[child].s.avail += 1;
                if key.is_some() {
                    self.stats_mut(node, child, key).avail += 1;
                }
                let a = slot_of(&env.players[mover].hand, card);
                step(&mut env, a, p);
                path.push((child, key.map(|m| (node, m))));
                break; // expansion: finish with a rollout
            }
            let card = best.expect("a non-terminal node has an available move").0;
            let child = self.child(node, card, mover);
            let a = slot_of(&env.players[mover].hand, card);
            step(&mut env, a, p);
            path.push((child, key.map(|m| (node, m))));
            node = child;
        }

        rollout(&mut env, p);

        // backpropagation, each move from its mover's point of view; a keyed move updates
        // both its hand's statistics and the shared ones
        for (id, keyed) in path {
            let mover = self.nodes[id].mover;
            let (win, margin) = outcome(&env, mover);
            let add = |s: &mut Stats| {
                s.visits += 1;
                s.wins += win;
                s.margins += margin;
            };
            add(&mut self.nodes[id].s);
            if let Some((parent, m)) = keyed {
                add(self.stats_mut(parent, id, Some(m)));
            }
        }
    }

    pub(crate) fn root_stats(&self) -> Vec<CardStats> {
        self.nodes[ROOT]
            .children
            .iter()
            .map(|&c| {
                let n = &self.nodes[c];
                CardStats { card: n.card, visits: n.s.visits, wins: n.s.wins, margins: n.s.margins }
            })
            .filter(|s| s.visits > 0)
            .collect()
    }
}

/// Grows one tree for `obs` within `budget`.
#[cfg(test)]
pub(crate) fn search(obs: &BriscolaObs, budget: Budget, start: Instant, p: Params) -> Tree {
    search_with(obs, budget, start, p, None)
}

fn search_with(
    obs: &BriscolaObs,
    budget: Budget,
    start: Instant,
    p: Params,
    sampler: Option<&HandSampler>,
) -> Tree {
    let mut tree = Tree::new(obs.current_player_id);
    let mut clock = budget.start_at(start);
    while clock.tick() {
        tree.iterate(obs, p, sampler);
    }
    tree
}

/// Root parallelization: `threads` independent trees, root statistics merged per card.
#[cfg(test)]
pub(crate) fn parallel_search(obs: &BriscolaObs, budget: Budget, threads: usize, p: Params) -> Vec<CardStats> {
    parallel_search_with(obs, budget, threads, p, None)
}

pub(crate) fn parallel_search_with(
    obs: &BriscolaObs,
    budget: Budget,
    threads: usize,
    p: Params,
    sampler: Option<&HandSampler>,
) -> Vec<CardStats> {
    let start = Instant::now(); // one deadline for every tree
    let per_tree = par_map(threads, |t| {
        search_with(obs, budget.split(t, threads), start, p, sampler).root_stats()
    });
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

/// Most visited card; ties broken by mean reward, then mean margin.
pub(crate) fn best_card(stats: &[CardStats]) -> Option<u8> {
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
pub(crate) fn slot_of(hand: &[BriscolaCard], card: u8) -> BriscolaAction {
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

    /// The ISMCTS agent's default parameters.
    fn params() -> Params {
        Params { c: 0.7, margin_weight: 0.05, rollout: Rollout::Random, seat_draws: false, info: InfoModel::default() }
    }

    #[test]
    fn search_spends_exact_budget_sequential_and_parallel() {
        let obs = BriscolaEnv::new().get_obs();
        let tree = search(&obs, Budget::Iterations(301), Instant::now(), params());
        assert_eq!(tree.nodes[ROOT].s.visits, 301);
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
            assert!(n.s.avail >= n.s.visits, "avail {} < visits {}", n.s.avail, n.s.visits);
        }
        // children of opponent nodes are only playable in some determinizations
        assert!(tree.nodes[1..].iter().any(|n| n.s.avail > n.s.visits));
    }

    const KEYED: InfoModel = InfoModel { keyed: true };

    /// Every iteration learns for both sides; every keyed opponent visit is also a shared
    /// one (the shared statistics are the prior).
    #[test]
    fn keyed_statistics_mirror_the_shared_ones() {
        let mut env = BriscolaEnv::new();
        for _ in 0..6 {
            env.step(BriscolaAction::Card0);
        }
        let obs = env.get_obs();
        let me = obs.current_player_id;
        let p = Params { info: KEYED, ..params() };
        let tree = search(&obs, Budget::Iterations(1001), Instant::now(), p);
        let ours: u32 = tree.root_stats().iter().map(|s| s.visits).sum();
        assert_eq!(ours, 1001);
        let opp_shared: u32 = tree.nodes.iter().filter(|n| n.mover != me && n.card != NO_CARD).map(|n| n.s.visits).sum();
        let opp_keyed: u32 = tree.keyed.values().map(|s| s.visits).sum();
        assert_eq!(opp_shared, opp_keyed, "keyed and shared opponent visits agree");
        assert!(opp_keyed > 0);
        assert!(tree.keyed.keys().all(|&(_, m, c)| m & (1 << c) != 0), "a keyed move is a card of the keyed hand");
    }

    /// Keyed opponents start each new hand from the shared statistics, so iterations
    /// still reach deep: a keyed tree is about as large as an unkeyed one (each iteration
    /// adds one node), not cut off at the opponent's first decision.
    #[test]
    fn keyed_search_still_grows_deep() {
        let obs = BriscolaEnv::new().get_obs();
        let depth = |t: &Tree| {
            let mut d = vec![0usize; t.nodes.len()];
            for i in 0..t.nodes.len() {
                for &c in &t.nodes[i].children {
                    d[c] = d[i] + 1;
                }
            }
            t.nodes.iter().zip(&d).filter(|(n, _)| n.s.visits > 0).map(|(_, &x)| x).max().unwrap_or(0)
        };
        let plain = crate::rng::scoped(1, || search(&obs, Budget::Iterations(5000), Instant::now(), params()));
        let p = Params { info: KEYED, ..params() };
        let keyed = crate::rng::scoped(1, || search(&obs, Budget::Iterations(5000), Instant::now(), p));
        assert!(depth(&keyed) + 1 >= depth(&plain), "keyed depth {} vs plain {}", depth(&keyed), depth(&plain));
    }

}
