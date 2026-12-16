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
//! With a belief model (`with_belief`), determinizations sample the opponent's hand from
//! the model's beliefs at the root (`agents::belief`) instead of uniformly.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use super::algorithms::budget::Budget;
use super::belief::{BeliefModel, HandSampler};
use super::bot::BotAgent;
use super::infoset::{InfoModel, OppView, Pass, draw, mask};
use super::generic::BriscolaAgent;
use crate::env::cards::BriscolaCard;
use crate::env::encoding::encode;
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

    /// Opponent modelling (`agents::infoset`): hand-keyed opponent nodes and/or two-sided
    /// iterations (the opponent's view of our hand from the belief model, if any).
    pub fn with_info(mut self, info: InfoModel) -> Self {
        self.info = info;
        self
    }

    fn params(&self) -> Params {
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
        let stats = parallel_search_with(&obs, self.budget, self.threads, self.params(), sampler.as_ref(), self.belief.as_ref());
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
    /// How the opponent's information is modelled (`agents::infoset`).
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
    iterations: usize,
}

impl Tree {
    fn new(root_player: usize) -> Self {
        // the root "mover" is whoever moved before the searcher: unused for selection
        Self { nodes: vec![Node::new(NO_CARD, 1 - root_player)], root_player, keyed: HashMap::new(), iterations: 0 }
    }

    /// One ISMCTS iteration on a fresh determinization of `obs` (uniform, or from `sampler`).
    fn iterate(&mut self, obs: &BriscolaObs, p: Params, sampler: Option<&HandSampler>, view: &mut OppView<'_>) {
        let env = match sampler {
            Some(s) => s.determinize(obs),
            None => env_from_obs(obs),
        };
        self.iterate_with(env, p, Some(view));
    }

    /// One iteration on the given determinization (no re-deal: a "theirs" pass then keeps
    /// the given hands).
    fn iterate_on(&mut self, env: BriscolaEnv, p: Params) {
        self.iterate_with(env, p, None);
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

    fn iterate_with(&mut self, mut env: BriscolaEnv, p: Params, mut view: Option<&mut OppView<'_>>) {
        let pass = Pass::of(p.info, self.iterations);
        self.iterations += 1;
        let root = self.root_player;
        let mut path: Vec<Step> = vec![(ROOT, None)];
        let mut node = ROOT;
        let mut redealt = pass != Pass::Theirs;

        // selection + expansion
        while !env.done {
            let mover = env.current_player_id;
            let hand_of = |env: &BriscolaEnv| -> Vec<u8> { env.players[mover].hand.iter().map(BriscolaCard::id).collect() };
            if !redealt && mover != root {
                if let Some(v) = view.as_deref_mut() {
                    env = v.redeal(&env, node, mask(hand_of(&env)));
                }
                redealt = true;
            }
            let hand = hand_of(&env);
            let key = (p.info.keyed && mover != root).then(|| mask(hand.iter().copied()));

            let card = if pass.learns(mover, root) {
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
                best.expect("a non-terminal node has an available move").0
            } else {
                // not learning: play the current average strategy (keyed: this hand's visits
                // plus the shared visit distribution as KEYED_PRIOR pseudo-visits)
                let shared: Vec<f64> = hand.iter().map(|&c| self.stats(node, c, None).visits as f64).collect();
                let visits: Vec<f64> = match key {
                    None => shared,
                    Some(_) => {
                        let total: f64 = shared.iter().sum();
                        hand.iter()
                            .zip(&shared)
                            .map(|(&c, &sh)| {
                                let own = self.stats(node, c, key).visits as f64;
                                own + if total > 0.0 { KEYED_PRIOR * sh / total } else { 0.0 }
                            })
                            .collect()
                    }
                };
                let smooth = if p.info.sharp && visits.iter().sum::<f64>() > 0.0 { 0.0 } else { 1.0 };
                let w: Vec<f64> = visits.iter().map(|v| v + smooth).collect();
                hand[draw(&w)]
            };
            let child = self.child(node, card, mover);
            let a = slot_of(&env.players[mover].hand, card);
            step(&mut env, a, p);
            path.push((child, key.map(|m| (node, m))));
            node = child;
        }

        rollout(&mut env, p);

        // backpropagation, each move from its mover's point of view, learners only; a keyed
        // move updates both its hand's statistics and the shared ones
        for (id, keyed) in path {
            let mover = self.nodes[id].mover;
            if id != ROOT && !pass.learns(mover, root) {
                continue;
            }
            let (win, margin) = outcome(&env, mover);
            let mut add = |s: &mut Stats| {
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

    fn root_stats(&self) -> Vec<CardStats> {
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
    search_with(obs, budget, start, p, None, &mut OppView::new(None, 0.0))
}

fn search_with(
    obs: &BriscolaObs,
    budget: Budget,
    start: Instant,
    p: Params,
    sampler: Option<&HandSampler>,
    view: &mut OppView<'_>,
) -> Tree {
    let mut tree = Tree::new(obs.current_player_id);
    let mut clock = budget.start_at(start);
    while clock.tick() {
        tree.iterate(obs, p, sampler, view);
    }
    tree
}

/// The hand sampler for one move: the model's beliefs for the root observation.
pub fn root_sampler(obs: &BriscolaObs, model: &dyn BeliefModel, eps: f64) -> HandSampler {
    let probs = model.beliefs(&encode(obs)).pop().expect("one observation in, one belief out");
    HandSampler::new(obs, &probs, eps)
}

/// Root parallelization: `threads` independent trees, root statistics merged per card.
#[cfg(test)]
pub(crate) fn parallel_search(obs: &BriscolaObs, budget: Budget, threads: usize, p: Params) -> Vec<CardStats> {
    parallel_search_with(obs, budget, threads, p, None, None)
}

/// `belief`: the model and uniform weight for root sampling and, in two-sided search, for
/// the opponent's view of our hand.
fn parallel_search_with(
    obs: &BriscolaObs,
    budget: Budget,
    threads: usize,
    p: Params,
    sampler: Option<&HandSampler>,
    belief: Option<&(Arc<dyn BeliefModel>, f64)>,
) -> Vec<CardStats> {
    let start = Instant::now(); // one deadline for every tree
    let per_tree = par_map(threads, |t| {
        let mut view = OppView::new(belief.map(|(m, _)| m.as_ref()), belief.map_or(0.0, |&(_, e)| e));
        search_with(obs, budget.split(t, threads), start, p, sampler, &mut view).root_stats()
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
        let p = Params { c: self.exploration_c, margin_weight: self.margin_weight, rollout: Rollout::Random, seat_draws: true, info: InfoModel::default() };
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

    fn modes() -> [InfoModel; 3] {
        [
            InfoModel { keyed: true, ..Default::default() },
            InfoModel { two_sided: true, ..Default::default() },
            InfoModel { keyed: true, two_sided: true, sharp: true },
        ]
    }

    #[test]
    fn opponent_models_play_full_games_legally() {
        for info in modes() {
            for threads in [1, 2] {
                let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(64)).with_threads(threads).with_info(info);
                let mut env = BriscolaEnv::new();
                while !env.done {
                    let a = agent.select_action(env.get_obs());
                    assert!(env.get_legal_actions().contains(&a));
                    env.step(a);
                }
            }
        }
    }

    /// Two-sided: our moves learn only in "ours" iterations, the opponent's only in
    /// "theirs" ones; keyed opponent statistics replace the shared ones.
    #[test]
    fn each_side_learns_only_in_its_own_iterations() {
        let mut env = BriscolaEnv::new();
        for _ in 0..6 {
            env.step(BriscolaAction::Card0);
        }
        let obs = env.get_obs();
        let me = obs.current_player_id;
        for info in modes() {
            let p = Params { info, ..params() };
            let tree = search(&obs, Budget::Iterations(1001), Instant::now(), p);
            let ours: u32 = tree.root_stats().iter().map(|s| s.visits).sum();
            assert_eq!(ours, if info.two_sided { 501 } else { 1001 }, "{:?}", info);
            let opp_shared: u32 = tree.nodes.iter().filter(|n| n.mover != me && n.card != NO_CARD).map(|n| n.s.visits).sum();
            let opp_keyed: u32 = tree.keyed.values().map(|s| s.visits).sum();
            if info.keyed {
                // every keyed visit is also a shared one (the shared statistics are the prior)
                assert_eq!(opp_shared, opp_keyed, "keyed and shared opponent visits agree");
                assert!(opp_keyed > 0);
            }
            assert!(tree.keyed.keys().all(|&(_, m, c)| m & (1 << c) != 0), "a keyed move is a card of the keyed hand");
        }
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
        let p = Params { info: InfoModel { keyed: true, ..Default::default() }, ..params() };
        let keyed = crate::rng::scoped(1, || search(&obs, Budget::Iterations(5000), Instant::now(), p));
        assert!(depth(&keyed) + 1 >= depth(&plain), "keyed depth {} vs plain {}", depth(&keyed), depth(&plain));
    }

    /// With the deck empty nothing is hidden: the honest variants must still find
    /// result-optimal endgame moves.
    #[test]
    fn opponent_models_keep_endgame_moves_result_optimal() {
        use crate::agents::algorithms::minimax::action_values;
        for info in modes() {
            let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(4000)).with_info(info);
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
                assert_eq!(chosen_value.signum(), best, "{:?}: values {:?}, chose {:?}", info, values, chosen);
                checked += 1;
            }
        }
    }

    #[test]
    fn empty_budget_still_returns_a_legal_move() {
        let env = BriscolaEnv::new();
        let agent = ISMCTSAgent::new("t".into(), Budget::Iterations(0));
        assert!(env.get_legal_actions().contains(&agent.select_action(env.get_obs())));
    }
}
