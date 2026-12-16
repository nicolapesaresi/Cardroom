//! AZ-ISMCTS: single-observer information-set MCTS guided by a policy/value network,
//! AlphaZero style. No rollouts.
//!
//! Each simulation samples a uniform determinization of the hidden cards, then walks the
//! shared tree. Leaves are scored by the network from the observation of the player to
//! move *in that determinization* (so opponent nodes see the opponent's own hand),
//! value = P(win) − P(loss) + margin_weight · margin. Selection is PUCT with
//! availability counts:
//!
//!   Q + c_puct · P · sqrt(n_avail) / (1 + n)
//!
//! Q of an unvisited child is the parent's value from the mover's view (FPU = parent).
//! P is the average of the priors the network gave that card at this node, renormalised
//! over the cards available in the current determinization. A node is evaluated when
//! first reached (that evaluation is the leaf value) and, for its priors only, on its
//! next visits up to `prior_evals` times (averaging over sampled hands; 1 = priors from
//! the first sample only). Tree keys are canonical card ids (trump = suit 0), the same
//! ids the network and the policy targets use.
//!
//! With a hand sampler (`Search::with_sampler`, `AzAgent::with_belief`) determinizations
//! draw the opponent's hand from root beliefs (`agents::belief`) instead of uniformly.

use std::collections::HashMap;
use std::sync::Arc;

use super::algorithms::budget::Budget;
use super::belief::{BeliefModel, HandSampler};
use super::generic::BriscolaAgent;
use super::infoset::{InfoModel, OppView, Pass, draw, mask};
use crate::env::encoding::{N_CARDS, action_for, canonical_id, encode, legal_mask};
use crate::env::env::{BriscolaEnv, BriscolaObs};
use crate::env::player::BriscolaAction;
use crate::env::utils::env_from_obs;
use crate::nn::Evaluator;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AzParams {
    pub c_puct: f32,
    pub margin_weight: f32,
    /// Evaluations per node used for its priors (≥ 1).
    pub prior_evals: u32,
    /// Root Dirichlet noise: concentration and mixing weight (0 = no noise).
    pub dirichlet_alpha: f32,
    pub dirichlet_eps: f32,
    /// Opponent modelling (`agents::infoset`).
    pub info: InfoModel,
}

impl Default for AzParams {
    fn default() -> Self {
        Self { c_puct: 1.25, margin_weight: 0.05, prior_evals: 1, dirichlet_alpha: 1.0, dirichlet_eps: 0.0, info: InfoModel::default() }
    }
}

const ROOT: usize = 0;
const NO_CARD: u8 = u8::MAX;

struct Node {
    card: u8,
    /// Player who played `card` to reach this node; values are from their point of view.
    mover: usize,
    children: Vec<usize>,
    visits: u32,
    avail: u32,
    value_sum: f32,
    /// Sum and count of the priors given to `card` by the parent's evaluations.
    prior_sum: f32,
    prior_n: u32,
    /// Times this node was evaluated by the network with its priors applied (unkeyed).
    evals: u32,
    /// Times this public node was evaluated at all (any hand key, with or without priors):
    /// a simulation ends at a node only the first time (leaf expansion).
    seen: u32,
}

impl Node {
    fn new(card: u8, mover: usize) -> Self {
        Self { card, mover, children: vec![], visits: 0, avail: 0, value_sum: 0.0, prior_sum: 0.0, prior_n: 0, evals: 0, seen: 0 }
    }

    fn q(&self) -> f32 {
        self.value_sum / self.visits.max(1) as f32
    }
}

/// Root statistics of one search.
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Visits per canonical card id (zero for cards not in hand).
    pub visits: [u32; N_CARDS],
    /// Mean value per card from the searcher's point of view (0 where unvisited).
    pub q: [f32; N_CARDS],
    /// Network policy at the root (legal cards), before noise.
    pub prior: [f32; N_CARDS],
    /// Network value of the root observation (searcher's view).
    pub net_value: f32,
    /// Search value of the root (visit-weighted mean, searcher's view).
    pub root_value: f32,
    pub simulations: usize,
}

impl SearchResult {
    /// Most visited card; ties broken by Q, then by prior.
    pub fn best(&self) -> u8 {
        (0..N_CARDS)
            .filter(|&i| self.prior[i] > 0.0 || self.visits[i] > 0)
            .max_by(|&a, &b| {
                self.visits[a]
                    .cmp(&self.visits[b])
                    .then(self.q[a].total_cmp(&self.q[b]))
                    .then(self.prior[a].total_cmp(&self.prior[b]))
            })
            .expect("a legal card") as u8
    }

    /// Visit distribution (the policy target); the prior if nothing was visited.
    pub fn policy(&self) -> [f32; N_CARDS] {
        let total: u32 = self.visits.iter().sum();
        let mut p = [0.0; N_CARDS];
        if total == 0 {
            return self.prior;
        }
        for (pi, &v) in p.iter_mut().zip(&self.visits) {
            *pi = v as f32 / total as f32;
        }
        p
    }

    /// Card drawn with probability ∝ visits^(1/temperature) (temperature 0 = `best`).
    pub fn sample(&self, temperature: f32) -> u8 {
        if temperature <= 0.0 {
            return self.best();
        }
        let pol = self.policy();
        let w: Vec<f64> = pol.iter().map(|&p| (p as f64).powf(1.0 / temperature as f64)).collect();
        crate::rng::weighted_index(&w) as u8
    }
}

struct Tree {
    nodes: Vec<Node>,
    root_player: usize,
    root_net: Option<crate::nn::Eval>,
    noise: [f32; N_CARDS],
    /// Opponent move statistics per (parent node, opponent hand mask, card) and evaluations
    /// per (node, opponent hand mask) (`info.keyed`): only the statistic fields are used.
    keyed: HashMap<(usize, u64, u8), Node>,
    keyed_evals: HashMap<(usize, u64), u32>,
}

/// Key of the decision at a node: the mover's hand mask (canonical ids) for a keyed
/// opponent, `None` otherwise.
type Key = Option<u64>;

impl Tree {
    fn new(root_player: usize) -> Self {
        Self {
            nodes: vec![Node::new(NO_CARD, 1 - root_player)],
            root_player,
            root_net: None,
            noise: [0.0; N_CARDS],
            keyed: HashMap::new(),
            keyed_evals: HashMap::new(),
        }
    }

    /// The decision key for the player to move in `env`.
    fn key(&self, env: &BriscolaEnv, p: &AzParams) -> Key {
        let mover = env.current_player_id;
        if !p.info.keyed || mover == self.root_player {
            return None;
        }
        let trump = env.dealer.briscola;
        Some(mask(env.players[mover].hand.iter().map(|c| canonical_id(c, trump))))
    }

    fn evals(&self, node: usize, key: Key) -> u32 {
        match key {
            Some(m) => self.keyed_evals.get(&(node, m)).copied().unwrap_or(0),
            None => self.nodes[node].evals,
        }
    }

    /// Statistics of the move `card` from `node` (keyed: per the mover's hand).
    fn edge(&mut self, node: usize, card: u8, mover: usize, key: Key) -> &mut Node {
        let c = self.child(node, card, mover);
        match key {
            Some(m) => self.keyed.entry((node, m, card)).or_insert_with(|| Node::new(card, mover)),
            None => &mut self.nodes[c],
        }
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

    /// Applies a network evaluation of `node` (from the mover's observation in `env`):
    /// adds the priors to its children and returns the value from the mover's view.
    fn apply(&mut self, node: usize, env: &BriscolaEnv, eval: &crate::nn::Eval, p: &AzParams) -> f32 {
        let obs = env.get_obs();
        let legal = legal_mask(&obs);
        let prior = eval.policy(&legal);
        let mover = env.current_player_id;
        let key = self.key(env, p);
        for card in (0..N_CARDS).filter(|&i| legal[i]) {
            let e = self.edge(node, card as u8, mover, key);
            e.prior_sum += prior[card];
            e.prior_n += 1;
        }
        match key {
            Some(m) => *self.keyed_evals.entry((node, m)).or_insert(0) += 1,
            None => self.nodes[node].evals += 1,
        }
        self.nodes[node].seen += 1;
        if node == ROOT && self.root_net.is_none() {
            self.root_net = Some(eval.clone());
            if p.dirichlet_eps > 0.0 {
                let cards: Vec<usize> = (0..N_CARDS).filter(|&i| legal[i]).collect();
                let d = crate::rng::dirichlet(p.dirichlet_alpha as f64, cards.len());
                for (k, &card) in cards.iter().enumerate() {
                    self.noise[card] = d[k] as f32;
                }
            }
        }
        eval.value(p.margin_weight)
    }

    /// The move among the cards available in `env` (the mover's hand): PUCT if the mover
    /// learns in this pass, else drawn from its average strategy (∝ visits + prior).
    fn select(&mut self, node: usize, env: &BriscolaEnv, trump: crate::env::cards::BriscolaSuit, p: &AzParams, learn: bool) -> usize {
        let mover = env.current_player_id;
        let key = self.key(env, p);
        let hand: Vec<u8> = env.players[mover].hand.iter().map(|c| canonical_id(c, trump)).collect();
        for &card in &hand {
            self.edge(node, card, mover, key); // cards never legal in an evaluation here
        }
        let fpu = {
            let n = &self.nodes[node];
            if n.visits == 0 { 0.0 } else if n.mover == mover { n.q() } else { -n.q() }
        };
        let prior_of = |n: &Node| if n.prior_n > 0 { n.prior_sum / n.prior_n as f32 } else { 0.0 };
        let mut prior: Vec<f32> = hand.iter().map(|&c| prior_of(self.edge(node, c, mover, key))).collect();
        let total: f32 = prior.iter().sum();
        if total > 0.0 {
            prior.iter_mut().for_each(|x| *x /= total);
        } else {
            prior.iter_mut().for_each(|x| *x = 1.0 / hand.len() as f32);
        }
        let pick = if !learn {
            let visits: Vec<f64> = hand.iter().map(|&c| self.edge(node, c, mover, key).visits as f64).collect();
            let smooth = if p.info.sharp && visits.iter().sum::<f64>() > 0.0 { 0.0 } else { 1.0 };
            let w: Vec<f64> = visits.iter().zip(&prior).map(|(v, &pr)| v + smooth * pr as f64).collect();
            draw(&w)
        } else {
            if node == ROOT && p.dirichlet_eps > 0.0 {
                for (k, &c) in hand.iter().enumerate() {
                    prior[k] = (1.0 - p.dirichlet_eps) * prior[k] + p.dirichlet_eps * self.noise[c as usize];
                }
            }
            let mut best = (0, f32::NEG_INFINITY);
            for (k, &c) in hand.iter().enumerate() {
                let ch = self.edge(node, c, mover, key);
                ch.avail += 1;
                let q = if ch.visits > 0 { ch.q() } else { fpu };
                let score = q + p.c_puct * prior[k] * (ch.avail as f32).sqrt() / (1.0 + ch.visits as f32);
                if score > best.1 {
                    best = (k, score);
                }
            }
            best.0
        };
        self.child(node, hand[pick], mover)
    }

    /// Backs `value` (from `perspective`) up the path, for the movers learning in `pass`.
    fn backprop(&mut self, path: &[Step], value: f32, perspective: usize, pass: Pass) {
        for &(id, keyed) in path {
            let mover = self.nodes[id].mover;
            if id != ROOT && !pass.learns(mover, self.root_player) {
                continue;
            }
            let v = if mover == perspective { value } else { -value };
            let n = &mut self.nodes[id];
            n.visits += 1;
            n.value_sum += v;
            if let Some((parent, m)) = keyed {
                let card = self.nodes[id].card;
                let e = self.keyed.get_mut(&(parent, m, card)).expect("keyed edge exists once selected");
                e.visits += 1;
                e.value_sum += v;
            }
        }
    }

    fn result(&self, simulations: usize) -> SearchResult {
        let mut r = SearchResult {
            visits: [0; N_CARDS],
            q: [0.0; N_CARDS],
            prior: [0.0; N_CARDS],
            net_value: 0.0,
            root_value: 0.0,
            simulations,
        };
        for &c in &self.nodes[ROOT].children {
            let n = &self.nodes[c];
            let card = n.card as usize;
            r.visits[card] = n.visits;
            r.q[card] = n.q();
            r.prior[card] = if n.prior_n > 0 { n.prior_sum / n.prior_n as f32 } else { 0.0 };
        }
        let root = &self.nodes[ROOT];
        r.root_value = if root.mover == self.root_player { root.q() } else { -root.q() };
        r.net_value = self.root_net.as_ref().map_or(0.0, |e| e.wdl[0] - e.wdl[2]);
        r
    }
}

/// Value of a finished game for `player`: +1 win / 0 draw / −1 loss + margin_weight · margin/120.
fn terminal_value(env: &BriscolaEnv, player: usize, margin_weight: f32) -> f32 {
    let margin = (env.players[player].points - env.players[1 - player].points) as f32;
    margin.signum() + margin_weight * margin / 120.0
}

/// One simulation in flight.
/// A path step: the node reached and, for a keyed opponent move, (parent, hand mask).
type Step = (usize, Option<(usize, u64)>);

struct Sim {
    env: BriscolaEnv,
    node: usize,
    path: Vec<Step>,
    /// The current node's priors were just re-evaluated: select now.
    priors_done: bool,
    pass: Pass,
    /// Our hand was re-dealt from the opponent's view (or needs no re-deal).
    redealt: bool,
    /// Our hand is fictitious (re-dealt while cards were hidden): our nodes' evaluations
    /// give values only, never priors (they would be priors for cards we don't hold).
    fake_hand: bool,
}

enum State {
    /// The root evaluation is outstanding (determinization used for it).
    Root(BriscolaEnv),
    /// Between simulations.
    Idle,
    Running(Sim),
}

/// A resumable AZ-ISMCTS search: `request` advances it until the network is needed
/// (returning the encoded observation) and `provide` hands the evaluation back. This
/// lets one thread interleave many searches and evaluate their leaves in one batch,
/// while each search stays strictly sequential. `search` runs one to completion.
pub struct Search<'a> {
    tree: Tree,
    obs: BriscolaObs,
    params: AzParams,
    clock: crate::agents::algorithms::budget::BudgetClock,
    sims: usize,
    state: State,
    waiting: bool,
    sampler: Option<HandSampler>,
    view: OppView<'a>,
}

impl<'a> Search<'a> {
    /// Starts a search from `obs` (the searcher's observation). Uses the thread's RNG
    /// for determinizations and noise, here and in `request`/`provide`.
    pub fn new(obs: &BriscolaObs, budget: Budget, params: AzParams) -> Self {
        assert!(!obs.player.hand.is_empty(), "search needs a card to play");
        Self {
            tree: Tree::new(obs.current_player_id),
            obs: obs.clone(),
            params,
            clock: budget.start(),
            sims: 0,
            state: State::Root(env_from_obs(obs)),
            waiting: false,
            sampler: None,
            view: OppView::new(None, 0.0),
        }
    }

    /// The opponent's view of our hand in two-sided search (`params.info.two_sided`):
    /// beliefs from `model` mixed with uniform at `eps` (uniform without a model).
    pub fn with_opponent_view(mut self, model: Option<&'a dyn BeliefModel>, eps: f64) -> Self {
        self.view = OppView::new(model, eps);
        self
    }

    /// Determinizations from `sampler` (built for this search's root observation).
    pub fn with_sampler(mut self, sampler: HandSampler) -> Self {
        if let State::Root(env) = &mut self.state {
            *env = sampler.determinize(&self.obs);
        }
        self.sampler = Some(sampler);
        self
    }

    fn determinize(&self) -> BriscolaEnv {
        match &self.sampler {
            Some(s) => s.determinize(&self.obs),
            None => env_from_obs(&self.obs),
        }
    }

    /// The next observation to evaluate, or `None` once the budget is spent.
    pub fn request(&mut self) -> Option<Vec<f32>> {
        assert!(!self.waiting, "provide the pending evaluation first");
        let p = self.params;
        let trump = self.obs.briscola;
        loop {
            match &mut self.state {
                State::Root(env) => {
                    self.waiting = true;
                    return Some(encode(&env.get_obs()));
                }
                State::Idle => {
                    if !self.clock.tick() {
                        return None;
                    }
                    let pass = Pass::of(p.info, self.sims);
                    self.sims += 1;
                    let env = self.determinize();
                    self.state = State::Running(Sim {
                        env,
                        node: ROOT,
                        path: vec![(ROOT, None)],
                        priors_done: false,
                        pass,
                        redealt: pass != Pass::Theirs,
                        fake_hand: false,
                    });
                }
                State::Running(sim) => {
                    if sim.env.done {
                        let value = terminal_value(&sim.env, 0, p.margin_weight);
                        let path = std::mem::take(&mut sim.path);
                        self.tree.backprop(&path, value, 0, sim.pass);
                        self.state = State::Idle;
                        continue;
                    }
                    let mover = sim.env.current_player_id;
                    if !sim.redealt && mover != self.tree.root_player {
                        let hand = mask(sim.env.players[mover].hand.iter().map(|c| canonical_id(c, trump)));
                        sim.fake_hand = !sim.env.dealer.deck.is_empty();
                        sim.env = self.view.redeal(&sim.env, sim.node, hand);
                        sim.redealt = true;
                    }
                    let key = self.tree.key(&sim.env, &p);
                    let evals = self.tree.evals(sim.node, key);
                    let need = if sim.fake_hand && mover == self.tree.root_player {
                        self.tree.nodes[sim.node].seen == 0 // a leaf value, no priors
                    } else {
                        evals == 0 || (sim.node != ROOT && evals < p.prior_evals && !sim.priors_done)
                    };
                    if need {
                        self.waiting = true;
                        return Some(encode(&sim.env.get_obs()));
                    }
                    let learn = sim.pass.learns(mover, self.tree.root_player);
                    let child = self.tree.select(sim.node, &sim.env, trump, &p, learn);
                    let card = self.tree.nodes[child].card;
                    let slot =
                        sim.env.players[mover].hand.iter().position(|c| canonical_id(c, trump) == card).expect("card in hand");
                    sim.env.step(BriscolaAction::from_idx(slot));
                    sim.path.push((child, key.map(|m| (sim.node, m))));
                    sim.node = child;
                    sim.priors_done = false;
                }
            }
        }
    }

    /// Hands back the evaluation of the observation from the last `request`.
    pub fn provide(&mut self, eval: &crate::nn::Eval) {
        assert!(self.waiting, "no evaluation was requested");
        self.waiting = false;
        let p = self.params;
        match std::mem::replace(&mut self.state, State::Idle) {
            State::Root(env) => {
                let v = self.tree.apply(ROOT, &env, eval, &p);
                self.tree.nodes[ROOT].visits = 1;
                self.tree.nodes[ROOT].value_sum = -v; // the root's "mover" is the searcher's opponent
            }
            State::Running(mut sim) => {
                // the simulation ends only at a public node never evaluated before: a new hand
                // key (keyed opponent) or a first real-hand evaluation only adds priors
                let first = self.tree.nodes[sim.node].seen == 0;
                let value = if sim.fake_hand && sim.env.current_player_id == self.tree.root_player {
                    self.tree.nodes[sim.node].seen += 1;
                    eval.value(p.margin_weight)
                } else {
                    self.tree.apply(sim.node, &sim.env, eval, &p)
                };
                if first {
                    let mover = sim.env.current_player_id;
                    self.tree.backprop(&sim.path, value, mover, sim.pass);
                } else {
                    sim.priors_done = true;
                    self.state = State::Running(sim);
                }
            }
            State::Idle => unreachable!("waiting implies a pending state"),
        }
    }

    pub fn result(&self) -> SearchResult {
        self.tree.result(self.sims)
    }
}

/// Runs one AZ-ISMCTS search from `obs` (the searcher's observation) to completion,
/// evaluating one observation at a time.
pub fn search(obs: &BriscolaObs, ev: &dyn Evaluator, budget: Budget, p: &AzParams) -> SearchResult {
    search_with(obs, ev, budget, p, None)
}

/// `search` with determinizations from `sampler` (uniform if `None`).
pub fn search_with(
    obs: &BriscolaObs,
    ev: &dyn Evaluator,
    budget: Budget,
    p: &AzParams,
    sampler: Option<HandSampler>,
) -> SearchResult {
    let mut s = Search::new(obs, budget, *p);
    if let Some(sampler) = sampler {
        s = s.with_sampler(sampler);
    }
    while let Some(x) = s.request() {
        s.provide(&ev.evaluate(&x));
    }
    s.result()
}

/// AZ-ISMCTS agent: most visited card, no noise.
pub struct AzAgent {
    name: String,
    evaluator: Arc<dyn Evaluator>,
    budget: Budget,
    params: AzParams,
    belief: Option<(Arc<dyn BeliefModel>, f64)>,
}

impl AzAgent {
    pub const DEFAULT_BUDGET: Budget = Budget::Iterations(800);

    pub fn new(name: String, evaluator: Arc<dyn Evaluator>, budget: Budget, params: AzParams) -> Self {
        Self { name, evaluator, budget, params, belief: None }
    }

    /// Belief-weighted determinization (see `ISMCTSAgent::with_belief`).
    pub fn with_belief(mut self, model: Arc<dyn BeliefModel>, eps: f64) -> Self {
        self.belief = Some((model, eps));
        self
    }
}

impl BriscolaAgent for AzAgent {
    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        let sampler = self.belief.as_ref().map(|(m, eps)| super::ismcts::root_sampler(&obs, m.as_ref(), *eps));
        let mut s = Search::new(&obs, self.budget, self.params)
            .with_opponent_view(self.belief.as_ref().map(|(m, _)| m.as_ref()), self.belief.as_ref().map_or(0.0, |b| b.1));
        if let Some(sampler) = sampler {
            s = s.with_sampler(sampler);
        }
        while let Some(x) = s.request() {
            s.provide(&self.evaluator.evaluate(&x));
        }
        let r = s.result();
        action_for(&obs, r.best()).expect("searched card is in hand")
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::encoding::OBS_SIZE;
    use crate::nn::Eval;

    /// Uniform priors, neutral values: AZ-ISMCTS then relies on terminal values only.
    struct Uniform;
    impl Evaluator for Uniform {
        fn evaluate_batch(&self, obs: &[f32]) -> Vec<Eval> {
            (0..obs.len() / OBS_SIZE).map(|_| Eval { action: [0.0; N_CARDS], wdl: [0.0, 1.0, 0.0], margin: 0.0 }).collect()
        }
    }

    fn position(plies: usize, seed: u64) -> BriscolaEnv {
        crate::rng::scoped(seed, || {
            let mut env = BriscolaEnv::new();
            for _ in 0..plies {
                let l = env.get_legal_actions();
                env.step(l[crate::rng::random_range(0..l.len())]);
            }
            env
        })
    }

    #[test]
    fn visits_add_up_and_only_legal_cards_are_searched() {
        for (plies, seed) in [(0, 1), (17, 2), (33, 3)] {
            let env = position(plies, seed);
            let obs = env.get_obs();
            let r = search(&obs, &Uniform, Budget::Iterations(300), &AzParams::default());
            let legal = legal_mask(&obs);
            assert_eq!(r.simulations, 300);
            assert_eq!(r.visits.iter().sum::<u32>(), 300);
            for (&l, &v) in legal.iter().zip(&r.visits) {
                assert!(l || v == 0);
            }
            assert!(legal[r.best() as usize]);
            assert!((r.policy().iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn endgame_search_finds_the_winning_card() {
        // Same oracle as the ISMCTS test: in the last tricks (no hidden cards) the
        // search with terminal values must pick a result-optimal card.
        use crate::agents::ismcts::ISMCTSAgent;
        let mut checked = 0;
        for seed in 0..40 {
            let env = position(36, 100 + seed);
            if env.done {
                continue;
            }
            let obs = env.get_obs();
            let r = search(&obs, &Uniform, Budget::Iterations(2000), &AzParams { margin_weight: 0.0, ..Default::default() });
            let exact = crate::rng::scoped(seed, || {
                let a = ISMCTSAgent::new("x".into(), Budget::Iterations(20000)).with_margin_weight(0.0);
                a.select_action(obs.clone())
            });
            let chosen = action_for(&obs, r.best()).unwrap();
            // both must reach the same final result; compare by replaying greedily is
            // overkill: when the two disagree, their Q values must tie
            if chosen != exact {
                let exact_card = canonical_id(&obs.player.hand[exact as usize], obs.briscola) as usize;
                assert!((r.q[exact_card] - r.q[r.best() as usize]).abs() < 1e-3, "seed {}", seed);
            }
            checked += 1;
        }
        assert!(checked > 20);
    }

    #[test]
    fn root_noise_and_temperature_sample_legal_cards() {
        let env = position(4, 9);
        let obs = env.get_obs();
        let p = AzParams { dirichlet_eps: 0.25, ..Default::default() };
        crate::rng::scoped(5, || {
            for _ in 0..20 {
                let r = search(&obs, &Uniform, Budget::Iterations(50), &p);
                assert!(legal_mask(&obs)[r.sample(1.0) as usize]);
            }
        });
    }

    #[test]
    fn priors_average_over_evaluations() {
        let env = position(10, 4);
        let obs = env.get_obs();
        let p = AzParams { prior_evals: 4, ..Default::default() };
        let r = search(&obs, &Uniform, Budget::Iterations(200), &p);
        assert_eq!(r.visits.iter().sum::<u32>(), 200);
    }

    /// Two-sided search: only "ours" simulations update our root moves; keyed opponents
    /// get priors per hand; full games stay legal in every mode.
    #[test]
    fn opponent_models_search_legally_and_learn_on_their_side() {
        use crate::agents::infoset::InfoModel;
        let modes = [
            InfoModel { keyed: true, ..Default::default() },
            InfoModel { two_sided: true, ..Default::default() },
            InfoModel { keyed: true, two_sided: true, sharp: true },
        ];
        for info in modes {
            let p = AzParams { info, ..Default::default() };
            let env = position(6, 3);
            let obs = env.get_obs();
            let r = search(&obs, &Uniform, Budget::Iterations(401), &p);
            let ours: u32 = r.visits.iter().sum();
            assert_eq!(ours, if info.two_sided { 201 } else { 401 }, "{:?}", info);
            for (i, &v) in r.visits.iter().enumerate() {
                assert!(v == 0 || legal_mask(&obs)[i]);
            }
            let agent = AzAgent::new("t".into(), Arc::new(Uniform), Budget::Iterations(48), p);
            let mut env = BriscolaEnv::new();
            while !env.done {
                let a = agent.select_action(env.get_obs());
                assert!(env.get_legal_actions().contains(&a));
                env.step(a);
            }
        }
    }

    fn run(obs: &BriscolaObs, sims: usize, p: AzParams) -> Search<'static> {
        let mut s = Search::new(obs, Budget::Iterations(sims), p);
        while let Some(x) = s.request() {
            s.provide(&Uniform.evaluate(&x));
        }
        s
    }

    /// Two-sided search never gives our nodes priors from a re-dealt (fictitious) hand:
    /// after our root lead and the opponent's reply, the two cards we kept are in our hand
    /// in every real world, so each of our evaluated decisions there has priors for both.
    #[test]
    fn two_sided_priors_come_from_our_real_hand() {
        use crate::agents::infoset::InfoModel;
        let env = position(0, 4); // we lead the first trick
        let obs = env.get_obs();
        let me = obs.current_player_id;
        let mine: Vec<u8> = obs.player.hand.iter().map(|c| canonical_id(c, obs.briscola)).collect();
        let p = AzParams { info: InfoModel { two_sided: true, ..Default::default() }, ..Default::default() };
        let s = crate::rng::scoped(9, || run(&obs, 2000, p));
        let t = &s.tree;
        let mut checked = 0;
        for &lead in &t.nodes[ROOT].children {
            let kept: Vec<u8> = mine.iter().copied().filter(|&c| c != t.nodes[lead].card).collect();
            for &reply in &t.nodes[lead].children {
                let ours: Vec<&Node> =
                    t.nodes[reply].children.iter().map(|&c| &t.nodes[c]).filter(|n| n.mover == me).collect();
                if t.nodes[reply].evals == 0 || ours.is_empty() {
                    continue; // not evaluated with our real hand yet, or the opponent leads
                }
                for &c in &kept {
                    assert!(ours.iter().any(|n| n.card == c && n.prior_n > 0), "kept card {} has no prior", c);
                }
                checked += 1;
            }
        }
        assert!(checked > 5, "only {} nodes checked", checked);
    }

    /// Keyed opponents get priors per hand without ending the simulation: the tree grows
    /// below the opponent's first decision as deep as an unkeyed one (not a 1-ply search).
    #[test]
    fn keyed_search_still_grows_deep() {
        use crate::agents::infoset::InfoModel;
        let obs = position(2, 5).get_obs();
        let plain = crate::rng::scoped(1, || run(&obs, 800, AzParams::default()));
        let keyed_p = AzParams { info: InfoModel { keyed: true, ..Default::default() }, ..Default::default() };
        let keyed = crate::rng::scoped(1, || run(&obs, 800, keyed_p));
        let depth = |t: &Tree| {
            let mut d = vec![0usize; t.nodes.len()];
            for i in 0..t.nodes.len() {
                for &c in &t.nodes[i].children {
                    d[c] = d[i] + 1;
                }
            }
            t.nodes.iter().zip(&d).filter(|(n, _)| n.visits > 0).map(|(_, &x)| x).max().unwrap_or(0)
        };
        let (dp, dk) = (depth(&plain.tree), depth(&keyed.tree));
        assert!(dk + 1 >= dp, "keyed depth {} vs plain {}", dk, dp);
        assert!(keyed.tree.nodes.iter().filter(|n| n.visits > 0).count() > 400);
    }

    #[test]
    fn seeded_searches_are_reproducible() {
        let env = position(12, 6);
        let obs = env.get_obs();
        let run = || crate::rng::scoped(11, || search(&obs, &Uniform, Budget::Iterations(400), &AzParams::default()).visits);
        assert_eq!(run(), run());
    }
}
