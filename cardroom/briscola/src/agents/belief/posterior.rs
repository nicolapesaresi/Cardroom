//! Policy-based inference ("C"): the exact posterior over the opponent's hidden hand,
//! assuming the opponent plays a given policy network.
//!
//! The hidden state is the opponent's current hand (a set of cards). A forward filter
//! tracks a weight for every hand that is still possible:
//!
//! - **Deal**: every 3-card hand drawn from the cards we can't see is equally likely.
//! - **Opponent plays card `p`**: each hand holding `p` is multiplied by the policy's
//!   probability of playing `p` with that hand (its observation is the public state
//!   plus that hand); hands without `p` are dropped; `p` leaves the hand.
//! - **Draws**: our new card is dropped from every hypothesis (it was in the deck, so
//!   the opponent never held it), then each hand gains one card, uniformly among the
//!   cards we still can't see. The deck is uniformly shuffled and its size does not
//!   depend on the hypothesis, so uniform is exact: cards we draw later remove the
//!   hypotheses that gave them to the opponent when we draw them.
//!
//! Nothing else is assumed. Once the deck is empty every card is located and the filter
//! stops. Cards drawn every trick are uniform until play reveals something, so this is
//! the best belief available for an opponent that plays exactly like the network; how
//! far a learned belief (B) is from it bounds what better beliefs can still buy.
//!
//! The emission is `(1 − ε) · softmax(logits / τ) + ε / legal`: the raw network policy
//! only approximates a searching opponent, so `τ` and `ε` are tunable.

use std::collections::HashMap;

use crate::env::cards::BriscolaCard;
use crate::env::encoding::{N_CARDS, OBS_SIZE, canonical_id, encode_into};
use crate::env::env::BriscolaEnv;
use crate::nn::Evaluator;

/// Opponent policy model: temperature on the logits and uniform mixing weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Emission {
    pub tau: f32,
    pub eps: f32,
}

impl Emission {
    fn prob(&self, logits: &[f32; N_CARDS], legal: u64, card: u8) -> f64 {
        let ids: Vec<usize> = (0..N_CARDS).filter(|&c| legal >> c & 1 == 1).collect();
        let max = ids.iter().map(|&c| logits[c] / self.tau).fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = ids.iter().map(|&c| ((logits[c] / self.tau - max) as f64).exp()).sum();
        let p = ((logits[card as usize] / self.tau - max) as f64).exp() / sum;
        (1.0 - self.eps as f64) * p + self.eps as f64 / ids.len() as f64
    }
}

fn bits(m: u64) -> impl Iterator<Item = u8> {
    (0..N_CARDS as u8).filter(move |&c| m >> c & 1 == 1)
}

/// Exact posterior over the opponent's hand from `me`'s point of view, one weight per
/// emission model. Driven by the true game (see [`PolicyFilter::new`]): it only reads
/// what `me` could see.
pub struct PolicyFilter {
    me: usize,
    /// Card objects by canonical id (to build hypothetical observations).
    cards: Vec<BriscolaCard>,
    /// Cards `me` has held at some point: never in the opponent's hand.
    held: u64,
    states: HashMap<u64, Vec<f64>>,
    models: Vec<Emission>,
    /// Deck empty: every card is located, nothing left to infer.
    pub done: bool,
}

impl PolicyFilter {
    /// Starts at the deal of `env` (no card played yet).
    pub fn new(env: &BriscolaEnv, me: usize, models: Vec<Emission>) -> Self {
        assert!(env.played_cards_history.is_empty(), "the filter starts at the deal");
        let trump = env.dealer.briscola;
        let mut cards = vec![env.dealer.deck[0]; N_CARDS];
        for c in env.dealer.deck.iter().chain(env.players.iter().flat_map(|p| p.hand.iter())) {
            cards[canonical_id(c, trump) as usize] = *c;
        }
        let held = crate::agents::algorithms::infoset::mask(env.players[me].hand.iter().map(|c| canonical_id(c, trump)));
        let face_up = 1u64 << canonical_id(&env.dealer.deck[0], trump);
        let pool: Vec<u8> = bits(!(held | face_up) & ((1u64 << N_CARDS) - 1)).collect();
        let mut states = HashMap::new();
        for i in 0..pool.len() {
            for j in i + 1..pool.len() {
                for k in j + 1..pool.len() {
                    let m = 1u64 << pool[i] | 1u64 << pool[j] | 1u64 << pool[k];
                    states.insert(m, vec![1.0; models.len()]);
                }
            }
        }
        let mut f = Self { me, cards, held, states, models, done: false };
        f.normalize();
        f
    }

    pub fn n_states(&self) -> usize {
        self.states.len()
    }

    fn normalize(&mut self) {
        for m in 0..self.models.len() {
            let z: f64 = self.states.values().map(|w| w[m]).sum();
            if z > 0.0 {
                self.states.values_mut().for_each(|w| w[m] /= z);
            }
        }
    }

    /// The opponent (to move in `env`) is about to play `card`. `net` is its policy.
    pub fn observe_opp_move(&mut self, env: &BriscolaEnv, card: &BriscolaCard, net: &dyn Evaluator) {
        if self.done {
            return;
        }
        assert_ne!(env.current_player_id, self.me, "observe_opp_move is for the opponent's moves");
        let trump = env.dealer.briscola;
        let p = canonical_id(card, trump);
        let keep: Vec<u64> = self.states.keys().copied().filter(|&m| m >> p & 1 == 1).collect();
        let base = env.get_obs();
        let mut obs = vec![0.0f32; keep.len() * OBS_SIZE];
        for (i, &m) in keep.iter().enumerate() {
            let mut o = base.clone();
            o.player.hand = bits(m).map(|c| self.cards[c as usize]).collect();
            encode_into(&o, &mut obs[i * OBS_SIZE..(i + 1) * OBS_SIZE]);
        }
        let evals = if keep.is_empty() { vec![] } else { net.evaluate_batch(&obs) };
        let mut next = HashMap::with_capacity(keep.len());
        for (m, e) in keep.iter().zip(&evals) {
            let mut w = self.states.remove(m).expect("kept state exists");
            for (k, model) in self.models.iter().enumerate() {
                w[k] *= model.prob(&e.action, *m, p);
            }
            next.insert(m & !(1u64 << p), w);
        }
        self.states = next;
        self.normalize();
    }

    /// Call after a step that dealt cards (`env` after the step).
    pub fn observe_draws(&mut self, env: &BriscolaEnv) {
        if self.done {
            return;
        }
        if env.dealer.deck.is_empty() {
            self.done = true; // last draw: everything is located
            return;
        }
        let trump = env.dealer.briscola;
        let mine = crate::agents::algorithms::infoset::mask(env.players[self.me].hand.iter().map(|c| canonical_id(c, trump)));
        self.held |= mine;
        let played = crate::agents::algorithms::infoset::mask(env.played_cards_history.iter().map(|c| canonical_id(c, trump)));
        let face_up = 1u64 << canonical_id(&env.dealer.deck[0], trump);
        let pool = !(self.held | played | face_up) & ((1u64 << N_CARDS) - 1);
        let mut next: HashMap<u64, Vec<f64>> = HashMap::new();
        for (m, w) in self.states.drain() {
            if m & self.held != 0 {
                continue; // gave the opponent a card we drew
            }
            for d in bits(pool & !m) {
                let e = next.entry(m | 1u64 << d).or_insert_with(|| vec![0.0; w.len()]);
                for (a, b) in e.iter_mut().zip(&w) {
                    *a += b;
                }
            }
        }
        self.states = next;
        self.normalize();
    }

    /// P(card in the opponent's hand) per canonical id under emission model `k`.
    pub fn marginals(&self, k: usize) -> [f64; N_CARDS] {
        let mut p = [0.0; N_CARDS];
        for (&m, w) in &self.states {
            for c in bits(m) {
                p[c as usize] += w[k];
            }
        }
        p
    }

    /// Posterior mass of the true hand under model `k` (for tests and diagnostics).
    pub fn weight_of(&self, hand: u64, k: usize) -> f64 {
        self.states.get(&hand).map_or(0.0, |w| w[k])
    }
}

/// One scored position of [`probe`]: the mover's unseen cards, the opponent's true hidden
/// cards, and one belief per method (uniform, B if given, then C per emission model).
pub struct ProbeRow {
    pub ply: usize,
    pub unseen: u64,
    pub truth: u64,
    pub probs: Vec<[f32; N_CARDS]>,
}

/// Plays `games` games of `agent` against itself (seeded deals) and, at every decision
/// while the deck is not empty, records the mover's beliefs about the opponent's hand:
/// uniform, the belief model (if any) and the policy posterior for each emission model.
pub fn probe(
    agent: &dyn crate::agents::BriscolaAgent,
    net: &dyn Evaluator,
    belief: Option<&dyn crate::agents::belief::BeliefModel>,
    models: &[Emission],
    games: usize,
    seed: u64,
) -> Vec<ProbeRow> {
    crate::utils::par::par_map(games, |g| {
        crate::rng::scoped(crate::rng::derive(seed, &[g as u64]), || {
            probe_game(agent, net, belief, models)
        })
    })
    .into_iter()
    .flatten()
    .collect()
}

fn probe_game(
    agent: &dyn crate::agents::BriscolaAgent,
    net: &dyn Evaluator,
    belief: Option<&dyn crate::agents::belief::BeliefModel>,
    models: &[Emission],
) -> Vec<ProbeRow> {
    let mut env = BriscolaEnv::new();
    let trump = env.dealer.briscola;
    let mut filters = [PolicyFilter::new(&env, 0, models.to_vec()), PolicyFilter::new(&env, 1, models.to_vec())];
    let mut rows = vec![];
    while !env.done {
        let me = env.current_player_id;
        let obs = env.get_obs();
        if obs.spy_in_deck().is_some() {
            let id = |c: &BriscolaCard| canonical_id(c, trump);
            let known = crate::agents::algorithms::infoset::mask(
                obs.played_cards_history.iter().chain(&obs.player.hand).chain(obs.spy_in_deck().iter()).map(id),
            );
            let unseen = !known & ((1u64 << N_CARDS) - 1);
            let truth = crate::agents::algorithms::infoset::mask(env.players[1 - me].hand.iter().map(id));
            let k = truth.count_ones() as f32 / unseen.count_ones() as f32;
            let mut probs = vec![std::array::from_fn(|c| if unseen >> c & 1 == 1 { k } else { 0.0 })];
            if let Some(b) = belief {
                let mut p = b.beliefs(&crate::env::encoding::encode(&obs)).pop().expect("one belief");
                (0..N_CARDS).filter(|&c| unseen >> c & 1 == 0).for_each(|c| p[c] = 0.0);
                probs.push(p);
            }
            for m in 0..models.len() {
                let p = filters[me].marginals(m);
                probs.push(std::array::from_fn(|c| p[c] as f32));
            }
            rows.push(ProbeRow { ply: env.played_cards_history.len(), unseen, truth, probs });
        }
        let action = agent.select_action(obs);
        let card = env.players[me].hand[action.idx()];
        filters[1 - me].observe_opp_move(&env, &card, net);
        let deck = env.dealer.deck.len();
        env.step(action);
        if env.dealer.deck.len() < deck {
            filters.iter_mut().for_each(|f| f.observe_draws(&env));
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::player::BriscolaAction;
    use crate::nn::Eval;

    /// Policy that always prefers the lowest canonical id in hand, strongly.
    struct Lowest;
    impl Evaluator for Lowest {
        fn evaluate_batch(&self, obs: &[f32]) -> Vec<Eval> {
            let mut out = vec![];
            for o in obs.chunks(OBS_SIZE) {
                let legal = (0..N_CARDS).filter(|&c| o[c * crate::env::encoding::CARD_FEATURES] == 1.0);
                let low = legal.min().unwrap_or(0);
                let mut action = [0.0; N_CARDS];
                action[low] = 20.0;
                out.push(Eval { action, wdl: [0.3, 0.4, 0.3], margin: 0.0 });
            }
            out
        }
    }

    /// Uniform policy.
    struct Flat;
    impl Evaluator for Flat {
        fn evaluate_batch(&self, obs: &[f32]) -> Vec<Eval> {
            vec![Eval { action: [0.0; N_CARDS], wdl: [0.3, 0.4, 0.3], margin: 0.0 }; obs.len() / OBS_SIZE]
        }
    }

    fn id_mask(env: &BriscolaEnv, cards: &[BriscolaCard]) -> u64 {
        crate::agents::algorithms::infoset::mask(cards.iter().map(|c| canonical_id(c, env.dealer.briscola)))
    }

    /// Plays a game with `net` choosing the opponent's (seat 1) moves and seat 0 playing
    /// card 0, checking the filter of seat 0 at every step: the true hand always keeps
    /// positive weight and the marginals sum to the hand size.
    fn run(net: &dyn Evaluator, models: Vec<Emission>, check: impl Fn(&PolicyFilter, &BriscolaEnv)) {
        let mut env = BriscolaEnv::new();
        let mut f = PolicyFilter::new(&env, 0, models.clone());
        while !env.done {
            if !f.done {
                check(&f, &env);
            }
            let me = env.current_player_id;
            let action = if me == 0 {
                BriscolaAction::Card0
            } else {
                // the opponent follows `net`'s argmax
                let obs = env.get_obs();
                let e = net.evaluate(&crate::env::encoding::encode(&obs));
                let best = e.best_legal(&crate::env::encoding::legal_mask(&obs)).unwrap();
                crate::env::encoding::action_for(&obs, best).unwrap()
            };
            if me == 1 {
                let card = env.players[1].hand[action.idx()];
                f.observe_opp_move(&env, &card, net);
            }
            let deck = env.dealer.deck.len();
            env.step(action);
            if env.dealer.deck.len() < deck {
                f.observe_draws(&env);
            }
        }
    }

    #[test]
    fn true_hand_stays_possible_and_marginals_sum_to_hand_size() {
        for seed in 0..30 {
            crate::rng::seed(seed);
            let models = vec![Emission { tau: 1.0, eps: 0.0 }, Emission { tau: 1.0, eps: 0.1 }];
            run(&Lowest, models, |f, env| {
                let truth = id_mask(env, &env.players[1].hand);
                for k in 0..2 {
                    assert!(f.weight_of(truth, k) > 0.0, "true hand lost (model {})", k);
                    let s: f64 = f.marginals(k).iter().sum();
                    assert!((s - env.players[1].hand.len() as f64).abs() < 1e-6, "Σp {}", s);
                }
                // our cards, played cards and the face-up trump are never in the opponent's hand
                let p = f.marginals(0);
                let trump = env.dealer.briscola;
                for c in env.players[0].hand.iter().chain(&env.played_cards_history).chain(env.dealer.deck.first()) {
                    assert_eq!(p[canonical_id(c, trump) as usize], 0.0);
                }
            });
        }
    }

    /// With a uniform policy, nothing is learned from play: the posterior stays uniform
    /// over the unseen cards (a check of the draw step).
    #[test]
    fn uniform_policy_gives_the_uniform_belief() {
        for seed in 0..20 {
            crate::rng::seed(seed);
            run(&Flat, vec![Emission { tau: 1.0, eps: 0.0 }], |f, env| {
                let trump = env.dealer.briscola;
                let known = id_mask(env, &env.players[0].hand)
                    | id_mask(env, &env.played_cards_history)
                    | id_mask(env, &env.dealer.deck[..1]);
                let unseen = !known & ((1u64 << N_CARDS) - 1);
                let k = env.players[1].hand.len() as f64 / unseen.count_ones() as f64;
                let p = f.marginals(0);
                for c in bits(unseen) {
                    assert!((p[c as usize] - k).abs() < 1e-9, "card {}: {} vs {}", c, p[c as usize], k);
                }
                let _ = trump;
            });
        }
    }

    /// With the opponent's true policy known, the posterior is exact, so it must be
    /// calibrated (cards given p are in the hand with frequency p) and, for a sharp policy
    /// (always the lowest card), much more informative than uniform.
    #[test]
    fn exact_posterior_is_calibrated_and_informative() {
        const BINS: usize = 10;
        let acc = std::cell::RefCell::new(([0.0f64; BINS], [0.0f64; BINS], [0usize; BINS], 0.0, 0.0, 0usize));
        for seed in 0..150 {
            crate::rng::seed(seed);
            run(&Lowest, vec![Emission { tau: 1.0, eps: 0.0 }], |f, env| {
                let truth = id_mask(env, &env.players[1].hand);
                let p = f.marginals(0);
                let k = env.players[1].hand.len() as f64;
                let known = id_mask(env, &env.players[0].hand)
                    | id_mask(env, &env.played_cards_history)
                    | id_mask(env, &env.dealer.deck[..1]);
                let unseen = !known & ((1u64 << N_CARDS) - 1);
                let mut a = acc.borrow_mut();
                for c in bits(unseen) {
                    let b = ((p[c as usize] * BINS as f64) as usize).min(BINS - 1);
                    a.0[b] += p[c as usize];
                    a.1[b] += (truth >> c & 1) as f64;
                    a.2[b] += 1;
                }
                a.3 += bits(truth).map(|c| p[c as usize]).sum::<f64>() / k;
                a.4 += k / unseen.count_ones() as f64;
                a.5 += 1;
            });
        }
        let (pred, freq, count, mass, uniform, n) = acc.into_inner();
        let total: usize = count.iter().sum();
        let ece: f64 = (0..BINS).filter(|&b| count[b] > 0).map(|b| (pred[b] - freq[b]).abs() / total as f64).sum();
        assert!(ece < 0.01, "ECE {}", ece);
        for b in (0..BINS).filter(|&b| count[b] > 2000) {
            let (p, f) = (pred[b] / count[b] as f64, freq[b] / count[b] as f64);
            assert!((p - f).abs() < 0.03, "bin {}: predicted {} vs observed {} ({} cards)", b, p, f, count[b]);
        }
        let (mass, uniform) = (mass / n as f64, uniform / n as f64);
        assert!(mass > 1.5 * uniform, "true-card mass {} vs uniform {}", mass, uniform);
    }
}
