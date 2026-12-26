//! Belief-weighted determinization: sample the opponent's hand from a learned belief
//! instead of uniformly.
//!
//! A [`BeliefModel`] gives, for the searcher's observation, P(card in opponent's hand) per
//! canonical card id (only unseen cards matter). Once per move, at the root, a
//! [`HandSampler`] turns those marginals into a distribution over exact-size hands:
//!
//!   P(H) ∝ Π_{c ∈ H} w_c,   w_c = p_c / (1 − p_c)
//!
//! (conditional Bernoulli: independent per-card beliefs conditioned on the hand size, the
//! exact way to get fixed-size hands from marginals), mixed with the uniform hand with
//! probability `eps` so no hand is ever excluded. Sampling is exact, via elementary
//! symmetric polynomials over the ≤ 37 unseen cards (O(n·k) per sample).
//!
//! A determinization is a uniform one (`env_from_obs`) with the opponent's hand re-dealt:
//! the hand is drawn from the belief, the other unseen cards fill the deck in the
//! (uniformly random) order they already had.

use crate::env::cards::BriscolaCard;
use crate::env::encoding::{N_CARDS, canonical_id, encode};
use crate::env::env::{BriscolaEnv, BriscolaObs};
use crate::env::utils::env_from_obs;

/// Beliefs over the opponent's hand from encoded observations (`n · OBS_SIZE` floats):
/// one probability per canonical card id per observation.
pub trait BeliefModel: Send + Sync {
    fn beliefs(&self, obs: &[f32]) -> Vec<[f32; N_CARDS]>;
}

/// Probabilities are clamped to this range: certainty would break the odds.
const P_MIN: f64 = 1e-4;

/// Distribution over the opponent's hand for one root observation.
#[derive(Clone, Debug)]
pub struct HandSampler {
    /// Canonical ids of the unseen cards, in a fixed order, with their odds.
    ids: Vec<u8>,
    odds: Vec<f64>,
    /// Opponent cards drawn from the unseen pool.
    k: usize,
    /// `e[i][j]`: elementary symmetric polynomial of degree j over odds[i..].
    e: Vec<Vec<f64>>,
    eps: f64,
}

impl HandSampler {
    /// `probs`: the belief for `obs` (canonical ids); `eps`: weight of the uniform hand.
    pub fn new(obs: &BriscolaObs, probs: &[f32; N_CARDS], eps: f64) -> Self {
        let ids = unseen_ids(obs);
        let k = opponent_hidden(obs);
        let odds: Vec<f64> = ids
            .iter()
            .map(|&c| {
                let p = (probs[c as usize] as f64).clamp(P_MIN, 1.0 - P_MIN);
                p / (1.0 - p)
            })
            .collect();
        let n = ids.len();
        let mut e = vec![vec![0.0; k + 1]; n + 1];
        e[n][0] = 1.0;
        for i in (0..n).rev() {
            e[i][0] = 1.0;
            for j in 1..=k {
                e[i][j] = e[i + 1][j] + odds[i] * e[i + 1][j - 1];
            }
        }
        Self { ids, odds, k, e, eps: eps.clamp(0.0, 1.0) }
    }

    /// Probability that `card` (canonical id) is in the sampled hand, mixture included.
    pub fn marginal(&self, card: u8) -> f64 {
        let Some(i) = self.ids.iter().position(|&c| c == card) else { return 0.0 };
        if self.k == 0 {
            return 0.0;
        }
        // P(i ∈ H) = w_i · e_{k−1}(others) / e_k(all); e_{k-1}(others) by recursion on degree
        let total = self.e[0][self.k];
        let mut without = vec![0.0; self.k]; // e_j of all cards but i, j < k
        without[0] = 1.0;
        for j in 1..self.k {
            without[j] = self.e[0][j] - self.odds[i] * without[j - 1];
        }
        let weighted = self.odds[i] * without[self.k - 1] / total;
        (1.0 - self.eps) * weighted + self.eps * self.k as f64 / self.ids.len() as f64
    }

    /// Canonical ids of one sampled hand (uses the thread's RNG).
    pub fn sample(&self) -> Vec<u8> {
        let n = self.ids.len();
        if self.k == 0 {
            return vec![];
        }
        if crate::rng::unit_f64() < self.eps {
            let mut ids = self.ids.clone();
            crate::rng::shuffle(&mut ids);
            ids.truncate(self.k);
            return ids;
        }
        let mut out = Vec::with_capacity(self.k);
        let mut j = self.k;
        for i in 0..n {
            if j == 0 {
                break;
            }
            // P(take i | j still to take from i..) = w_i · e[i+1][j−1] / e[i][j]
            let take = self.odds[i] * self.e[i + 1][j - 1] / self.e[i][j];
            if crate::rng::unit_f64() < take {
                out.push(self.ids[i]);
                j -= 1;
            }
        }
        debug_assert_eq!(out.len(), self.k);
        out
    }

    /// A determinization of `obs` (the root observation) with a sampled opponent hand.
    pub fn determinize(&self, obs: &BriscolaObs) -> BriscolaEnv {
        let mut env = env_from_obs(obs);
        if self.k == 0 || obs.spy_in_deck().is_none() {
            return env; // nothing hidden
        }
        let trump = obs.briscola;
        let opp = 1 - obs.current_player_id;
        let hand = self.sample();
        // pool: the opponent's uniform hand, then the deck below the face-up trump (random order)
        let mut pool: Vec<BriscolaCard> = std::mem::take(&mut env.players[opp].hand);
        pool.extend(env.dealer.deck.drain(1..));
        let (mut new_hand, rest): (Vec<BriscolaCard>, Vec<BriscolaCard>) =
            pool.into_iter().partition(|c| hand.contains(&canonical_id(c, trump)));
        crate::rng::shuffle(&mut new_hand);
        debug_assert_eq!(new_hand.len(), self.k);
        env.players[opp].hand = new_hand;
        env.dealer.deck.extend(rest);
        env
    }
}

/// The hand sampler for one move: the model's beliefs for the root observation.
pub fn root_sampler(obs: &BriscolaObs, model: &dyn BeliefModel, eps: f64) -> HandSampler {
    let probs = model.beliefs(&encode(obs)).pop().expect("one observation in, one belief out");
    HandSampler::new(obs, &probs, eps)
}

/// Oracle beliefs for the player to move in the *true* state `env` (evaluation only: it
/// cheats): `λ · truth + (1 − λ) · uniform` on unseen cards. λ = 0 is the uniform sampler,
/// λ = 1 the true hand. Maps belief quality to playing strength.
pub fn oracle_probs(env: &BriscolaEnv, lambda: f64) -> [f32; N_CARDS] {
    let obs = env.get_obs();
    let ids = unseen_ids(&obs);
    let mut probs = [0.0f32; N_CARDS];
    if ids.is_empty() {
        return probs;
    }
    let uniform = opponent_hidden(&obs) as f64 / ids.len() as f64;
    let mut truth = [false; N_CARDS];
    for c in &env.players[1 - obs.current_player_id].hand {
        truth[canonical_id(c, obs.briscola) as usize] = true;
    }
    for &c in &ids {
        let y = if truth[c as usize] { 1.0 } else { 0.0 };
        probs[c as usize] = (lambda * y + (1.0 - lambda) * uniform) as f32;
    }
    probs
}

/// Canonical ids of the cards whose location the searcher doesn't know: not played, not
/// in its hand, not the face-up trump.
fn unseen_ids(obs: &BriscolaObs) -> Vec<u8> {
    let trump = obs.briscola;
    let mut known = [false; N_CARDS];
    for c in obs.played_cards_history.iter().chain(&obs.player.hand).chain(obs.spy_in_deck().iter()) {
        known[canonical_id(c, trump) as usize] = true;
    }
    if obs.spy_in_deck().is_none() {
        return vec![]; // deck empty: the opponent's hand is determined
    }
    (0..N_CARDS as u8).filter(|&c| !known[c as usize]).collect()
}

/// Opponent cards hidden among the unseen ones (its whole hand while the deck is not empty).
fn opponent_hidden(obs: &BriscolaObs) -> usize {
    if obs.spy_in_deck().is_none() {
        return 0;
    }
    40 - obs.played_cards_history.len() - obs.player.hand.len() - obs.cards_in_deck
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::player::BriscolaAction;

    fn mid_game(steps: usize) -> BriscolaEnv {
        let mut env = BriscolaEnv::new();
        for _ in 0..steps {
            env.step(BriscolaAction::Card0);
        }
        env
    }

    #[test]
    fn sampled_hands_have_the_right_size_and_cards() {
        for steps in [0, 1, 6, 13, 20] {
            let env = mid_game(steps);
            let obs = env.get_obs();
            let probs = [0.3f32; N_CARDS];
            let s = HandSampler::new(&obs, &probs, 0.1);
            let ids = unseen_ids(&obs);
            for _ in 0..50 {
                let d = s.determinize(&obs);
                let opp = 1 - obs.current_player_id;
                assert_eq!(d.players[opp].hand.len(), env.players[opp].hand.len());
                assert_eq!(d.dealer.deck.len(), env.dealer.deck.len());
                assert_eq!(d.players[obs.current_player_id].hand, obs.player.hand);
                if let Some(spy) = obs.spy_in_deck() {
                    assert_eq!(d.dealer.deck[0], spy);
                }
                for c in &d.players[opp].hand {
                    assert!(ids.contains(&canonical_id(c, obs.briscola)));
                }
                // 40 distinct cards in the determinization
                let mut all: Vec<u8> = d.players.iter().flat_map(|p| p.hand.iter().map(|c| c.id())).collect();
                all.extend(d.dealer.deck.iter().map(|c| c.id()));
                all.extend(d.played_cards_history.iter().map(|c| c.id()));
                all.sort();
                all.dedup();
                assert_eq!(all.len(), 40);
            }
        }
    }

    /// Empirical inclusion frequencies match the exact conditional-Bernoulli marginals,
    /// and a strongly believed card is sampled far more often than uniformly.
    #[test]
    fn sampling_matches_the_marginals() {
        let obs = mid_game(4).get_obs();
        let ids = unseen_ids(&obs);
        let mut probs = [0.1f32; N_CARDS];
        probs[ids[0] as usize] = 0.9;
        probs[ids[1] as usize] = 0.5;
        let s = HandSampler::new(&obs, &probs, 0.0);
        let n = 40_000;
        let mut count = [0u32; N_CARDS];
        crate::rng::scoped(3, || {
            for _ in 0..n {
                for c in s.sample() {
                    count[c as usize] += 1;
                }
            }
        });
        let total_marginal: f64 = ids.iter().map(|&c| s.marginal(c)).sum();
        assert!((total_marginal - s.k as f64).abs() < 1e-9, "marginals sum to the hand size");
        for &c in &ids[..4] {
            let f = count[c as usize] as f64 / n as f64;
            assert!((f - s.marginal(c)).abs() < 0.01, "card {}: freq {} vs marginal {}", c, f, s.marginal(c));
        }
        let uniform = s.k as f64 / ids.len() as f64;
        assert!(s.marginal(ids[0]) > 3.0 * uniform);
        // eps = 1 is the uniform hand
        let u = HandSampler::new(&obs, &probs, 1.0);
        assert!((u.marginal(ids[0]) - uniform).abs() < 1e-12);
    }

    /// Beliefs that put (almost) all mass on the true hand reproduce it: the sampler's
    /// card mapping is right, and a perfect belief model would make the search a cheater.
    #[test]
    fn oracle_beliefs_reproduce_the_true_hand() {
        for steps in [0, 3, 10, 21] {
            let env = mid_game(steps);
            let obs = env.get_obs();
            let opp = 1 - obs.current_player_id;
            let mut probs = [0.0f32; N_CARDS];
            for c in &env.players[opp].hand {
                probs[canonical_id(c, obs.briscola) as usize] = 1.0;
            }
            let s = HandSampler::new(&obs, &probs, 0.0);
            let mut same = 0;
            for _ in 0..200 {
                let d = s.determinize(&obs);
                let mut a: Vec<u8> = d.players[opp].hand.iter().map(|c| c.id()).collect();
                let mut b: Vec<u8> = env.players[opp].hand.iter().map(|c| c.id()).collect();
                a.sort();
                b.sort();
                same += usize::from(a == b);
            }
            assert!(same >= 195, "after {} steps: true hand in {}/200 samples", steps, same);
        }
    }

    /// Constant beliefs, for agent tests.
    pub(crate) struct Flat;
    impl BeliefModel for Flat {
        fn beliefs(&self, obs: &[f32]) -> Vec<[f32; N_CARDS]> {
            vec![[0.2; N_CARDS]; obs.len() / crate::env::encoding::OBS_SIZE]
        }
    }

    #[test]
    fn agents_with_beliefs_play_legal_games() {
        use crate::agents::az::{AzAgent, AzParams};
        use crate::agents::BriscolaAgent;
        use crate::agents::ismcts::ISMCTSAgent;
        use crate::agents::algorithms::budget::Budget;
        use std::sync::Arc;
        struct Uniform;
        impl crate::nn::Evaluator for Uniform {
            fn evaluate_batch(&self, obs: &[f32]) -> Vec<crate::nn::Eval> {
                let e = crate::nn::Eval { action: [0.0; N_CARDS], wdl: [0.3, 0.4, 0.3], margin: 0.0 };
                vec![e; obs.len() / crate::env::encoding::OBS_SIZE]
            }
        }
        let agents: Vec<Box<dyn BriscolaAgent>> = vec![
            Box::new(ISMCTSAgent::new("i".into(), Budget::Iterations(100)).with_belief(Arc::new(Flat), 0.1).with_threads(2)),
            Box::new(AzAgent::new("a".into(), Arc::new(Uniform), Budget::Iterations(50), AzParams::default()).with_belief(Arc::new(Flat), 0.1)),
            // beliefs with keyed opponent statistics
            Box::new(
                ISMCTSAgent::new("i2".into(), Budget::Iterations(100))
                    .with_belief(Arc::new(Flat), 0.1)
                    .with_threads(2)
                    .with_info(crate::agents::algorithms::infoset::InfoModel { keyed: true }),
            ),
            Box::new(
                AzAgent::new(
                    "a2".into(),
                    Arc::new(Uniform),
                    Budget::Iterations(50),
                    AzParams { info: crate::agents::algorithms::infoset::InfoModel { keyed: true }, ..AzParams::default() },
                )
                .with_belief(Arc::new(Flat), 0.1),
            ),
        ];
        for agent in &agents {
            let mut env = BriscolaEnv::new();
            while !env.done {
                let a = agent.select_action(env.get_obs());
                assert!(env.get_legal_actions().contains(&a));
                env.step(a);
            }
            assert_eq!(env.players.iter().map(|p| p.points).sum::<i32>(), 120);
        }
    }

    /// λ = 0 is the uniform guess, λ = 1 puts everything on the true hand; Σp = hand size.
    #[test]
    fn oracle_probs_interpolate_uniform_and_truth() {
        let env = mid_game(5);
        let obs = env.get_obs();
        let ids = unseen_ids(&obs);
        let k = opponent_hidden(&obs) as f32;
        for lambda in [0.0, 0.3, 1.0] {
            let p = oracle_probs(&env, lambda);
            let sum: f32 = p.iter().sum();
            assert!((sum - k).abs() < 1e-4, "λ {}: Σp {} vs {}", lambda, sum, k);
            assert!((0..N_CARDS as u8).filter(|c| !ids.contains(c)).all(|c| p[c as usize] == 0.0));
        }
        let u = oracle_probs(&env, 0.0);
        assert!(ids.iter().all(|&c| (u[c as usize] - k / ids.len() as f32).abs() < 1e-6));
        let t = oracle_probs(&env, 1.0);
        for c in &env.players[1 - obs.current_player_id].hand {
            assert_eq!(t[canonical_id(c, obs.briscola) as usize], 1.0);
        }
    }

    #[test]
    fn nothing_is_resampled_once_the_deck_is_empty() {
        let env = mid_game(34);
        let obs = env.get_obs();
        assert!(obs.spy_in_deck().is_none());
        let s = HandSampler::new(&obs, &[0.5; N_CARDS], 0.1);
        let d = s.determinize(&obs);
        let opp = 1 - obs.current_player_id;
        let ids = |h: &[BriscolaCard]| {
            let mut v: Vec<u8> = h.iter().map(|c| c.id()).collect();
            v.sort();
            v
        };
        assert_eq!(ids(&d.players[opp].hand), ids(&env.players[opp].hand));
    }
}
