//! What ReBeL's self-play and its agent share: moving from one trick to the next in public.
//!
//! Strategies are in `Belief` layout (`[hand · k + i]`, see `pbs`). A card is played "in
//! public": the probability of each card is the range-weighted average of every hand's
//! strategy, and the beliefs follow by Bayes (`Belief::after_trick`).

use crate::agents::algorithms::pbs::{Belief, rank_below};

/// `(1 − δ) · strategy + δ · uniform`: a player whose strategy is not exactly the one we
/// computed (another agent, a human, a sampled iteration) can never make its hand impossible.
pub fn mix(probs: &[f32], k: usize, delta: f32) -> Vec<f32> {
    probs.iter().map(|p| (1.0 - delta) * p + delta / k as f32).collect()
}

/// Drops the cards played less often than `min` (mostly leftover CFR noise), never the most
/// frequent one, and rescales the rest to 1: how the agent plays a hand's strategy.
pub fn prune(probs: &mut [f32], min: f32) {
    let top = probs.iter().copied().fold(0.0, f32::max);
    probs.iter_mut().filter(|p| **p < min && **p < top).for_each(|p| *p = 0.0);
    let z: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= z);
}

/// Weight of each card (canonical id) being played by player `p` under `probs`, excluding
/// hands holding `blocked` (a card the other player just showed).
pub fn card_weights(b: &Belief, p: usize, probs: &[f32], blocked: Option<usize>) -> Vec<(usize, f64)> {
    let (t, k, cards) = (b.table(), b.state.hand_size(), b.state.cards());
    let block = blocked.map_or(0, |c| 1u64 << rank_below(b.state.unplayed, c));
    let mut w = vec![0.0f64; cards.len()];
    for (h, &r) in b.ranges[p].iter().enumerate().filter(|(h, r)| **r > 0.0 && t.masks[k][*h] & block == 0) {
        (0..k).for_each(|i| w[t.cards[k][h][i] as usize] += (r * probs[h * k + i]) as f64);
    }
    w.into_iter().enumerate().filter(|(_, w)| *w > 0.0).map(|(c, w)| (cards[c] as usize, w)).collect()
}

/// A card drawn ∝ `weights`.
pub fn sample(weights: &[(usize, f64)]) -> usize {
    let mut x = crate::rng::unit_f64() * weights.iter().map(|w| w.1).sum::<f64>();
    for &(c, w) in weights {
        x -= w;
        if x < 0.0 {
            return c;
        }
    }
    weights.last().expect("a playable card").0
}
