//! Honest opponent modelling for single-observer ISMCTS and AZ-ISMCTS.
//!
//! A single-observer tree keys every node by the public history (cards played). That has
//! two known flaws when the opponent's decisions are searched in it:
//!
//! - **The opponent sees our hand.** Every determinization carries our *true* hand, so
//!   the opponent's statistics are learned in worlds where it always answers our real
//!   cards.
//! - **The opponent's choices are averaged over its possible hands** (strategy fusion
//!   for the opponent): one node serves every hand it might hold.
//!
//! Two independent fixes ([`InfoModel`]):
//!
//! - `keyed`: opponent decisions are keyed by (public history, opponent hand): its
//!   statistics (and, in AZ, its priors) are per hand it holds. Our nodes stay keyed by the
//!   public history only.
//! - `two_sided`: iterations alternate. "Ours" iterations keep our true hand and learn only
//!   our statistics; the opponent plays from its own statistics without learning.
//!   "Theirs" iterations re-deal *our* hidden hand at the opponent's first decision from
//!   its point of view (beliefs on its observation, or uniform without a belief model) and
//!   learn only the opponent's statistics; we play from our statistics. The opponent's
//!   statistics thus never come from worlds containing our true hand.
//!
//! A player that does not learn in an iteration plays its current average strategy:
//! cards drawn with probability ∝ visits + 1 (ISMCTS) or visits + prior (AZ).

use std::collections::HashMap;

use super::belief::{BeliefModel, HandSampler};
use crate::env::encoding::encode;
use crate::env::env::BriscolaEnv;
use crate::env::utils::env_from_obs;

/// How the searcher models the opponent's information (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InfoModel {
    pub keyed: bool,
    pub two_sided: bool,
    /// The non-learning side plays ∝ visits only (no +1 / prior smoothing) once its
    /// moves have visits.
    pub sharp: bool,
}

impl InfoModel {
    /// Name suffix for agent labels, e.g. `:keyed:two`.
    pub fn label(&self) -> String {
        let mut s = String::new();
        if self.keyed {
            s.push_str(":keyed");
        }
        if self.two_sided {
            s.push_str(":two");
        }
        if self.sharp {
            s.push_str(":sharp");
        }
        s
    }
}

/// Whose statistics an iteration learns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    Both,
    Ours,
    Theirs,
}

impl Pass {
    /// The pass of iteration `i` (counted from 0) under `m`.
    pub fn of(m: InfoModel, i: usize) -> Pass {
        match (m.two_sided, i % 2) {
            (false, _) => Pass::Both,
            (true, 0) => Pass::Ours,
            (true, _) => Pass::Theirs,
        }
    }

    /// Does `mover`'s decision learn in this pass (`root`: the searcher)?
    pub fn learns(self, mover: usize, root: usize) -> bool {
        match self {
            Pass::Both => true,
            Pass::Ours => mover == root,
            Pass::Theirs => mover != root,
        }
    }
}

/// Bitmask of card ids (any id < 64).
pub(crate) fn mask(ids: impl IntoIterator<Item = u8>) -> u64 {
    ids.into_iter().fold(0, |m, c| m | 1u64 << c)
}

/// Card drawn with probability ∝ `weights` (all ≥ 0, not all 0).
pub(crate) fn draw(weights: &[f64]) -> usize {
    crate::rng::weighted_index(weights)
}

/// Re-deals the searcher's hidden cards from the opponent's point of view ("theirs"
/// iterations). Belief samplers are cached per (tree node, opponent hand): within one
/// search the opponent's observation is a function of both.
pub(crate) struct OppView<'a> {
    model: Option<&'a dyn BeliefModel>,
    eps: f64,
    cache: HashMap<(usize, u64), HandSampler>,
    pub calls: usize,
    pub hits: usize,
}

impl<'a> OppView<'a> {
    pub fn new(model: Option<&'a dyn BeliefModel>, eps: f64) -> Self {
        Self { model, eps, cache: HashMap::new(), calls: 0, hits: 0 }
    }

    /// `env` with the opponent to move (at tree node `node`, holding `opp_hand`), re-dealt
    /// from the opponent's observation: its hand and the public cards kept, ours and the
    /// deck order sampled.
    pub fn redeal(&mut self, env: &BriscolaEnv, node: usize, opp_hand: u64) -> BriscolaEnv {
        let obs = env.get_obs();
        let Some(model) = self.model else { return env_from_obs(&obs) };
        if obs.briscola_spy.is_none() {
            return env_from_obs(&obs); // deck empty: nothing hidden
        }
        self.calls += 1;
        let eps = self.eps;
        let mut hit = true;
        let s = self.cache.entry((node, opp_hand)).or_insert_with(|| {
            hit = false;
            let probs = model.beliefs(&encode(&obs)).pop().expect("one observation in, one belief out");
            HandSampler::new(&obs, &probs, eps)
        });
        if hit {
            self.hits += 1;
        }
        s.determinize(&obs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_alternate_only_when_two_sided() {
        let one = InfoModel { keyed: true, ..Default::default() };
        let two = InfoModel { two_sided: true, ..Default::default() };
        assert!((0..4).all(|i| Pass::of(one, i) == Pass::Both));
        assert_eq!((0..4).map(|i| Pass::of(two, i)).collect::<Vec<_>>(), [Pass::Ours, Pass::Theirs, Pass::Ours, Pass::Theirs]);
        assert!(Pass::Ours.learns(0, 0) && !Pass::Ours.learns(1, 0));
        assert!(!Pass::Theirs.learns(0, 0) && Pass::Theirs.learns(1, 0));
    }

    /// The re-deal keeps the opponent's hand and the public state, and never deals the
    /// opponent a card we hold in common: our cards are drawn from what it cannot see.
    #[test]
    fn redeal_keeps_the_opponents_view() {
        for seed in 0..50 {
            crate::rng::seed(seed);
            let mut env = BriscolaEnv::new();
            for _ in 0..(seed as usize % 20) {
                env.step(crate::env::player::BriscolaAction::Card0);
            }
            if env.done {
                continue;
            }
            // make it the opponent's turn of the player who searched (any player works)
            let opp = env.current_player_id;
            let before = env.get_obs();
            let mut view = OppView::new(None, 0.1);
            let d = view.redeal(&env, 0, 0);
            let after = d.get_obs();
            assert_eq!(after.current_player_id, opp);
            assert_eq!(after.player.hand, before.player.hand);
            assert_eq!(after.played_cards_history, before.played_cards_history);
            assert_eq!(after.points, before.points);
            assert_eq!(d.players[1 - opp].hand.len(), env.players[1 - opp].hand.len());
            assert_eq!(d.dealer.deck.len(), env.dealer.deck.len());
        }
    }
}
