//! Cheating ISMCTS (evaluation reference only): the ISMCTS search on determinizations
//! taken from the true state.

use std::time::Instant;

use super::algorithms::budget::Budget;
use super::algorithms::infoset::InfoModel;
use super::algorithms::ismcts::{Params, Rollout, Tree, best_card, slot_of};
use crate::env::env::BriscolaEnv;
use crate::env::player::BriscolaAction;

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

