use super::generic::BriscolaAgent;
use crate::env::cards::{BriscolaCard, BriscolaSuit};
use crate::env::env::{BriscolaEnv, BriscolaObs};
use crate::env::player::BriscolaAction;
use crate::env::utils::env_from_obs;
use crate::agents::algorithms::minimax::minimax;

/// Agent that plays under rigid rules: take carichi if you can, otherwise play lower ranked card.
/// Switches to Minimax for last three cards
pub struct BotAgent {
    name: String,
}

impl Default for BotAgent {
    fn default() -> Self {
        Self { name: "Bot".to_string() }
    }
}
impl BotAgent {
    pub fn new(name:String) -> Self {
        Self { name }
    }

    fn card_sort_key(card: &BriscolaCard, card_on_table: &BriscolaCard, briscola_suit: BriscolaSuit) -> (i32, i32) {
        // scenario 1: card on table is not briscola and has no points
        if card_on_table.suit != briscola_suit && card_on_table.points < 10 {
            if card.suit == card_on_table.suit && card.rank > card_on_table.rank && card.points > 0 {
                return (0, -card.rank);
            } else if card.suit != briscola_suit && card.points == 0 {
                return (1, -card.rank);
            } else if card.suit == briscola_suit {
                return (2, card.rank);
            } else {
                return (3, card.rank);
            }
        }
        // scenario 2: card on table is not briscola but has points
        if card_on_table.suit != briscola_suit && card_on_table.points >= 10 {
            if card.suit == card_on_table.suit && card.rank > card_on_table.rank {
                return (0, -card.rank);
            } else if card.suit == briscola_suit {
                return (1, card.rank);
            } else {
                return (2, card.rank);
            }
        }
        // scenario 3: card on table is briscola
        if card.points == 0 {
            (0, card.rank)
        } else if card.rank > card_on_table.rank {
            (1, card.rank)
        } else {
            (2, card.rank)
        }
    }

    fn bot_select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        Self::rule_action(&env_from_obs(&obs))
    }

    /// The rule-based move for the player to act (never minimax), read from a
    /// full state. Only that player's hand, the table and the trump are used.
    pub fn rule_action(env: &BriscolaEnv) -> BriscolaAction {
        let legal_actions = env.get_legal_actions();
        let hand = &env.players[env.current_player_id].hand;
        let briscola_suit = env.dealer.briscola;

        if env.cards_on_table.is_empty() {
            let best_idx = legal_actions.iter()
                .min_by_key(|a| {
                    let card = &hand[a.idx()];
                    (card.points, card.rank)
                })
                .unwrap();
            return *best_idx;
        }

        let card_on_table = &env.cards_on_table[0];
        let best_idx = legal_actions.iter()
            .min_by_key(|a| Self::card_sort_key(&hand[a.idx()], card_on_table, briscola_suit))
            .unwrap();
        *best_idx
    }
}


impl BriscolaAgent for BotAgent {
    fn name(&self) -> &str { &self.name }

    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        if obs.cards_in_deck == 0 {
            minimax(obs)
        } else {
            self.bot_select_action(obs)
        }
    }
}