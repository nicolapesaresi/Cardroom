//! A finished or running game as data: the deck, who started and the cards played. Enough to
//! rebuild the exact state (both hands and the deck order included) after any number of plays.

use super::cards::{BriscolaCard, BriscolaFace, BriscolaSuit};
use super::dealer::BriscolaDealer;
use super::env::BriscolaEnv;
use super::player::BriscolaAction;
use strum::IntoEnumIterator;

pub const DECK_SIZE: usize = 40;

/// Who gets which card when the players draw.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DrawRule {
    /// The trick winner draws first (`BriscolaEnv::step`): the real game.
    #[default]
    Winner,
    /// Fixed deck positions per seat (`BriscolaEnv::step_with_seat_draws`): paired matches.
    Seat,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlayRecord {
    /// The whole deck before the deal, as card ids (`BriscolaCard::id`): cards are dealt from
    /// the end, and the first one is the face-up trump.
    pub deck: Vec<u8>,
    /// The player who leads the first trick.
    pub starter: usize,
    /// Cards played, in order (card ids).
    pub plays: Vec<u8>,
    pub draws: DrawRule,
}

impl PlayRecord {
    /// A freshly shuffled deal with a random first player.
    pub fn shuffled() -> Self {
        let deck = BriscolaDealer::new().deck.iter().map(BriscolaCard::id).collect();
        Self { deck, starter: crate::rng::random_range(0..2), plays: vec![], draws: DrawRule::Winner }
    }

    /// The game after the first `ply` plays. Errors if the record is not a legal game.
    pub fn env_at(&self, ply: usize) -> Result<BriscolaEnv, String> {
        if ply > self.plays.len() {
            return Err(format!("play {ply} asked, only {} recorded", self.plays.len()));
        }
        if self.starter > 1 {
            return Err(format!("bad first player {}", self.starter));
        }
        let mut seen = [false; DECK_SIZE];
        for &id in &self.deck {
            if id as usize >= DECK_SIZE || std::mem::replace(&mut seen[id as usize], true) {
                return Err(format!("bad or repeated card {id} in the deck"));
            }
        }
        if self.deck.len() != DECK_SIZE {
            return Err(format!("{} cards in the deck", self.deck.len()));
        }
        let mut env = BriscolaEnv::new();
        env.reset_from(BriscolaDealer::deck_from_ids(&self.deck), self.starter);
        for (i, &id) in self.plays[..ply].iter().enumerate() {
            let hand = &env.players[env.current_player_id].hand;
            let slot = hand.iter().position(|c| c.id() == id).ok_or_else(|| format!("play {}: card {id} is not in hand", i + 1))?;
            let action = BriscolaAction::from_idx(slot);
            match self.draws {
                DrawRule::Winner => env.step(action),
                DrawRule::Seat => env.step_with_seat_draws(action),
            }
        }
        Ok(env)
    }
}

/// Short card name, e.g. `ori_1` (suit, face number): also the card's picture name.
pub fn card_code(id: u8) -> String {
    let card = card_from_raw(id);
    format!("{}_{}", card.suit.name().to_lowercase(), card.face.number())
}

/// Inverse of [`card_code`].
pub fn card_id(code: &str) -> Option<u8> {
    (0..DECK_SIZE as u8).find(|&id| card_code(id) == code)
}

/// The card with `BriscolaCard::id` = `id` (no trump marking).
pub(super) fn card_from_raw(id: u8) -> BriscolaCard {
    let suit = BriscolaSuit::iter().nth(id as usize / 10).expect("card id < 40");
    BriscolaCard::new(BriscolaFace::iter().nth(id as usize % 10).expect("face"), suit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(env: &mut BriscolaEnv, draws: DrawRule) -> u8 {
        let me = &env.players[env.current_player_id];
        let slot = crate::rng::random_range(0..me.hand.len());
        let id = me.hand[slot].id();
        match draws {
            DrawRule::Winner => env.step(BriscolaAction::from_idx(slot)),
            DrawRule::Seat => env.step_with_seat_draws(BriscolaAction::from_idx(slot)),
        }
        id
    }

    fn same(a: &BriscolaEnv, b: &BriscolaEnv) {
        for p in 0..2 {
            assert_eq!(a.players[p].hand, b.players[p].hand);
            assert_eq!(a.players[p].points, b.players[p].points);
            assert_eq!(a.players[p].taken_cards, b.players[p].taken_cards);
        }
        assert_eq!(a.dealer.deck, b.dealer.deck);
        assert_eq!(a.dealer.briscola_spy, b.dealer.briscola_spy);
        assert_eq!(a.cards_on_table, b.cards_on_table);
        assert_eq!(a.turn_history, b.turn_history);
        assert_eq!((a.current_player_id, a.turn_counter, a.done), (b.current_player_id, b.turn_counter, b.done));
        assert_eq!(a.result, b.result);
    }

    /// Every state of random games, rebuilt from the record, equals the one actually played.
    #[test]
    fn replays_every_ply_exactly() {
        crate::rng::seed(11);
        for g in 0..40 {
            let draws = if g % 2 == 0 { DrawRule::Winner } else { DrawRule::Seat };
            let mut record = PlayRecord { draws, ..PlayRecord::shuffled() };
            let mut env = record.env_at(0).unwrap();
            assert_eq!(env.current_player_id, record.starter);
            let mut states = vec![env.clone()];
            while !env.done {
                record.plays.push(play(&mut env, draws));
                states.push(env.clone());
            }
            assert_eq!(states.len(), DECK_SIZE + 1);
            for (ply, s) in states.iter().enumerate() {
                same(&record.env_at(ply).unwrap(), s);
            }
        }
    }

    #[test]
    fn trump_is_marked_as_in_a_new_game() {
        let env = PlayRecord::shuffled().env_at(0).unwrap();
        let trump = env.dealer.briscola;
        for c in env.dealer.deck.iter().chain(env.players.iter().flat_map(|p| &p.hand)) {
            assert_eq!(c.is_briscola, c.suit == trump);
            assert_eq!(c.rank, c.face.rank() + if c.suit == trump { 100 } else { 0 });
        }
    }

    #[test]
    fn rejects_illegal_records() {
        let good = PlayRecord::shuffled();
        let mut r = good.clone();
        r.deck[3] = r.deck[4];
        assert!(r.env_at(0).is_err(), "repeated card");
        let mut r = good.clone();
        r.deck.pop();
        assert!(r.env_at(0).is_err(), "short deck");
        let mut r = good.clone();
        r.plays.push(r.deck[0]); // the face-up trump is dealt last
        assert!(r.env_at(1).is_err(), "card not in hand");
        assert!(good.env_at(1).is_err(), "past the end");
        assert!(PlayRecord { starter: 2, ..good }.env_at(0).is_err());
    }

    #[test]
    fn card_codes_round_trip() {
        assert_eq!(card_code(0), "ori_1");
        for id in 0..DECK_SIZE as u8 {
            assert_eq!(card_id(&card_code(id)), Some(id));
            assert_eq!(card_from_raw(id).id(), id);
        }
        assert_eq!(card_id("ori_11"), None);
    }
}
