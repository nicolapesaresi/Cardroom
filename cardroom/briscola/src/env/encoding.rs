//! Network input encoding of a `BriscolaObs`, from the point of view of the player
//! to move. One function shared by training (through the Python bindings) and by
//! inference inside the Rust search.
//!
//! Layout (flat `f32`, row-major): a 40-row card table, then global features.
//! Rows are **canonical card ids**: `canonical_suit * 10 + face id`, where the
//! trump suit is always canonical suit 0 and the three other suits keep their
//! natural order as suits 1..=3. Suits are only labels in Briscola, so any
//! permutation of canonical suits 1..=3 (with the same permutation applied to the
//! policy target) is an equally valid sample: training augments over those 6.
//!
//! Everything public is captured, including the order of play: each played card
//! carries its trick index, who played it, whether it led, and who won the trick.
//! The face-up trump card is the last card dealt, so once it is drawn the deck is
//! empty and every unseen card is known to be in the opponent's hand.
//! Card points and rank are rule facts, included so permutation-invariant
//! architectures (DeepSets, transformers) see them without learning a lookup.

use super::cards::{BriscolaCard, BriscolaSuit};
use super::env::BriscolaObs;
use super::player::BriscolaAction;

pub const N_CARDS: usize = 40;
pub const N_TRICKS: usize = 20;

/// Per-card feature columns, in order.
pub const CARD_FEATURE_NAMES: [&str; CARD_FEATURES] = [
    // location (one-hot)
    "loc_my_hand", "loc_opp_hand_known", "loc_deck_face_up", "loc_unseen", "loc_played",
    // the face-up trump card under the deck (while the deck is not empty)
    "is_face_up_trump",
    // played cards only
    "played_by_me", "played_by_opp", "led", "followed", "trick_won_by_me", "trick_won_by_opp",
    "in_current_trick", "play_order",
    "trick_0", "trick_1", "trick_2", "trick_3", "trick_4", "trick_5", "trick_6", "trick_7", "trick_8", "trick_9",
    "trick_10", "trick_11", "trick_12", "trick_13", "trick_14", "trick_15", "trick_16", "trick_17", "trick_18", "trick_19",
    // card identity (static)
    "face_A", "face_2", "face_3", "face_4", "face_5", "face_6", "face_7", "face_8", "face_9", "face_10",
    "suit_trump", "suit_1", "suit_2", "suit_3",
    "points", "rank",
];
pub const CARD_FEATURES: usize = 50;

/// Global feature columns, in order.
pub const GLOBAL_FEATURE_NAMES: [&str; GLOBAL_FEATURES] = [
    "my_points", "opp_points", "deck_size", "trick_number", "i_lead",
    "my_hand_size", "opp_hand_size", "last_draw_next",
];
pub const GLOBAL_FEATURES: usize = 8;

pub const OBS_SIZE: usize = N_CARDS * CARD_FEATURES + GLOBAL_FEATURES;

mod col {
    pub const LOC_MY_HAND: usize = 0;
    pub const LOC_OPP_KNOWN: usize = 1;
    pub const LOC_DECK_FACE_UP: usize = 2;
    pub const LOC_UNSEEN: usize = 3;
    pub const LOC_PLAYED: usize = 4;
    pub const IS_FACE_UP_TRUMP: usize = 5;
    pub const BY_ME: usize = 6;
    pub const BY_OPP: usize = 7;
    pub const LED: usize = 8;
    pub const FOLLOWED: usize = 9;
    pub const WON_BY_ME: usize = 10;
    pub const WON_BY_OPP: usize = 11;
    pub const CURRENT_TRICK: usize = 12;
    pub const PLAY_ORDER: usize = 13;
    pub const TRICK: usize = 14; // 20 columns
    pub const FACE: usize = 34; // 10 columns
    pub const SUIT: usize = 44; // 4 columns
    pub const POINTS: usize = 48;
    pub const RANK: usize = 49;
}

/// Canonical suit: 0 for trump, 1..=3 for the other suits in natural order.
pub fn canonical_suit(suit: BriscolaSuit, trump: BriscolaSuit) -> u8 {
    let (s, t) = (suit.id(), trump.id());
    if s == t { 0 } else if s < t { s + 1 } else { s }
}

/// Canonical card id (0..40): `canonical_suit * 10 + face id`.
pub fn canonical_id(card: &BriscolaCard, trump: BriscolaSuit) -> u8 {
    canonical_suit(card.suit, trump) * 10 + card.face.id()
}

/// Legal moves as canonical card ids: the cards in the mover's hand.
pub fn legal_mask(obs: &BriscolaObs) -> [bool; N_CARDS] {
    let mut mask = [false; N_CARDS];
    for c in &obs.player.hand {
        mask[canonical_id(c, obs.briscola) as usize] = true;
    }
    mask
}

/// The hand slot holding canonical card `id`, or `None` if it is not in hand.
pub fn action_for(obs: &BriscolaObs, id: u8) -> Option<BriscolaAction> {
    obs.player
        .hand
        .iter()
        .position(|c| canonical_id(c, obs.briscola) == id)
        .map(BriscolaAction::from_idx)
}

/// Index (0 or 1) of the card that wins a complete trick, `first` having led.
fn trick_winner(first: &BriscolaCard, second: &BriscolaCard) -> usize {
    // same rule as `BriscolaEnv::resolve_turn`; trump ranks already carry +100
    let eff = |c: &BriscolaCard| c.rank + if c.suit == first.suit { 50 } else { 0 };
    usize::from(eff(second) > eff(first))
}

/// Encodes `obs` for the player to move into `out` (length `OBS_SIZE`).
pub fn encode_into(obs: &BriscolaObs, out: &mut [f32]) {
    assert_eq!(out.len(), OBS_SIZE, "output buffer must hold OBS_SIZE floats");
    out.fill(0.0);
    let trump = obs.briscola;
    let me = obs.current_player_id;
    let (cards, globals) = out.split_at_mut(N_CARDS * CARD_FEATURES);
    let row = |id: u8| id as usize * CARD_FEATURES;

    // static identity of every card
    for id in 0..N_CARDS {
        let r = id * CARD_FEATURES;
        let face = id % 10;
        cards[r + col::FACE + face] = 1.0;
        cards[r + col::SUIT + id / 10] = 1.0;
        // points and rank of the face, scaled to [0, 1]
        let probe = BriscolaCard::new(face_from_id(face), BriscolaSuit::Ori);
        cards[r + col::POINTS] = probe.points as f32 / 11.0;
        cards[r + col::RANK] = probe.rank as f32 / 10.0;
        cards[r + col::LOC_UNSEEN] = 1.0; // until shown otherwise below
    }

    let set_loc = |cards: &mut [f32], id: u8, loc: usize| {
        let r = row(id);
        cards[r + col::LOC_MY_HAND..=r + col::LOC_PLAYED].fill(0.0);
        cards[r + loc] = 1.0;
    };

    for c in &obs.player.hand {
        set_loc(cards, canonical_id(c, trump), col::LOC_MY_HAND);
    }

    let history = &obs.played_cards_history;
    let n_played = history.len();
    let current_trick_start = n_played - n_played % 2;
    for (i, card) in history.iter().enumerate() {
        let id = canonical_id(card, trump);
        set_loc(cards, id, col::LOC_PLAYED);
        let r = row(id);
        let trick = i / 2;
        let by_me = obs.turn_history[i] == me;
        cards[r + if by_me { col::BY_ME } else { col::BY_OPP }] = 1.0;
        cards[r + if i % 2 == 0 { col::LED } else { col::FOLLOWED }] = 1.0;
        cards[r + col::PLAY_ORDER] = i as f32 / (2 * N_TRICKS - 1) as f32;
        cards[r + col::TRICK + trick] = 1.0;
        if i >= current_trick_start {
            cards[r + col::CURRENT_TRICK] = 1.0;
        } else {
            let lead = 2 * trick;
            let winner_seat = obs.turn_history[lead + trick_winner(&history[lead], &history[lead + 1])];
            cards[r + if winner_seat == me { col::WON_BY_ME } else { col::WON_BY_OPP }] = 1.0;
        }
    }

    // The face-up trump card is visible under the deck and is the last card dealt.
    // Once the deck is empty nothing is hidden: every unseen card is in the opponent's hand.
    if let Some(face_up) = &obs.spy_in_deck() {
        let id = canonical_id(face_up, trump);
        cards[row(id) + col::IS_FACE_UP_TRUMP] = 1.0;
        set_loc(cards, id, col::LOC_DECK_FACE_UP);
    } else if obs.cards_in_deck == 0 {
        for id in 0..N_CARDS as u8 {
            if cards[row(id) + col::LOC_UNSEEN] == 1.0 {
                set_loc(cards, id, col::LOC_OPP_KNOWN);
            }
        }
    }

    let opp = 1 - me;
    let my_hand = obs.player.hand.len();
    let opp_hand = 40 - n_played - obs.cards_in_deck - my_hand;
    globals[0] = obs.points[me] as f32 / 120.0;
    globals[1] = obs.points[opp] as f32 / 120.0;
    globals[2] = obs.cards_in_deck as f32 / 40.0;
    globals[3] = (n_played / 2) as f32 / N_TRICKS as f32;
    globals[4] = f32::from(n_played.is_multiple_of(2));
    globals[5] = my_hand as f32 / 3.0;
    globals[6] = opp_hand as f32 / 3.0;
    globals[7] = f32::from(obs.cards_in_deck == 2);
}

/// Convenience wrapper around `encode_into`.
pub fn encode(obs: &BriscolaObs) -> Vec<f32> {
    let mut out = vec![0.0; OBS_SIZE];
    encode_into(obs, &mut out);
    out
}

/// The 6 orderings of the non-trump canonical suits; entry `p` maps suit `s` to `p[s]`.
pub const NON_TRUMP_PERMUTATIONS: [[u8; 4]; 6] =
    [[0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1]];

/// `card_permutation(perm)[old_id] = new_id` for a suit permutation that keeps
/// trump in place, or `None` if `perm` is not one.
pub fn card_permutation(perm: [u8; 4]) -> Option<[u8; N_CARDS]> {
    let mut sorted = perm;
    sorted.sort();
    if perm[0] != 0 || sorted != [0, 1, 2, 3] {
        return None;
    }
    Some(std::array::from_fn(|id| perm[id / 10] * 10 + (id % 10) as u8))
}

/// Relabels the non-trump suits of one encoded observation: card rows move to
/// their new ids and the suit one-hot columns follow. `perm` must be valid
/// (see `card_permutation`). The result is the encoding of the same position
/// with the suits renamed, so it is an equally valid training sample.
pub fn permute_obs(perm: [u8; 4], obs: &[f32], out: &mut [f32]) {
    let map = card_permutation(perm).expect("invalid suit permutation");
    assert!(obs.len() == OBS_SIZE && out.len() == OBS_SIZE);
    for (old, &new) in map.iter().enumerate() {
        let (src, dst) = (old * CARD_FEATURES, new as usize * CARD_FEATURES);
        out[dst..dst + CARD_FEATURES].copy_from_slice(&obs[src..src + CARD_FEATURES]);
        for s in 0..4 {
            out[dst + col::SUIT + perm[s] as usize] = obs[src + col::SUIT + s];
        }
    }
    let g = N_CARDS * CARD_FEATURES;
    out[g..].copy_from_slice(&obs[g..]);
}

fn face_from_id(id: usize) -> super::cards::BriscolaFace {
    use strum::IntoEnumIterator;
    super::cards::BriscolaFace::iter().nth(id).expect("face id < 10")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::env::BriscolaEnv;

    fn at(enc: &[f32], id: usize, c: usize) -> f32 { enc[id * CARD_FEATURES + c] }
    fn glob(enc: &[f32], g: usize) -> f32 { enc[N_CARDS * CARD_FEATURES + g] }

    /// Plays random games and checks, at every decision, that the public history
    /// and the mover's private information can be read back from the encoding.
    #[test]
    fn public_history_is_reconstructible() {
        for _ in 0..300 {
            let mut env = BriscolaEnv::new();
            while !env.done {
                let obs = env.get_obs();
                let enc = encode(&obs);
                let trump = obs.briscola;
                let me = obs.current_player_id;
                let cid = |c: &BriscolaCard| canonical_id(c, trump) as usize;

                // exactly one location per card
                for id in 0..N_CARDS {
                    let locs: f32 = (col::LOC_MY_HAND..=col::LOC_PLAYED).map(|c| at(&enc, id, c)).sum();
                    assert_eq!(locs, 1.0);
                }

                // my hand
                let mut hand: Vec<usize> = obs.player.hand.iter().map(cid).collect();
                hand.sort();
                let decoded: Vec<usize> = (0..N_CARDS).filter(|&i| at(&enc, i, col::LOC_MY_HAND) == 1.0).collect();
                assert_eq!(decoded, hand);

                // played cards, in order, with who played them and who won each trick
                let mut played: Vec<usize> = (0..N_CARDS).filter(|&i| at(&enc, i, col::LOC_PLAYED) == 1.0).collect();
                played.sort_by(|&a, &b| at(&enc, a, col::PLAY_ORDER).total_cmp(&at(&enc, b, col::PLAY_ORDER)));
                let history: Vec<usize> = obs.played_cards_history.iter().map(cid).collect();
                assert_eq!(played, history);
                for (i, &id) in played.iter().enumerate() {
                    assert_eq!(at(&enc, id, col::BY_ME) == 1.0, obs.turn_history[i] == me);
                    assert_eq!(at(&enc, id, col::LED) == 1.0, i % 2 == 0);
                    assert_eq!(at(&enc, id, col::TRICK + i / 2), 1.0);
                    // the winner of a complete trick leads the next one
                    if let Some(&next_leader) = obs.turn_history.get(2 * (i / 2) + 2) {
                        assert_eq!(at(&enc, id, col::WON_BY_ME) == 1.0, next_leader == me);
                        assert_eq!(at(&enc, id, col::WON_BY_OPP) == 1.0, next_leader != me);
                    }
                }

                // face-up trump card and the opponent's hand once the deck is empty
                let face_up: Vec<usize> = (0..N_CARDS).filter(|&i| at(&enc, i, col::IS_FACE_UP_TRUMP) == 1.0).collect();
                assert_eq!(face_up, obs.spy_in_deck().iter().map(cid).collect::<Vec<_>>());
                let opp_known: Vec<usize> = (0..N_CARDS).filter(|&i| at(&enc, i, col::LOC_OPP_KNOWN) == 1.0).collect();
                if obs.cards_in_deck == 0 {
                    let mut opp: Vec<usize> = env.players[1 - me].hand.iter().map(cid).collect();
                    opp.sort();
                    assert_eq!(opp_known, opp);
                } else {
                    assert!(opp_known.is_empty());
                }

                // globals
                assert!((glob(&enc, 0) * 120.0 - obs.points[me] as f32).abs() < 1e-4);
                assert!((glob(&enc, 1) * 120.0 - obs.points[1 - me] as f32).abs() < 1e-4);
                assert!((glob(&enc, 2) * 40.0 - obs.cards_in_deck as f32).abs() < 1e-4);
                assert_eq!(glob(&enc, 4) == 1.0, obs.cards_on_table.is_empty());
                assert!((glob(&enc, 6) * 3.0 - env.players[1 - me].hand.len() as f32).abs() < 1e-4);

                // legal mask and action mapping
                let mask = legal_mask(&obs);
                for (slot, c) in obs.player.hand.iter().enumerate() {
                    assert!(mask[cid(c)]);
                    assert_eq!(action_for(&obs, cid(c) as u8), Some(BriscolaAction::from_idx(slot)));
                }
                assert_eq!(mask.iter().filter(|&&m| m).count(), obs.player.hand.len());

                let legal = env.get_legal_actions();
                env.step(legal[crate::rng::random_range(0..legal.len())]);
            }
        }
    }

    #[test]
    fn suit_permutations_relabel_consistently() {
        let mut env = BriscolaEnv::new();
        for _ in 0..13 {
            env.step(BriscolaAction::Card0);
        }
        let obs = env.get_obs();
        let enc = encode(&obs);
        let static_cols: Vec<usize> = (col::FACE..CARD_FEATURES).collect();
        for perm in NON_TRUMP_PERMUTATIONS {
            let map = card_permutation(perm).unwrap();
            let mut out = vec![0.0; OBS_SIZE];
            permute_obs(perm, &enc, &mut out);
            for (old, &new) in map.iter().enumerate() {
                let new = new as usize;
                // dynamic features travel with the card
                for c in 0..col::FACE {
                    assert_eq!(at(&out, new, c), at(&enc, old, c));
                }
                // identity features stay with the row id
                for &c in &static_cols {
                    assert_eq!(at(&out, new, c), at(&enc, new, c));
                }
            }
            // the hand location agrees with the permuted legal mask
            let mask = legal_mask(&obs);
            for old in 0..N_CARDS {
                assert_eq!(mask[old], at(&out, map[old] as usize, col::LOC_MY_HAND) == 1.0);
            }
        }
        assert_eq!(card_permutation([0, 1, 2, 3]).unwrap(), std::array::from_fn(|i| i as u8));
        assert!(card_permutation([1, 0, 2, 3]).is_none());
        assert!(card_permutation([0, 1, 1, 3]).is_none());
    }

    #[test]
    fn trump_is_canonical_suit_zero_and_suits_stay_distinct() {
        use strum::IntoEnumIterator;
        for trump in BriscolaSuit::iter() {
            let mapped: Vec<u8> = BriscolaSuit::iter().map(|s| canonical_suit(s, trump)).collect();
            assert_eq!(canonical_suit(trump, trump), 0);
            let mut sorted = mapped.clone();
            sorted.sort();
            assert_eq!(sorted, vec![0, 1, 2, 3]);
        }
    }

    #[test]
    fn static_card_features_match_the_rules() {
        let enc = encode(&BriscolaEnv::new().get_obs());
        // canonical id 0 = ace of trump: 11 points, top rank
        assert_eq!(at(&enc, 0, col::POINTS), 1.0);
        assert_eq!(at(&enc, 0, col::RANK), 1.0);
        assert_eq!(at(&enc, 0, col::SUIT), 1.0);
        // canonical id 12 = three of the first non-trump suit
        assert_eq!(at(&enc, 12, col::POINTS), 10.0 / 11.0);
        assert_eq!(at(&enc, 12, col::SUIT + 1), 1.0);
        assert_eq!(at(&enc, 12, col::FACE + 2), 1.0);
        assert_eq!(CARD_FEATURE_NAMES.len(), CARD_FEATURES);
        assert_eq!(enc.len(), OBS_SIZE);
    }
}
