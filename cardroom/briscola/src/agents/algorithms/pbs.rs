//! Public belief states: what both players know in common, plus one **range** per player
//! (a weight for every hand it could hold). The foundation of ReBeL-style search
//! (`cfr`).
//!
//! The joint probability of two hands is `R0(h0) · R1(h1) · [h0 and h1 disjoint]`, up to a
//! constant. *When* a card was drawn does not matter: the deck is uniformly shuffled, so
//! every draw sequence compatible with the two hands is equally likely.
//!
//! Cards are canonical ids (`env::encoding`: trump is suit 0), sets of cards are bitmasks.
//! Ranges are dense vectors over **local** cards: the state's unplayed cards in increasing
//! id order, so late tricks use small vectors. Hands are numbered by [`HandTable`].

use std::sync::OnceLock;

use crate::env::cards::{BriscolaCard, BriscolaFace, BriscolaSuit};
use crate::env::encoding::{N_CARDS, canonical_id};
use crate::env::env::BriscolaEnv;
use strum::IntoEnumIterator;

pub const MAX_HAND: usize = 3;
const NO_HAND: u16 = u16::MAX;

pub fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            c
        })
    })
}

/// Number of set bits of `m` below bit `c`.
pub fn rank_below(m: u64, c: usize) -> usize {
    (m & ((1u64 << c) - 1)).count_ones() as usize
}

/// All hands of 0..=3 cards out of `n` local cards, numbered in colexicographic order.
pub struct HandTable {
    pub n: usize,
    /// `masks[k][h]`: the cards of hand `h` of size `k`.
    pub masks: [Vec<u64>; MAX_HAND + 1],
    /// The same cards as a list, in increasing order (first `k` entries).
    pub cards: [Vec<[u8; MAX_HAND]>; MAX_HAND + 1],
    /// `without[k][h][i]`: the hand of size `k − 1` left after removing the `i`-th card.
    pub without: [Vec<[u16; MAX_HAND]>; MAX_HAND + 1],
    /// `with[k][h · n + c]`: the hand of size `k + 1` after adding card `c`.
    with: [Vec<u16>; MAX_HAND],
}

impl HandTable {
    /// The (shared, lazily built) table for `n` cards.
    pub fn get(n: usize) -> &'static HandTable {
        static TABLES: [OnceLock<HandTable>; N_CARDS + 1] = [const { OnceLock::new() }; N_CARDS + 1];
        TABLES[n].get_or_init(|| HandTable::build(n))
    }

    fn build(n: usize) -> Self {
        let mut cards: [Vec<[u8; MAX_HAND]>; MAX_HAND + 1] = Default::default();
        cards[0].push([0; 3]);
        for c in 0..n as u8 {
            cards[1].push([c, 0, 0]);
            for b in 0..c {
                cards[2].push([b, c, 0]);
            }
        }
        for c in 0..n as u8 {
            for b in 0..c {
                for a in 0..b {
                    cards[3].push([a, b, c]);
                }
            }
        }
        let masks: [Vec<u64>; MAX_HAND + 1] =
            std::array::from_fn(|k| cards[k].iter().map(|h| h[..k].iter().fold(0, |m, &c| m | 1 << c)).collect());
        let mut without: [Vec<[u16; MAX_HAND]>; MAX_HAND + 1] = Default::default();
        let mut with: [Vec<u16>; MAX_HAND] = std::array::from_fn(|k| vec![NO_HAND; masks[k].len() * n]);
        for k in 1..=MAX_HAND {
            for (h, &m) in masks[k].iter().enumerate() {
                let mut w = [NO_HAND; MAX_HAND];
                for i in 0..k {
                    let c = cards[k][h][i] as usize;
                    let g = Self::index(m & !(1 << c));
                    w[i] = g as u16;
                    with[k - 1][g * n + c] = h as u16;
                }
                without[k].push(w);
            }
        }
        Self { n, masks, cards, without, with }
    }

    /// The number of a hand among the hands of its size.
    pub fn index(mask: u64) -> usize {
        bits(mask)
            .enumerate()
            .map(|(i, c)| match i {
                0 => c,
                1 => c * c.saturating_sub(1) / 2,
                _ => c * c.saturating_sub(1) * c.saturating_sub(2) / 6,
            })
            .sum()
    }

    pub fn len(&self, k: usize) -> usize {
        self.masks[k].len()
    }

    /// Hand `g` (size `k`) plus card `c`, which it must not hold.
    pub fn add(&self, k: usize, g: usize, c: usize) -> usize {
        let h = self.with[k][g * self.n + c];
        debug_assert_ne!(h, NO_HAND);
        h as usize
    }

    /// For every hand of size `k`, the total weight in `range` of the hands disjoint from it.
    pub fn disjoint_mass(&self, k: usize, range: &[f32], out: &mut [f32]) {
        if k == 2 {
            return self.disjoint_mass_pairs(range, out);
        }
        let mut total = 0.0f64;
        let mut one = [0.0f64; N_CARDS];
        let mut two = vec![0.0f64; if k == 3 { self.len(2) } else { 0 }];
        for (h, &w) in range.iter().enumerate().filter(|(_, w)| **w != 0.0) {
            let w = w as f64;
            total += w;
            for i in 0..k {
                one[self.cards[k][h][i] as usize] += w;
                if k == 3 {
                    two[self.without[3][h][i] as usize] += w;
                }
            }
        }
        for (h, o) in out.iter_mut().enumerate() {
            // inclusion–exclusion over the shared cards
            let mut m = total;
            for i in 0..k {
                m -= one[self.cards[k][h][i] as usize];
                if k == 3 {
                    m += two[self.without[3][h][i] as usize];
                }
            }
            match k {
                2 => m += range[h] as f64,
                3 => m -= range[h] as f64,
                _ => {}
            }
            // cancellation noise must not look like mass
            *o = if m > total * 1e-9 { m as f32 } else { 0.0 };
        }
    }

    /// `disjoint_mass` for two-card hands, the hot case of a search (every cut, every
    /// iteration). Pairs are ordered by their higher card, so each row `(0..hi, hi)` is
    /// contiguous and the loops vectorize.
    fn disjoint_mass_pairs(&self, range: &[f32], out: &mut [f32]) {
        let mut one = [0.0f64; N_CARDS];
        let row = |hi: usize| hi * (hi - 1) / 2..hi * (hi + 1) / 2;
        for hi in 1..self.n {
            let mut sum = 0.0;
            for (o, &w) in one[..hi].iter_mut().zip(&range[row(hi)]) {
                *o += w as f64;
                sum += w as f64;
            }
            one[hi] += sum;
        }
        let total = one.iter().sum::<f64>() / 2.0;
        for hi in 1..self.n {
            let rest = total - one[hi];
            for ((o, &w), &lo) in out[row(hi)].iter_mut().zip(&range[row(hi)]).zip(&one[..hi]) {
                let m = rest - lo + w as f64;
                *o = if m > total * 1e-9 { m as f32 } else { 0.0 };
            }
        }
    }
}

fn rules() -> &'static [(i32, i32); 10] {
    static RULES: OnceLock<[(i32, i32); 10]> = OnceLock::new();
    RULES.get_or_init(|| {
        let mut r = [(0, 0); 10];
        for f in BriscolaFace::iter() {
            let c = BriscolaCard::new(f, BriscolaSuit::Ori);
            r[f.id() as usize] = (c.rank, c.points);
        }
        r
    })
}

pub fn card_points(id: usize) -> i32 {
    rules()[id % 10].1
}

/// The card with canonical id `id` when `trump` is the trump suit (inverse of
/// `encoding::canonical_id`), with its trump flag and rank.
pub fn card_from_id(id: usize, trump: BriscolaSuit) -> BriscolaCard {
    let face = BriscolaFace::iter().nth(id % 10).expect("face id < 10");
    let (s, t) = ((id / 10) as u8, trump.id());
    let natural = if s == 0 { t } else if s <= t { s - 1 } else { s };
    let suit = BriscolaSuit::iter().nth(natural as usize).expect("suit id < 4");
    let mut card = BriscolaCard::new(face, suit);
    if suit == trump {
        card.set_briscola();
        card.rank += 100;
    }
    card
}

/// Whether `reply` beats `lead` (canonical ids).
pub fn reply_wins(lead: usize, reply: usize) -> bool {
    if lead / 10 == reply / 10 { rules()[reply % 10].0 > rules()[lead % 10].0 } else { reply / 10 == 0 }
}

/// Everything public between two tricks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicState {
    /// Cards not played yet, the face-up trump included.
    pub unplayed: u64,
    /// The face-up trump while it lies under the deck.
    pub face_up: Option<u8>,
    /// Cards left to draw, the face-up trump included.
    pub deck: usize,
    pub points: [i32; 2],
    /// Who leads the next trick (and draws first).
    pub leader: usize,
}

impl PublicState {
    /// The public part of `env`, which must be between two tricks.
    pub fn from_env(env: &BriscolaEnv) -> Self {
        assert!(env.cards_on_table.is_empty(), "public states are taken between tricks");
        let trump = env.dealer.briscola;
        let played = env.played_cards_history.iter().fold(0u64, |m, c| m | 1 << canonical_id(c, trump));
        Self {
            unplayed: !played & ((1u64 << N_CARDS) - 1),
            face_up: env.dealer.deck.first().map(|c| canonical_id(c, trump)),
            deck: env.dealer.deck.len(),
            points: [env.players[0].points, env.players[1].points],
            leader: env.current_player_id,
        }
    }

    pub fn n(&self) -> usize {
        self.unplayed.count_ones() as usize
    }

    /// Cards per hand (both players hold the same number between tricks).
    pub fn hand_size(&self) -> usize {
        (self.n() - self.deck) / 2
    }

    /// Cards a hand can hold.
    pub fn pool(&self) -> u64 {
        self.unplayed & !self.face_up.map_or(0, |c| 1 << c)
    }

    /// A trick was played and the cards replacing it are not drawn yet.
    pub fn draw_pending(&self) -> bool {
        self.deck > 0 && self.hand_size() < MAX_HAND
    }

    /// The state after the leader plays `lead` and the other player `reply`, before drawing.
    pub fn after_trick(&self, lead: usize, reply: usize) -> Self {
        let mut s = *self;
        s.unplayed &= !(1 << lead | 1 << reply);
        s.leader = if reply_wins(lead, reply) { 1 - self.leader } else { self.leader };
        s.points[s.leader] += card_points(lead) + card_points(reply);
        s
    }

    /// The state after both players draw (unchanged if the deck is empty).
    pub fn after_draw(&self) -> Self {
        let mut s = *self;
        if self.draw_pending() {
            s.deck -= 2;
            if s.deck == 0 {
                s.face_up = None;
            }
        }
        s
    }

    /// Canonical ids of the local cards.
    pub fn cards(&self) -> Vec<u8> {
        bits(self.unplayed).map(|c| c as u8).collect()
    }

    /// A set of canonical ids as local cards.
    pub fn to_local(&self, cards: u64) -> u64 {
        bits(cards).fold(0, |m, c| m | 1 << rank_below(self.unplayed, c))
    }
}

/// How hands change between two tricks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    /// Deck empty.
    None,
    /// Each player gets a uniformly random hidden card.
    Hidden,
    /// Last draw: the trick winner gets the last hidden card, the other player the face-up
    /// trump (this local card).
    Last { face_up: usize },
}

impl Draw {
    /// The draw pending in `s`; `layout` numbers the local cards.
    pub fn pending(s: &PublicState, layout: &PublicState) -> Self {
        match s.face_up {
            Some(f) if s.draw_pending() && s.deck == 2 => {
                Draw::Last { face_up: rank_below(layout.unplayed, f as usize) }
            }
            Some(_) if s.draw_pending() => Draw::Hidden,
            _ => Draw::None,
        }
    }

    /// Hand size after the draw.
    pub fn grow(&self, k: usize) -> usize {
        if *self == Draw::None { k } else { k + 1 }
    }

    /// Probability of each pair of drawn cards, given both hands: `pool` (local) holds both
    /// hands of `k` cards and the hidden deck.
    pub fn pair_prob(&self, pool: u64, k: usize) -> f32 {
        if *self == Draw::Hidden {
            let hidden = pool.count_ones() as usize - 2 * k;
            1.0 / (hidden * (hidden - 1)) as f32
        } else {
            1.0
        }
    }

    /// Moves a range over the draw. `winner`: whether this player won the trick.
    pub fn push(&self, t: &HandTable, k: usize, pool: u64, winner: bool, range: &[f32], out: &mut [f32]) {
        if *self == Draw::None {
            out.copy_from_slice(range);
            return;
        }
        out.fill(0.0);
        for (g, &w) in range.iter().enumerate().filter(|(_, w)| **w != 0.0) {
            match *self {
                Draw::Last { face_up } if !winner => out[t.add(k, g, face_up)] += w,
                _ => bits(pool & !t.masks[k][g]).for_each(|c| out[t.add(k, g, c)] += w),
            }
        }
    }

    /// The adjoint of [`push`](Self::push): counterfactual values after the draw → before it.
    pub fn pull(&self, t: &HandTable, k: usize, pool: u64, winner: bool, values: &[f32], out: &mut [f32]) {
        if *self == Draw::None {
            out.copy_from_slice(values);
            return;
        }
        let p = self.pair_prob(pool, k);
        for (g, o) in out.iter_mut().enumerate() {
            let m = t.masks[k][g];
            *o = if m & !pool != 0 {
                0.0
            } else {
                match *self {
                    Draw::Last { face_up } if !winner => values[t.add(k, g, face_up)],
                    _ => p * bits(pool & !m).map(|c| values[t.add(k, g, c)]).sum::<f32>(),
                }
            };
        }
    }
}

/// A public state with both players' ranges over its hands.
#[derive(Clone, Debug)]
pub struct Belief {
    pub state: PublicState,
    /// Weights over the hands of `state.hand_size()` local cards; not normalized.
    pub ranges: [Vec<f32>; 2],
}

impl Belief {
    /// Every hand equally likely (the belief right after the deal).
    pub fn uniform(state: PublicState) -> Self {
        let (t, k, pool) = (HandTable::get(state.n()), state.hand_size(), state.to_local(state.pool()));
        let r: Vec<f32> = t.masks[k].iter().map(|m| f32::from(m & !pool == 0)).collect();
        Self { state, ranges: [r.clone(), r] }
    }

    pub fn table(&self) -> &'static HandTable {
        HandTable::get(self.state.n())
    }

    /// Total weight of all pairs of disjoint hands.
    pub fn mass(&self) -> f64 {
        let k = self.state.hand_size();
        let mut opp = vec![0.0; self.ranges[0].len()];
        self.table().disjoint_mass(k, &self.ranges[1], &mut opp);
        self.ranges[0].iter().zip(&opp).map(|(a, b)| *a as f64 * *b as f64).sum()
    }

    /// The belief after a trick (canonical ids), before the draw. Strategies are laid out as
    /// `[hand · hand_size + i]`: the probability of playing the hand's `i`-th card, for the
    /// leader and for the other player's reply to `lead`.
    pub fn after_trick(&self, lead: usize, lead_probs: &[f32], reply: usize, reply_probs: &[f32]) -> Self {
        let (old, k) = (self.table(), self.state.hand_size());
        let state = self.state.after_trick(lead, reply);
        let new = HandTable::get(state.n());
        let local = |c: usize| rank_below(self.state.unplayed, c);
        let to_old: Vec<usize> = bits(state.unplayed).map(local).collect();
        let play = |range: &[f32], card: usize, probs: &[f32]| -> Vec<f32> {
            let mut out: Vec<f32> = (0..new.len(k - 1))
                .map(|g| {
                    let rest = new.cards[k - 1][g][..k - 1].iter().fold(0u64, |m, &c| m | 1 << to_old[c as usize]);
                    let h = HandTable::index(rest | 1 << card);
                    debug_assert_eq!(old.masks[k][h], rest | 1 << card);
                    range[h] * probs[h * k + rank_below(rest, card)]
                })
                .collect();
            normalize(&mut out);
            out
        };
        let l = self.state.leader;
        let leader = play(&self.ranges[l], local(lead), lead_probs);
        let other = play(&self.ranges[1 - l], local(reply), reply_probs);
        Self { state, ranges: if l == 0 { [leader, other] } else { [other, leader] } }
    }

    /// The belief after the pending draw (unchanged if there is none).
    pub fn after_draw(&self) -> Self {
        let (t, k) = (self.table(), self.state.hand_size());
        let draw = Draw::pending(&self.state, &self.state);
        let pool = self.state.to_local(self.state.pool());
        let ranges = std::array::from_fn(|p| {
            let mut out = vec![0.0; t.len(draw.grow(k))];
            draw.push(t, k, pool, p == self.state.leader, &self.ranges[p], &mut out);
            normalize(&mut out);
            out
        });
        Self { state: self.state.after_draw(), ranges }
    }
}

fn normalize(w: &mut [f32]) {
    let z: f64 = w.iter().map(|x| *x as f64).sum();
    if z > 0.0 {
        w.iter_mut().for_each(|x| *x = (*x as f64 / z) as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::belief::posterior::{Emission, PolicyFilter};
    use crate::env::encoding::{OBS_SIZE, encode_into};
    use crate::env::player::BriscolaAction;
    use crate::nn::{Eval, Evaluator};

    #[test]
    fn card_ids_round_trip() {
        for trump in BriscolaSuit::iter() {
            for id in 0..N_CARDS {
                let c = card_from_id(id, trump);
                assert_eq!(canonical_id(&c, trump) as usize, id);
                assert_eq!(c.is_briscola, id < 10);
            }
        }
    }

    #[test]
    fn hand_tables_are_consistent() {
        for n in [1, 2, 3, 6, 11, 40] {
            let t = HandTable::get(n);
            for k in 0..=MAX_HAND {
                for (h, &m) in t.masks[k].iter().enumerate() {
                    assert_eq!(m.count_ones() as usize, k);
                    assert_eq!(HandTable::index(m), h);
                    for i in 0..k {
                        let (c, g) = (t.cards[k][h][i] as usize, t.without[k][h][i] as usize);
                        assert_eq!(t.masks[k - 1][g], m & !(1 << c));
                        assert_eq!(t.add(k - 1, g, c), h);
                    }
                }
            }
        }
        assert_eq!(HandTable::get(40).len(3), 9880);
    }

    #[test]
    fn disjoint_mass_matches_brute_force() {
        crate::rng::seed(1);
        let t = HandTable::get(9);
        for k in 0..=MAX_HAND {
            let r: Vec<f32> = (0..t.len(k)).map(|_| crate::rng::unit_f64() as f32).collect();
            let mut out = vec![0.0; r.len()];
            t.disjoint_mass(k, &r, &mut out);
            for (h, &m) in t.masks[k].iter().enumerate() {
                let want: f32 = (0..r.len()).filter(|&g| t.masks[k][g] & m == 0).map(|g| r[g]).sum();
                assert!((out[h] - want).abs() < 1e-4, "k {} hand {}: {} vs {}", k, h, out[h], want);
            }
        }
    }

    #[test]
    fn public_states_follow_the_engine() {
        for seed in 0..200 {
            crate::rng::seed(seed);
            let mut env = BriscolaEnv::new();
            let trump = env.dealer.briscola;
            let mut s = PublicState::from_env(&env);
            while !env.done {
                let mut cards = [0; 2];
                for c in &mut cards {
                    let legal = env.get_legal_actions();
                    let a = *crate::rng::choose(&legal).unwrap();
                    *c = canonical_id(&env.players[env.current_player_id].hand[a.idx()], trump) as usize;
                    env.step(a);
                }
                s = s.after_trick(cards[0], cards[1]).after_draw();
                assert_eq!(s, PublicState::from_env(&env));
                assert_eq!(s.hand_size(), env.players[0].hand.len());
            }
        }
    }

    /// An arbitrary but fixed policy: logits are a hash of the whole observation.
    struct Hashed;
    impl Evaluator for Hashed {
        fn evaluate_batch(&self, obs: &[f32]) -> Vec<Eval> {
            obs.chunks(OBS_SIZE)
                .map(|o| {
                    let h = o.iter().fold(7u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3));
                    let action = std::array::from_fn(|c| (crate::rng::derive(h, &[c as u64]) % 1000) as f32 / 250.0);
                    Eval { action, wdl: [0.3, 0.4, 0.3], margin: 0.0 }
                })
                .collect()
        }
    }

    /// The policy of the player to move for every hand it could hold, in `Belief` layout.
    fn strategy(b: &Belief, env: &BriscolaEnv, deck: &[BriscolaCard; N_CARDS], net: &dyn Evaluator) -> Vec<f32> {
        let (t, k, ids) = (b.table(), b.state.hand_size(), b.state.cards());
        let base = env.get_obs();
        let mut out = vec![0.0; t.len(k) * k];
        for h in 0..t.len(k) {
            let hand: Vec<usize> = t.cards[k][h][..k].iter().map(|&c| ids[c as usize] as usize).collect();
            let mut o = base.clone();
            o.player.hand = hand.iter().map(|&c| deck[c]).collect();
            let mut x = vec![0.0; OBS_SIZE];
            encode_into(&o, &mut x);
            let p = net.evaluate(&x).policy(&std::array::from_fn(|c| hand.contains(&c)));
            hand.iter().enumerate().for_each(|(i, &c)| out[h * k + i] = p[c]);
        }
        out
    }

    /// Each player's view of the public belief (its own hand known) must equal the exact
    /// private posterior of `PolicyFilter`, hand by hand, through every draw.
    #[test]
    fn beliefs_match_the_private_posterior() {
        crate::rng::seed(3);
        let mut env = BriscolaEnv::new();
        let trump = env.dealer.briscola;
        let mut deck = [env.dealer.deck[0]; N_CARDS];
        for c in env.dealer.deck.iter().chain(env.players.iter().flat_map(|p| p.hand.iter())) {
            deck[canonical_id(c, trump) as usize] = *c;
        }
        let models = vec![Emission { tau: 1.0, eps: 0.0 }];
        let mut filters = [PolicyFilter::new(&env, 0, models.clone()), PolicyFilter::new(&env, 1, models)];
        let mut b = Belief::uniform(PublicState::from_env(&env));
        let mut compared = 0;
        while !env.done {
            for (me, f) in filters.iter().enumerate().filter(|(_, f)| !f.done) {
                let mine = env.players[me].hand.iter().fold(0u64, |m, c| m | 1 << canonical_id(c, trump));
                let (t, k, ids) = (b.table(), b.state.hand_size(), b.state.cards());
                let mine = b.state.to_local(mine);
                let r = &b.ranges[1 - me];
                let z: f64 = (0..r.len()).filter(|&h| t.masks[k][h] & mine == 0).map(|h| r[h] as f64).sum();
                for h in (0..r.len()).filter(|&h| t.masks[k][h] & mine == 0) {
                    let hand = t.cards[k][h][..k].iter().fold(0u64, |m, &c| m | 1 << ids[c as usize]);
                    let (got, want) = (r[h] as f64 / z, f.weight_of(hand, 0));
                    assert!((got - want).abs() < 1e-5 * (1.0 + 100.0 * want), "{} vs {}", got, want);
                    compared += 1;
                }
            }
            let mut played = vec![];
            for _ in 0..2 {
                let probs = strategy(&b, &env, &deck, &Hashed);
                let me = env.current_player_id;
                let a = BriscolaAction::from_idx(crate::rng::random_range(0..env.players[me].hand.len()));
                let card = env.players[me].hand[a.idx()];
                filters[1 - me].observe_opp_move(&env, &card, &Hashed);
                env.step(a);
                played.push((canonical_id(&card, trump) as usize, probs));
            }
            if !env.done && env.turn_counter <= 18 {
                filters.iter_mut().for_each(|f| f.observe_draws(&env));
            }
            b = b.after_trick(played[0].0, &played[0].1, played[1].0, &played[1].1).after_draw();
        }
        assert!(compared > 50_000, "only {} hands compared", compared);
    }
}
