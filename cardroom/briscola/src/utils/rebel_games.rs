//! ReBeL self-play (training examples for the value network) and a fixed set of exactly
//! solved cuts (to check the network).
//!
//! Self-play moves in public only: no real hands are dealt. Each trick, a search from the
//! current belief; the next state follows one iteration's strategy (drawn ∝ its weight in
//! the average) with probability 1 − `explore`, else one player, picked at random, plays a
//! uniformly random card it could hold. Beliefs always follow the iteration's strategy mixed
//! with `mix` uniform play. Every search but the first gives one example: the cut it started
//! after and the values the search found there (`Solver::cut_targets`).

use crate::agents::algorithms::cfr::{CutValue, RootValues, Solver, Utility, horizon};
use crate::agents::algorithms::minimax::action_values;
use crate::agents::algorithms::pbs::{Belief, HandTable, PublicState, bits, card_from_id};
use crate::agents::algorithms::rebel::{card_weights, mix, sample};
use crate::env::cards::BriscolaSuit;
use crate::env::env::BriscolaEnv;
use crate::nn::pbs::{CUT_HANDS, PUBLIC_SIZE, encode_dense};
use crate::rng;

#[derive(Clone, Copy, Debug)]
pub struct RebelConfig {
    pub iterations: usize,
    pub utility: Utility,
    pub explore: f64,
    pub mix: f32,
    /// Search to the end once this many cards are left to draw (`cfr::horizon`).
    pub end_deck: Option<usize>,
}

/// Hands whose probability, given the opponent's range, is below this share of that range
/// get no target (`Examples::push`).
pub const MIN_JOINT_MASS: f32 = 1e-4;

/// Value-network examples, dense over the `CUT_HANDS` hand ids, players in network order
/// (who leads next first).
#[derive(Default)]
pub struct Examples {
    /// [n, PUBLIC_SIZE]
    pub public: Vec<f32>,
    /// [n, 2, CUT_HANDS], each range sums to 1.
    pub ranges: Vec<f32>,
    /// [n, 4, CUT_HANDS]: result and margin of the first player's hands, then the other's.
    pub targets: Vec<f32>,
    /// [n, 2, CUT_HANDS]: the hand is possible and the other player's range allows it.
    pub mask: Vec<bool>,
    /// Number of the trick just played (1..=20).
    pub trick: Vec<u8>,
    pub game: Vec<u32>,
}

impl Examples {
    pub fn len(&self) -> usize {
        self.trick.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trick.is_empty()
    }

    /// Records the cut `pre` with the values a search found there; see `MIN_JOINT_MASS`.
    fn push(&mut self, pre: &Belief, values: &RootValues, game: u32) {
        let s = &pre.state;
        let (k, cards) = (s.hand_size(), s.cards());
        let n = self.len();
        self.public.resize((n + 1) * PUBLIC_SIZE, 0.0);
        self.ranges.resize((n + 1) * 2 * CUT_HANDS, 0.0);
        self.targets.resize((n + 1) * 4 * CUT_HANDS, 0.0);
        self.mask.resize((n + 1) * 2 * CUT_HANDS, false);
        let ranges = [pre.ranges[0].as_slice(), pre.ranges[1].as_slice()];
        let ids = encode_dense(s, k, &cards, ranges, &mut self.public[n * PUBLIC_SIZE..], &mut self.ranges[n * 2 * CUT_HANDS..]);
        let t = HandTable::get(cards.len());
        let pool = s.to_local(s.pool());
        for (i, p) in [s.leader, 1 - s.leader].into_iter().enumerate() {
            let mut mass = vec![0.0; t.len(k)];
            t.disjoint_mass(k, &pre.ranges[1 - p], &mut mass);
            // A hand the opponent's range (nearly) rules out has a value divided by a mass at
            // rounding-noise level: leave it out. True values lie in [−1, 1].
            let floor = MIN_JOINT_MASS * pre.ranges[1 - p].iter().sum::<f32>();
            for (h, &id) in ids.iter().enumerate() {
                let ok = t.masks[k][h] & !pool == 0 && mass[h] > floor;
                self.mask[(n * 2 + i) * CUT_HANDS + id] = ok;
                if ok {
                    self.targets[(n * 4 + 2 * i) * CUT_HANDS + id] = values.result[p][h].clamp(-1.0, 1.0);
                    self.targets[(n * 4 + 2 * i + 1) * CUT_HANDS + id] = values.margin[p][h].clamp(-1.0, 1.0);
                }
            }
        }
        self.trick.push(((40 - s.n()) / 2) as u8);
        self.game.push(game);
    }

    fn append(&mut self, mut o: Examples) {
        self.public.append(&mut o.public);
        self.ranges.append(&mut o.ranges);
        self.targets.append(&mut o.targets);
        self.mask.append(&mut o.mask);
        self.trick.append(&mut o.trick);
        self.game.append(&mut o.game);
    }
}

/// One self-play game; returns its examples and the number of searches.
fn game(net: &dyn CutValue, cfg: &RebelConfig, id: u32) -> (Examples, usize) {
    let mut out = Examples::default();
    let mut b = Belief::uniform(PublicState::from_env(&BriscolaEnv::new()));
    let mut pre: Option<Belief> = None;
    let mut searches = 0;
    while b.state.hand_size() > 0 {
        let mut solver = Solver::new(&b, cfg.utility, horizon(&b.state, cfg.end_deck, net));
        let policy = solver.run_sampled(cfg.iterations);
        searches += 1;
        if let Some(pre) = &pre {
            out.push(pre, &solver.cut_targets(pre), id);
        }
        let k = b.state.hand_size();
        let leader = b.state.leader;
        let explorer = (rng::unit_f64() < cfg.explore).then(|| rng::random_range(0..2));
        let play = |p: usize, probs: &[f32], blocked: Option<usize>| {
            let w = card_weights(&b, p, probs, blocked);
            if explorer == Some(p) { rng::choose(&w).expect("a playable card").0 } else { sample(&w) }
        };
        let lead_probs = mix(&policy.lead, k, cfg.mix);
        let lead = play(leader, &lead_probs, None);
        let reply_probs = mix(policy.reply(lead), k, cfg.mix);
        let reply = play(1 - leader, &reply_probs, Some(lead));
        let next = b.after_trick(lead, &lead_probs, reply, &reply_probs);
        b = next.after_draw();
        pre = Some(next);
    }
    (out, searches)
}

/// Plays `games` self-play games in parallel; game `i` is seeded from `seed` and `i`.
pub fn self_play(net: &dyn CutValue, games: usize, cfg: &RebelConfig, seed: u64) -> (Examples, usize) {
    let parts = crate::utils::par::par_map(games, |i| rng::scoped(rng::derive(seed, &[i as u64]), || game(net, cfg, i as u32)));
    let mut out = Examples::default();
    let mut searches = 0;
    for (e, s) in parts {
        out.append(e);
        searches += s;
    }
    (out, searches)
}

/// Exact targets at a cut before the last draw: afterwards nothing is hidden, so each pair
/// of hands is worth its minimax result (a monotone function of the margin, so the same
/// play is optimal for both).
pub fn exact_last_cut(pre: &Belief) -> RootValues {
    let s = &pre.state;
    let face_up = s.face_up.expect("a cut before the last draw") as usize;
    assert!(s.deck == 2 && s.draw_pending(), "a cut before the last draw");
    let (k, cards) = (s.hand_size(), s.cards());
    let t = HandTable::get(cards.len());
    let canon = |h: usize| bits(t.masks[k][h]).fold(0u64, |m, c| m | 1 << cards[c]);
    let pool = s.to_local(s.pool());
    let trump = BriscolaSuit::Ori;
    let margin0 = |hands: [u64; 2]| -> i32 {
        let hidden = s.unplayed & !(hands[0] | hands[1] | 1 << face_up);
        let mut env = BriscolaEnv::new();
        env.dealer.deck.clear();
        for p in 0..2 {
            let m = hands[p] | if p == s.leader { hidden } else { 1 << face_up };
            env.players[p].hand = bits(m).map(|c| card_from_id(c, trump)).collect();
            env.players[p].points = s.points[p];
            env.players[p].taken_cards.clear();
        }
        env.played_cards_history.clear();
        env.cards_on_table.clear();
        env.turn_counter = 18;
        env.set_turn_order(s.leader);
        env.current_player_id = s.leader;
        let best = action_values(&env).iter().map(|a| a.1).max().expect("a legal card");
        if s.leader == 0 { best } else { -best }
    };
    let len = t.len(k);
    let ok: Vec<bool> = (0..len).map(|h| t.masks[k][h] & !pool == 0).collect();
    let mut pair = vec![0i32; len * len];
    for h0 in (0..len).filter(|&h| ok[h]) {
        for h1 in (0..len).filter(|&h| ok[h] && t.masks[k][h] & t.masks[k][h0] == 0) {
            pair[h0 * len + h1] = margin0([canon(h0), canon(h1)]);
        }
    }
    let mut values = RootValues { result: [vec![0.0; len], vec![0.0; len]], margin: [vec![0.0; len], vec![0.0; len]] };
    for p in 0..2 {
        for h in (0..len).filter(|&h| ok[h]) {
            let (mut r, mut m, mut z) = (0.0f64, 0.0f64, 0.0f64);
            for g in (0..len).filter(|&g| ok[g] && t.masks[k][g] & t.masks[k][h] == 0) {
                let w = pre.ranges[1 - p][g] as f64;
                let d = if p == 0 { pair[h * len + g] } else { -pair[g * len + h] };
                r += w * d.signum() as f64;
                m += w * d as f64 / 120.0;
                z += w;
            }
            if z > 0.0 {
                values.result[p][h] = (r / z) as f32;
                values.margin[p][h] = (m / z) as f32;
            }
        }
    }
    values
}

/// `n` cuts before the last draw, from random play (so every hand stays equally likely),
/// with exact targets: a fixed check of the value network where it can be checked exactly.
pub fn exact_last_cuts(n: usize, seed: u64) -> Examples {
    let parts = crate::utils::par::par_map(n, |i| {
        rng::scoped(rng::derive(seed, &[i as u64]), || {
            let mut env = BriscolaEnv::new();
            while env.dealer.deck.len() > 2 {
                for _ in 0..2 {
                    let legal = env.get_legal_actions();
                    env.step(legal[rng::random_range(0..legal.len())]);
                }
            }
            let b = Belief::uniform(PublicState::from_env(&env));
            let k = b.state.hand_size();
            let flat = vec![1.0 / k as f32; b.table().len(k) * k];
            let w = card_weights(&b, b.state.leader, &flat, None);
            let lead = rng::choose(&w).expect("a card").0;
            let w = card_weights(&b, 1 - b.state.leader, &flat, Some(lead));
            let reply = rng::choose(&w).expect("a card").0;
            let pre = b.after_trick(lead, &flat, reply, &flat);
            let mut e = Examples::default();
            e.push(&pre, &exact_last_cut(&pre), i as u32);
            e
        })
    });
    let mut out = Examples::default();
    parts.into_iter().for_each(|e| out.append(e));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::algorithms::cfr::Cut;
    use crate::nn::pbs::hand_ids;

    struct Zero;
    impl CutValue for Zero {
        fn evaluate(&self, _: &[Cut<'_>], out: &mut [f32]) {
            out.fill(0.0);
        }
    }

    #[test]
    fn self_play_gives_one_example_per_trick_after_the_first() {
        let cfg = RebelConfig { iterations: 3, utility: Utility::win_first(0.05), explore: 0.25, mix: 0.01, end_deck: Some(crate::agents::algorithms::cfr::END_DECK) };
        let (e, searches) = self_play(&Zero, 3, &cfg, 7);
        assert_eq!(searches, 60);
        assert_eq!(e.len(), 57);
        assert_eq!(e.trick.iter().filter(|&&t| t == 1).count(), 3);
        assert_eq!(e.trick.iter().filter(|&&t| t == 19).count(), 3);
        for i in 0..e.len() {
            let r = &e.ranges[i * 2 * CUT_HANDS..(i + 1) * 2 * CUT_HANDS];
            for p in 0..2 {
                let s: f32 = r[p * CUT_HANDS..(p + 1) * CUT_HANDS].iter().sum();
                assert!((s - 1.0).abs() < 1e-3, "range sums to {}", s);
            }
            let m = &e.mask[i * 2 * CUT_HANDS..(i + 1) * 2 * CUT_HANDS];
            assert!(m.iter().filter(|&&x| x).count() >= 2);
            // the last trick's targets are real results
            if e.trick[i] == 19 {
                let t = &e.targets[i * 4 * CUT_HANDS..(i + 1) * 4 * CUT_HANDS];
                assert!(t.iter().zip(m.iter().chain(m)).any(|(v, &ok)| ok && *v != 0.0) || t.iter().all(|v| *v == 0.0));
            }
        }
        // same seed, same examples
        assert_eq!(self_play(&Zero, 3, &cfg, 7).0.targets, e.targets);
    }

    /// Hands the opponent's range all but rules out get no target, and targets stay in
    /// [−1, 1] even when the values found do not.
    #[test]
    fn ruled_out_hands_get_no_target() {
        let mut e = exact_last_cuts(1, 7);
        let mut env = BriscolaEnv::new();
        rng::seed(7);
        while env.dealer.deck.len() > 2 {
            for _ in 0..2 {
                let legal = env.get_legal_actions();
                env.step(legal[rng::random_range(0..legal.len())]);
            }
        }
        let b = Belief::uniform(PublicState::from_env(&env));
        let k3 = b.state.hand_size();
        let flat = vec![1.0 / k3 as f32; b.table().len(k3) * k3];
        let mut cards = bits(b.state.pool());
        let (lead, reply) = (cards.next().unwrap(), cards.next().unwrap());
        let mut pre = b.after_trick(lead, &flat, reply, &flat);
        let k = pre.state.hand_size();
        let t = pre.table();
        let len = t.len(k);
        // player 1 almost surely holds the first possible hand
        let pool = pre.state.to_local(pre.state.pool());
        let sure = (0..len).find(|&h| t.masks[k][h] & !pool == 0).unwrap();
        pre.ranges[1].iter_mut().enumerate().for_each(|(h, w)| *w = if h == sure { 1.0 } else { *w * 1e-7 });
        let wild = RootValues { result: [vec![7.0; len], vec![-7.0; len]], margin: [vec![3.0; len], vec![-3.0; len]] };
        e.push(&pre, &wild, 0);
        let i = e.len() - 1;
        let ids = hand_ids(&pre.state.cards(), k);
        let p0 = if pre.state.leader == 0 { 0 } else { 1 };
        let m = &e.mask[(i * 2 + p0) * CUT_HANDS..(i * 2 + p0 + 1) * CUT_HANDS];
        for h in (0..len).filter(|&h| t.masks[k][h] & !pool == 0) {
            let shares = t.masks[k][h] & t.masks[k][sure] != 0;
            assert_eq!(m[ids[h] as usize], !shares, "hand {}", h);
        }
        assert!(e.targets[i * 4 * CUT_HANDS..].iter().all(|v| v.abs() <= 1.0));
    }

    /// The exact last-draw values equal what a search to the end of the game finds there,
    /// for the result and the margin.
    #[test]
    fn exact_cut_values_match_a_full_search() {
        for seed in 0..3 {
            rng::seed(seed);
            let e = exact_last_cuts(1, seed);
            assert_eq!(e.trick, vec![17]);
            let mut env = BriscolaEnv::new();
            while env.dealer.deck.len() > 2 {
                for _ in 0..2 {
                    let legal = env.get_legal_actions();
                    env.step(legal[rng::random_range(0..legal.len())]);
                }
            }
            let mut b = Belief::uniform(PublicState::from_env(&env));
            b.ranges.iter_mut().flatten().for_each(|w| *w *= rng::unit_f64() as f32);
            let k = b.state.hand_size();
            let flat = vec![1.0 / k as f32; b.table().len(k) * k];
            let mut cards = bits(b.state.pool());
            let (lead, reply) = (cards.next().unwrap(), cards.next().unwrap());
            let pre = b.after_trick(lead, &flat, reply, &flat);
            let exact = exact_last_cut(&pre);
            let margin_only = Utility { result: 0.0, margin: 1.0 };
            let mut s = Solver::new(&pre.after_draw(), margin_only, None);
            s.run(1000);
            let found = s.cut_targets(&pre);
            for p in 0..2 {
                for (h, (&a, &b)) in exact.margin[p].iter().zip(&found.margin[p]).enumerate() {
                    assert!((a - b).abs() * 120.0 < 0.5, "margin, hand {}: {} vs {}", h, a * 120.0, b * 120.0);
                }
                for (h, (&a, &b)) in exact.result[p].iter().zip(&found.result[p]).enumerate() {
                    assert!((a - b).abs() < 0.02, "result, hand {}: {} vs {}", h, a, b);
                }
            }
            assert!(exact.result[0].iter().any(|&r| r != 0.0));
        }
    }
}
