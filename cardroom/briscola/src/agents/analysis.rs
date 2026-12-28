//! What ReBeL thinks of a recorded game, decision by decision (the Godot lab).
//!
//! One search per trick, like `agents::rebel`, but it serves both seats and any players: the
//! real hands only pick what is read from the search, they never enter it. Every number is
//! what that seat could know at the time.
//!
//! A player's range is updated with ReBeL's strategy mixed with a little uniform play: a
//! recorded player may do what ReBeL never would, and its real hand must not become
//! impossible. A seat ReBeL itself played (`Analyzer::rebel_seat`) is not mixed, as in the
//! agent, so its numbers are exactly those it played by; mixing it can move the values of
//! unusual positions by tens of points.

use std::collections::HashMap;
use std::sync::Arc;

use super::algorithms::cfr::{CutValue, END_DECK, Solver, TrickPolicy, Utility, horizon};
use super::algorithms::pbs::{Belief, HandTable, PublicState, bits, card_from_id};
use super::algorithms::rebel::{mix, prune};
use super::rebel::RebelAgent;
use crate::env::cards::BriscolaSuit;
use crate::env::encoding::canonical_id;
use crate::env::env::BriscolaEnv;
use crate::env::record::PlayRecord;

/// Likeliest hands listed per seat.
const TOP_HANDS: usize = 5;

/// Expected final result (+1 win, 0 draw, −1 loss) and point margin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Value {
    pub result: f32,
    pub margin: f32,
}

/// One card of the player to move. Cards are `BriscolaCard::id`s throughout.
#[derive(Clone, Debug)]
pub struct CardView {
    pub card: u8,
    /// If it is played now.
    pub value: Value,
    /// How often ReBeL plays it with this hand.
    pub frequency: f32,
}

/// A position as one seat sees it.
#[derive(Clone, Debug)]
pub struct SeatView {
    pub value: Value,
    /// Probability that the other player holds each card (those above 0).
    pub holds: Vec<(u8, f32)>,
    /// The other player's likeliest hands.
    pub hands: Vec<(Vec<u8>, f32)>,
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub actor: usize,
    pub cards: Vec<CardView>,
    pub seats: [SeatView; 2],
    /// When leading: for each card in hand, the replies the leader should expect.
    pub replies: Vec<(u8, Vec<(u8, f32)>)>,
}

/// A trick's decisions: the lead, and the reply to each card the leader could have led.
#[derive(Debug)]
pub struct TrickView {
    pub lead: Decision,
    pub replies: Vec<(u8, Decision)>,
}

struct Searched {
    belief: Belief,
    policy: TrickPolicy,
    view: Arc<TrickView>,
}

pub struct Analyzer {
    net: Arc<dyn CutValue>,
    iterations: usize,
    utility: Utility,
    /// The seat played by a `RebelAgent` with the same network and settings, if any.
    rebel_seat: Option<usize>,
    /// Tricks searched in the current deal, by the cards played before them.
    tricks: HashMap<Vec<u8>, Arc<Searched>>,
    deal: (Vec<u8>, usize),
}

/// Searches kept before starting afresh (up to a few MB each): some ten lines of one deal.
const MAX_TRICKS: usize = 200;

impl Analyzer {
    pub fn new(net: Arc<dyn CutValue>, iterations: usize, margin_weight: f32) -> Self {
        Self {
            net,
            iterations,
            utility: Utility::win_first(margin_weight),
            rebel_seat: None,
            tricks: HashMap::new(),
            deal: (vec![], 0),
        }
    }

    pub fn set_rebel_seat(&mut self, seat: Option<usize>) {
        if self.rebel_seat != seat {
            self.rebel_seat = seat;
            self.tricks.clear();
        }
    }

    /// Trick `t` (0-based) of the game, whose earlier tricks must be complete. Each search
    /// needs the one before; all are kept until another deal is asked for, so going on, back
    /// or down another line of the same deal only searches what is new.
    pub fn trick(&mut self, record: &PlayRecord, t: usize) -> Result<Arc<TrickView>, String> {
        if self.deal != (record.deck.clone(), record.starter) || self.tricks.len() >= MAX_TRICKS {
            self.tricks.clear();
            self.deal = (record.deck.clone(), record.starter);
        }
        Ok(self.search(record, t)?.view.clone())
    }

    fn search(&mut self, record: &PlayRecord, t: usize) -> Result<Arc<Searched>, String> {
        let env = record.env_at(2 * t)?;
        if env.done {
            return Err("the game is over".into());
        }
        let key = &record.plays[..2 * t];
        if let Some(s) = self.tricks.get(key) {
            return Ok(s.clone());
        }
        let trump = env.dealer.briscola;
        let belief = if t == 0 {
            Belief::uniform(PublicState::from_env(&env))
        } else {
            let prev = self.search(record, t - 1)?;
            let id = |i: usize| canonical_id(&env.played_cards_history[i], trump) as usize;
            let (lead, reply) = (id(2 * t - 2), id(2 * t - 1));
            let (k, leader) = (prev.belief.state.hand_size(), prev.belief.state.leader);
            let next = |unmixed: Option<usize>| {
                let probs = |p: usize, s: &[f32]| if unmixed == Some(p) { s.to_vec() } else { mix(s, k, RebelAgent::DEFAULT_MIX) };
                let (lead_probs, reply_probs) = (probs(leader, &prev.policy.lead), probs(1 - leader, prev.policy.reply(lead)));
                prev.belief.after_trick(lead, &lead_probs, reply, &reply_probs).after_draw()
            };
            let exact = next(self.rebel_seat);
            // another line of the game can hold a card the agent would never have played
            let possible = self.rebel_seat.is_none_or(|p| {
                let hand = env.players[p].hand.iter().fold(0, |m, c| m | 1 << canonical_id(c, trump));
                exact.ranges[p][HandTable::index(exact.state.to_local(hand))] > 0.0
            });
            if possible { exact } else { next(None) }
        };
        debug_assert_eq!(belief.state, PublicState::from_env(&env));
        let mut solver = Solver::new(&belief, self.utility, horizon(&belief.state, Some(END_DECK), self.net.as_ref()));
        solver.run(self.iterations);
        let policy = solver.average_policy();
        let view = Arc::new(view(&mut solver, &policy, &belief.state, &env));
        let searched = Arc::new(Searched { belief, policy, view });
        self.tricks.insert(key.to_vec(), searched.clone());
        Ok(searched)
    }
}

/// Reads the trick's decisions off a finished search, for the hands in `env`.
fn view(solver: &mut Solver, policy: &TrickPolicy, state: &PublicState, env: &BriscolaEnv) -> TrickView {
    let trump = env.dealer.briscola;
    let hands: [u64; 2] = std::array::from_fn(|p| env.players[p].hand.iter().fold(0, |m, c| m | 1 << canonical_id(c, trump)));
    let leader = state.leader;
    let leads: Vec<usize> = bits(hands[leader]).collect();
    // what each decision looks like: the lead, then the reply to each possible lead
    let spots: Vec<(Option<usize>, [u64; 2])> = std::iter::once((None, hands))
        .chain(leads.iter().map(|&c| {
            let mut h = hands;
            h[leader] &= !(1 << c);
            (Some(c), h)
        }))
        .collect();

    // both parts of the value need their own pass over the tree
    let mut pass = |utility: Utility| -> Vec<(Vec<f32>, [f32; 2])> {
        solver.evaluate(utility);
        let read = |&(lead, h): &(Option<usize>, [u64; 2])| {
            let actor = if lead.is_none() { leader } else { 1 - leader };
            let cards = bits(h[actor]).map(|c| solver.card_value(lead, h[actor], c)).collect();
            (cards, std::array::from_fn(|p| solver.hand_value(lead, p, h[p])))
        };
        spots.iter().map(read).collect()
    };
    let results = pass(Utility { result: 1.0, margin: 0.0 });
    let margins = pass(Utility { result: 0.0, margin: 120.0 });

    let k = state.hand_size();
    let mut decisions = spots.iter().zip(results.iter().zip(&margins)).map(|(&(lead, h), (r, m))| {
        let actor = if lead.is_none() { leader } else { 1 - leader };
        let strategy = lead.map_or(&policy.lead[..], |c| policy.reply(c));
        let row = HandTable::index(state.to_local(h[actor])) * k;
        let mut frequency = strategy[row..row + k].to_vec();
        prune(&mut frequency, RebelAgent::DEFAULT_PRUNE);
        let cards = bits(h[actor])
            .enumerate()
            .map(|(i, c)| CardView { card: raw(c, trump), value: Value { result: r.0[i], margin: m.0[i] }, frequency: frequency[i] })
            .collect();
        let seats = std::array::from_fn(|p| {
            let (holds, hands) = beliefs(solver, state, lead, p, h[p], trump);
            SeatView { value: Value { result: r.1[p], margin: m.1[p] }, holds, hands }
        });
        let replies = match lead {
            None => leads.iter().map(|&c| (raw(c, trump), expected_replies(solver, policy, state, c, h[leader], trump))).collect(),
            Some(_) => vec![],
        };
        Decision { actor, cards, seats, replies }
    });
    let lead = decisions.next().expect("the lead comes first");
    TrickView { lead, replies: leads.iter().map(|&c| raw(c, trump)).zip(decisions).collect() }
}

fn raw(canonical: usize, trump: BriscolaSuit) -> u8 {
    card_from_id(canonical, trump).id()
}

/// What player `p`, holding `hand`, believes about the other player's: the probability of each
/// card, and the likeliest hands.
type Beliefs = (Vec<(u8, f32)>, Vec<(Vec<u8>, f32)>);
fn beliefs(solver: &Solver, state: &PublicState, lead: Option<usize>, p: usize, hand: u64, trump: BriscolaSuit) -> Beliefs {
    let cards = state.cards();
    let (range, k) = solver.range(lead, 1 - p);
    let mine = state.to_local(hand);
    let masks = &HandTable::get(state.n()).masks[k];
    let mut all: Vec<(u64, f32)> = masks.iter().zip(range).filter(|(m, r)| **m & mine == 0 && **r > 0.0).map(|(m, r)| (*m, *r)).collect();
    let total: f32 = all.iter().map(|h| h.1).sum();
    let mut holds = vec![0.0; cards.len()];
    for (m, r) in &mut all {
        *r /= total;
        bits(*m).for_each(|c| holds[c] += *r);
    }
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    let name = |c: usize| raw(cards[c] as usize, trump);
    let holds = holds.iter().enumerate().filter(|(_, x)| **x > 0.0).map(|(c, x)| (name(c), *x)).collect();
    let top = if k == 0 { 0 } else { TOP_HANDS };
    (holds, all.iter().take(top).map(|(m, r)| (bits(*m).map(name).collect(), *r)).collect())
}

/// How the other player should answer `lead`, as far as the leader (holding `hand`) can tell.
fn expected_replies(solver: &Solver, policy: &TrickPolicy, state: &PublicState, lead: usize, hand: u64, trump: BriscolaSuit) -> Vec<(u8, f32)> {
    let (cards, table) = (state.cards(), HandTable::get(state.n()));
    let (range, k) = solver.range(Some(lead), 1 - state.leader);
    let (mine, strategy) = (state.to_local(hand), policy.reply(lead));
    let mut out = vec![0.0f32; cards.len()];
    for (h, (m, r)) in table.masks[k].iter().zip(range).enumerate().filter(|(_, (m, _))| **m & mine == 0) {
        bits(*m).enumerate().for_each(|(i, c)| out[c] += r * strategy[h * k + i]);
    }
    let total: f32 = out.iter().sum();
    let mut out: Vec<(u8, f32)> =
        out.iter().enumerate().filter(|(_, x)| **x > 0.0).map(|(c, x)| (raw(cards[c] as usize, trump), x / total)).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::algorithms::cfr::Cut;
    use crate::agents::algorithms::minimax::action_values;

    /// Cut values: the score so far.
    struct Score;
    impl CutValue for Score {
        fn evaluate(&self, cuts: &[Cut<'_>], out: &mut [f32]) {
            let len = cuts[0].ranges[0].len();
            for (c, out) in cuts.iter().zip(out.chunks_exact_mut(4 * len)) {
                let d = (c.state.points[0] - c.state.points[1]) as f32 / 120.0;
                for (p, out) in out.chunks_exact_mut(2 * len).enumerate() {
                    let d = if p == 0 { d } else { -d };
                    out[..len].fill(d.signum());
                    out[len..].fill(d);
                }
            }
        }
    }

    /// A whole game of random cards: both players often do what the search never would.
    fn random_game(seed: u64) -> PlayRecord {
        crate::rng::seed(seed);
        let mut record = PlayRecord::shuffled();
        for ply in 0..40 {
            let env = record.env_at(ply).unwrap();
            let hand = &env.players[env.current_player_id].hand;
            record.plays.push(crate::rng::choose(hand).unwrap().id());
        }
        record
    }

    fn decision(a: &mut Analyzer, r: &PlayRecord, ply: usize) -> Decision {
        let t = a.trick(r, ply / 2).unwrap();
        if ply % 2 == 0 { t.lead.clone() } else { t.replies.iter().find(|x| x.0 == r.plays[ply - 1]).unwrap().1.clone() }
    }

    #[test]
    fn every_decision_of_random_games_is_consistent() {
        for seed in 0..3 {
            let record = random_game(seed);
            let mut a = Analyzer::new(Arc::new(Score), 20, 0.5);
            for ply in 0..40 {
                let env = record.env_at(ply).unwrap();
                let d = decision(&mut a, &record, ply);
                assert_eq!(d.actor, env.current_player_id);
                let mut cards: Vec<u8> = d.cards.iter().map(|c| c.card).collect();
                let mut hand: Vec<u8> = env.players[d.actor].hand.iter().map(|c| c.id()).collect();
                cards.sort();
                hand.sort();
                assert_eq!(cards, hand, "ply {ply}");
                assert!((d.cards.iter().map(|c| c.frequency).sum::<f32>() - 1.0).abs() < 1e-4);
                for p in 0..2 {
                    let s = &d.seats[p];
                    assert!(s.value.result.abs() < 1.001 && s.value.margin.abs() < 120.1, "ply {ply}: {:?}", s.value);
                    let other = &env.players[1 - p].hand;
                    assert!((s.holds.iter().map(|h| h.1).sum::<f32>() - other.len() as f32).abs() < 1e-3);
                    // the real hand is never ruled out, own cards always are
                    assert!(other.iter().all(|c| s.holds.iter().any(|h| h.0 == c.id())), "ply {ply}");
                    assert!(env.players[p].hand.iter().all(|c| s.holds.iter().all(|h| h.0 != c.id())));
                    if env.dealer.deck.is_empty() {
                        assert!(s.holds.iter().all(|h| h.1 > 0.999), "only one hand is possible");
                    }
                }
                for (lead, replies) in &d.replies {
                    assert!(cards.contains(lead) && (replies.iter().map(|r| r.1).sum::<f32>() - 1.0).abs() < 1e-3);
                }
            }
        }
    }

    /// The hand's value is the average of its cards' values under the search's own strategy.
    #[test]
    fn card_values_add_up_to_the_hand_value() {
        let record = random_game(5);
        for t in [0, 9, 16, 18] {
            let env = record.env_at(2 * t).unwrap();
            let state = PublicState::from_env(&env);
            let score = Score;
            let mut solver = Solver::new(&Belief::uniform(state), Utility::win_first(0.5), horizon(&state, Some(END_DECK), &score));
            solver.run(15);
            let policy = solver.average_policy();
            let trump = env.dealer.briscola;
            let hands: [u64; 2] = std::array::from_fn(|p| env.players[p].hand.iter().fold(0, |m, c| m | 1 << canonical_id(c, trump)));
            let k = state.hand_size();
            let root = solver.root_values();
            solver.evaluate(Utility { result: 1.0, margin: 0.0 });
            let sum = |lead: Option<usize>, hand: u64, strategy: &[f32]| -> f32 {
                let h = HandTable::index(state.to_local(hand));
                bits(hand).enumerate().map(|(i, c)| strategy[h * k + i] * solver.card_value(lead, hand, c)).sum()
            };
            let l = state.leader;
            let at_root = root.result[l][HandTable::index(state.to_local(hands[l]))];
            assert!((solver.hand_value(None, l, hands[l]) - at_root).abs() < 1e-4);
            assert!((sum(None, hands[l], &policy.lead) - at_root).abs() < 1e-3, "trick {t}");
            for c in bits(hands[l]) {
                let v = solver.hand_value(Some(c), 1 - l, hands[1 - l]);
                assert!((sum(Some(c), hands[1 - l], policy.reply(c)) - v).abs() < 1e-3, "trick {t}, reply to {c}");
            }
        }
    }

    /// With the deck empty everything is known: margins equal minimax for every card.
    #[test]
    fn endgame_values_equal_minimax() {
        for seed in 0..12 {
            let record = random_game(100 + seed);
            let mut a = Analyzer::new(Arc::new(Score), 1000, 0.5);
            a.utility = Utility { result: 0.0, margin: 1.0 };
            // without the 17 tricks before: beliefs do not matter here
            let env = record.env_at(34).unwrap();
            let belief = Belief::uniform(PublicState::from_env(&env));
            let mut solver = Solver::new(&belief, a.utility, None);
            solver.run(a.iterations);
            let policy = solver.average_policy();
            let v = view(&mut solver, &policy, &belief.state, &env);
            for (action, margin) in action_values(&env) {
                let card = env.players[env.current_player_id].hand[action.idx()].id();
                let got = v.lead.cards.iter().find(|c| c.card == card).unwrap().value.margin;
                assert!((got - margin as f32).abs() < 1.0, "seed {seed}: {got} vs {margin}");
            }
        }
    }

    /// Going back, on, or down another line of the same deal gives the same as starting there.
    #[test]
    fn lines_of_a_deal_do_not_disturb_each_other() {
        let record = random_game(9);
        let other = PlayRecord { plays: record.plays[..6].to_vec(), ..record.clone() };
        let mut other_line = other.clone();
        for _ in 0..4 {
            let env = other_line.env_at(other_line.plays.len()).unwrap();
            other_line.plays.push(env.players[env.current_player_id].hand[0].id());
        }
        let mut shared = Analyzer::new(Arc::new(Score), 5, 0.5);
        let a = shared.trick(&record, 5).unwrap();
        let b = shared.trick(&other_line, 5).unwrap();
        for (line, got) in [(&record, &a), (&other_line, &b)] {
            let fresh = Analyzer::new(Arc::new(Score), 5, 0.5).trick(line, 5).unwrap();
            assert_eq!(format!("{fresh:?}"), format!("{got:?}"));
        }
        assert!(Arc::ptr_eq(&a, &shared.trick(&record, 5).unwrap()), "kept, not searched again");
        assert!(shared.trick(&other, 9).is_err(), "not played yet");
    }
}
