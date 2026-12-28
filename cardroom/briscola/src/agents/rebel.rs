//! ReBeL agent: at the start of every trick, a CFR search over the public belief state
//! (`algorithms::cfr`) with the value network at the cut, or to the end of the game once
//! that is small (`cfr::horizon`); plays its own hand's part of the
//! average strategy.
//!
//! Beliefs are carried from trick to trick, so the agent remembers them, keyed by its seat,
//! the face-up trump and the cards played. Each trick needs the one before, which the agent
//! saw (it plays every trick), so a game must be followed from its first trick.
//!
//! - Own range: updated with its own average strategy. The opponent's: with the same
//!   strategy mixed with `mix` uniform play, so no real move is ever impossible.
//! - Mixing: the card is drawn from the strategy; cards below `prune` are dropped first
//!   (mostly leftover CFR noise).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::BriscolaAgent;
use super::algorithms::cfr::{CutValue, END_DECK, Solver, TrickPolicy, Utility, horizon};
use super::algorithms::pbs::{Belief, HandTable, PublicState};
use super::algorithms::rebel::{mix, prune};
use crate::env::encoding::{N_CARDS, action_for, canonical_id};
use crate::env::env::BriscolaObs;
use crate::env::player::BriscolaAction;

struct Trick {
    belief: Belief,
    policy: TrickPolicy,
}

pub struct RebelAgent {
    name: String,
    net: Arc<dyn CutValue>,
    iterations: usize,
    utility: Utility,
    mix: f32,
    prune: f32,
    /// Play the search to the end once this many cards are left to draw (`cfr::horizon`).
    end_deck: Option<usize>,
    tricks: Mutex<Memory>,
}

/// Remembered tricks before the least recently used half is dropped (each holds a few MB
/// early in a game).
const MAX_TRICKS: usize = 2048;

/// Searches by trick key, with when each was last used. A game only needs its latest trick
/// (the next one is built from it), so a trick's parent is dropped when it is made; the cap
/// then bounds the number of games in flight, not their length. Dropping everything at the
/// cap instead made every game in flight redo its searches from trick 1 (8× slower matches
/// against batched AZ, which keeps ~600 games in flight).
#[derive(Default)]
struct Memory {
    tricks: HashMap<Vec<u8>, (Arc<Trick>, u64)>,
    clock: u64,
}

impl Memory {
    fn get(&mut self, key: &[u8]) -> Option<Arc<Trick>> {
        self.clock += 1;
        let clock = self.clock;
        self.tricks.get_mut(key).map(|(t, used)| {
            *used = clock;
            t.clone()
        })
    }

    fn insert(&mut self, key: &[u8], trick: Arc<Trick>) {
        if key.len() > 2 {
            self.tricks.remove(&key[..key.len() - 2]);
        }
        if self.tricks.len() >= MAX_TRICKS {
            let mut used: Vec<u64> = self.tricks.values().map(|v| v.1).collect();
            let (_, &mut median, _) = used.select_nth_unstable(MAX_TRICKS / 2);
            self.tricks.retain(|_, v| v.1 >= median);
        }
        self.clock += 1;
        self.tricks.insert(key.to_vec(), (trick, self.clock));
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.tricks.len()
    }
}

impl RebelAgent {
    pub const DEFAULT_ITERATIONS: usize = 200;
    pub const DEFAULT_MIX: f32 = 0.01;
    pub const DEFAULT_PRUNE: f32 = 0.02;

    pub fn new(name: String, net: Arc<dyn CutValue>, iterations: usize, margin_weight: f32) -> Self {
        Self {
            name,
            net,
            iterations,
            utility: Utility::win_first(margin_weight),
            mix: Self::DEFAULT_MIX,
            prune: Self::DEFAULT_PRUNE,
            end_deck: Some(END_DECK),
            tricks: Mutex::new(Memory::default()),
        }
    }

    /// `None`: always stop after one trick at the value network.
    pub fn with_end_deck(mut self, end_deck: Option<usize>) -> Self {
        self.end_deck = end_deck;
        self
    }

    /// The search at the start of the trick `key` names: `[seat, face-up, cards played…]`.
    fn trick(&self, key: &[u8], deal: &PublicState) -> Arc<Trick> {
        if let Some(t) = self.tricks.lock().unwrap().get(key) {
            return t.clone();
        }
        let belief = if key.len() == 2 {
            Belief::uniform(*deal)
        } else {
            let prev = self.trick(&key[..key.len() - 2], deal);
            let (lead, reply) = (key[key.len() - 2] as usize, key[key.len() - 1] as usize);
            let me = key[0] as usize;
            let k = prev.belief.state.hand_size();
            let leader = prev.belief.state.leader;
            let probs = |p: usize, s: &[f32]| if p == me { s.to_vec() } else { mix(s, k, self.mix) };
            let lead_probs = probs(leader, &prev.policy.lead);
            let reply_probs = probs(1 - leader, prev.policy.reply(lead));
            prev.belief.after_trick(lead, &lead_probs, reply, &reply_probs).after_draw()
        };
        let mut solver = Solver::new(&belief, self.utility, horizon(&belief.state, self.end_deck, self.net.as_ref()));
        solver.run(self.iterations);
        let trick = Arc::new(Trick { policy: solver.average_policy(), belief });
        self.tricks.lock().unwrap().insert(key, trick.clone());
        trick
    }
}

/// The public state of the deal `obs` belongs to (before any card is played).
fn deal_state(obs: &BriscolaObs) -> PublicState {
    let leader = obs.turn_history.first().copied().unwrap_or(obs.current_player_id);
    PublicState {
        unplayed: (1u64 << N_CARDS) - 1,
        face_up: Some(canonical_id(&obs.briscola_spy, obs.briscola)),
        deck: 34,
        points: [0, 0],
        leader,
    }
}

impl BriscolaAgent for RebelAgent {
    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        let trump = obs.briscola;
        let id = |c: &crate::env::cards::BriscolaCard| canonical_id(c, trump);
        let me = obs.current_player_id;
        let played: Vec<u8> = obs.played_cards_history.iter().map(id).collect();
        let start = played.len() - played.len() % 2;
        let mut key = vec![me as u8, id(&obs.briscola_spy)];
        key.extend_from_slice(&played[..start]);
        let trick = self.trick(&key, &deal_state(&obs));
        let state = &trick.belief.state;
        let k = state.hand_size();
        let hand = obs.player.hand.iter().fold(0u64, |m, c| m | 1 << id(c));
        let h = HandTable::index(state.to_local(hand));
        let strategy = if start == played.len() { &trick.policy.lead } else { trick.policy.reply(played[start] as usize) };
        let mut probs: Vec<f32> = strategy[h * k..(h + 1) * k].to_vec();
        prune(&mut probs, self.prune);
        let mut x = crate::rng::unit_f64() as f32;
        let i = probs.iter().position(|&p| {
            x -= p;
            p > 0.0 && x < 0.0
        });
        let i = i.unwrap_or_else(|| probs.iter().rposition(|&p| p > 0.0).expect("a card to play"));
        let card = crate::agents::algorithms::pbs::bits(hand).nth(i).expect("i < hand size") as u8;
        action_for(&obs, card).expect("the card is in hand")
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::algorithms::cfr::Cut;
    use crate::agents::random::RandomAgent;
    use crate::env::env::BriscolaEnv;

    /// Cut values: the score so far (enough for a sensible, fast agent).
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

    /// Plays whole games in both seats (against itself and against random), so every trick
    /// finds the one before it and every chosen card is legal.
    #[test]
    fn plays_legal_games_from_both_seats() {
        crate::rng::seed(4);
        let agent = RebelAgent::new("ReBeL".into(), Arc::new(Score), 3, 0.05);
        let random = RandomAgent::default();
        for g in 0..4 {
            let mut env = BriscolaEnv::new();
            while !env.done {
                let me = env.current_player_id;
                let action = if g % 2 == 0 || me == 0 { agent.select_action(env.get_obs()) } else { random.select_action(env.get_obs()) };
                assert!(action.idx() < env.players[me].hand.len());
                env.step(action);
            }
        }
        // Only each chain's latest trick is kept: 6 chains (both seats in the self-play games).
        let kept = agent.tricks.lock().unwrap().len();
        assert!((1..=6).contains(&kept), "{kept} tricks kept");
    }

    /// The analyzer, told which seat the agent plays, has exactly the agent's strategies,
    /// whatever the other player does.
    #[test]
    fn analysis_of_the_agents_seat_is_its_own_view() {
        use crate::agents::analysis::Analyzer;
        use crate::env::record::PlayRecord;
        crate::rng::seed(8);
        let random = RandomAgent::default();
        for g in 0..3 {
            let agent = RebelAgent::new("ReBeL".into(), Arc::new(Score), 20, 0.5);
            let mut analyzer = Analyzer::new(Arc::new(Score), 20, 0.5);
            analyzer.set_rebel_seat(Some(g % 2));
            let mut record = PlayRecord::shuffled();
            for ply in 0..40 {
                let env = record.env_at(ply).unwrap();
                let me = env.current_player_id;
                let action = if me == g % 2 { agent.select_action(env.get_obs()) } else { random.select_action(env.get_obs()) };
                let card = env.players[me].hand[action.idx()];
                if me == g % 2 {
                    let view = analyzer.trick(&record, ply / 2).unwrap();
                    let d = if ply % 2 == 0 { &view.lead } else { &view.replies.iter().find(|r| r.0 == record.plays[ply - 1]).unwrap().1 };
                    let trump = env.dealer.briscola;
                    let id = |c: &crate::env::cards::BriscolaCard| canonical_id(c, trump);
                    let mut key = vec![me as u8, id(&env.dealer.briscola_spy)];
                    key.extend(env.played_cards_history[..ply - ply % 2].iter().map(id));
                    let trick = agent.trick(&key, &deal_state(&env.get_obs()));
                    let k = trick.belief.state.hand_size();
                    let h = HandTable::index(trick.belief.state.to_local(env.players[me].hand.iter().fold(0, |m, c| m | 1 << id(c))));
                    let s = if ply % 2 == 0 { &trick.policy.lead } else { trick.policy.reply(id(&env.played_cards_history[ply - 1]) as usize) };
                    let mut own = s[h * k..(h + 1) * k].to_vec();
                    prune(&mut own, agent.prune);
                    let seen: Vec<f32> = d.cards.iter().map(|c| c.frequency).collect();
                    assert_eq!(own, seen, "game {g}, play {ply}");
                }
                record.plays.push(card.id());
            }
        }
    }

    /// Many games in flight at once, interleaved trick by trick (as batched matches play
    /// them): every game's latest trick survives the cap, so none is ever recomputed.
    #[test]
    fn memory_keeps_the_latest_trick_of_every_game_in_flight() {
        let trick = Arc::new(Trick {
            belief: Belief::uniform(PublicState::from_env(&BriscolaEnv::new())),
            policy: {
                let b = Belief::uniform(PublicState::from_env(&BriscolaEnv::new()));
                let mut s = Solver::new(&b, Utility::win_first(0.0), Some((1, &Score as &dyn CutValue)));
                s.run(1);
                s.average_policy()
            },
        });
        let mut m = Memory::default();
        let games = MAX_TRICKS - 100;
        let key = |g: usize, t: usize| -> Vec<u8> {
            let mut k = vec![(g % 2) as u8, (g / 2 % 250) as u8, (g / 500) as u8, 0];
            k.extend((0..2 * t).map(|i| i as u8));
            k
        };
        for t in 0..20 {
            for g in 0..games {
                if t > 0 {
                    assert!(m.get(&key(g, t - 1)).is_some(), "game {g} lost trick {}", t - 1);
                }
                m.insert(&key(g, t), trick.clone());
            }
        }
        assert_eq!(m.len(), games);
    }

    /// With the score as the only value, the agent takes points when it can: it beats random.
    #[test]
    fn beats_random_with_score_values() {
        crate::rng::seed(6);
        let agent = RebelAgent::new("ReBeL".into(), Arc::new(Score), 20, 0.05);
        let random = RandomAgent::default();
        let mut wins = 0;
        for g in 0..20 {
            let mut env = BriscolaEnv::new();
            while !env.done {
                let me = env.current_player_id;
                let a = if me == g % 2 { agent.select_action(env.get_obs()) } else { random.select_action(env.get_obs()) };
                env.step(a);
            }
            wins += usize::from(env.players[g % 2].points > 60);
        }
        assert!(wins >= 14, "{} wins of 20", wins);
    }
}
