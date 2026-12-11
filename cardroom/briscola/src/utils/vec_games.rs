//! Many Briscola games stepped together, for batched network play from Python.
//!
//! Every active game waits on a decision from the caller (the network). When an
//! opponent agent is set, the caller plays one seat and the opponent's moves are
//! made here, in parallel across games. Without an opponent the caller plays both
//! seats (self-play). Finished games are recorded and, until `max_games` is
//! reached, replaced by new ones.
//!
//! With `paired`, games 2k and 2k+1 share a deck and the caller's seat swaps, so
//! card luck cancels within each pair (draws are seat-fixed: see
//! `BriscolaEnv::step_with_seat_draws`).
//!
//! Randomness (deals, seats, opponent searches) comes from a base seed: every call
//! runs with a seed derived from it and a call counter, so a seeded `VecGames`
//! driven by the same actions replays the same games.

use std::collections::HashMap;

use crate::agents::generic::BriscolaAgent;
use crate::env::cards::BriscolaCard;
use crate::env::dealer::BriscolaDealer;
use crate::env::encoding::{self, N_CARDS};
use crate::env::env::BriscolaEnv;
use crate::env::player::BriscolaAction;
use crate::rng;
use crate::utils::par::{par_for_each_mut, par_map};

/// One decision of a recorded game, before its outcome is known.
struct Decision {
    player: usize,
    obs: Vec<f32>,
    legal: [bool; N_CARDS],
    action: u8,
}

struct Slot {
    env: BriscolaEnv,
    game: usize,
    /// Seat played by the caller when an opponent agent plays the other one.
    caller_seat: Option<usize>,
    active: bool,
    trajectory: Vec<Decision>,
}

/// Final score of a finished game.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GameResult {
    pub game: usize,
    pub caller_seat: Option<usize>,
    pub points: [i32; 2],
}

/// Training samples: one row per recorded decision, labelled with the game's outcome
/// from the deciding player's point of view.
#[derive(Default)]
pub struct Samples {
    pub obs: Vec<f32>,
    pub legal: Vec<bool>,
    pub action: Vec<i64>,
    /// +1 win, 0 draw, −1 loss.
    pub outcome: Vec<f32>,
    /// Final point margin (own minus opponent's), in points.
    pub margin: Vec<f32>,
    pub game: Vec<i64>,
}

impl Samples {
    pub fn len(&self) -> usize { self.action.len() }
    pub fn is_empty(&self) -> bool { self.action.is_empty() }
}

pub struct VecGames {
    slots: Vec<Slot>,
    opponent: Option<Box<dyn BriscolaAgent>>,
    paired: bool,
    max_games: Option<usize>,
    record: bool,
    next_game: usize,
    /// Decks dealt to the first game of a pair, waiting for the second.
    pair_decks: HashMap<usize, Vec<BriscolaCard>>,
    samples: Samples,
    results: Vec<GameResult>,
    seed: u64,
    calls: u64,
}

impl VecGames {
    /// `n_envs` games in flight. `paired` needs an opponent. `max_games` stops
    /// starting new games after that many (`None`: run forever). `seed`: base seed
    /// (`None`: from entropy).
    pub fn new(
        n_envs: usize,
        opponent: Option<Box<dyn BriscolaAgent>>,
        paired: bool,
        max_games: Option<usize>,
        record: bool,
        seed: Option<u64>,
    ) -> Result<Self, String> {
        if n_envs == 0 {
            return Err("n_envs must be > 0".into());
        }
        if paired && opponent.is_none() {
            return Err("paired games need an opponent".into());
        }
        let slots = (0..n_envs)
            .map(|_| Slot { env: BriscolaEnv::new(), game: 0, caller_seat: None, active: false, trajectory: vec![] })
            .collect();
        let mut games = Self {
            slots,
            opponent,
            paired,
            max_games,
            record,
            next_game: 0,
            pair_decks: HashMap::new(),
            samples: Samples::default(),
            results: vec![],
            seed: seed.unwrap_or_else(rng::next_u64),
            calls: 0,
        };
        games.seeded(|g| {
            for i in 0..n_envs {
                g.start_game(i);
            }
            g.advance_opponents();
        });
        Ok(games)
    }

    /// Runs `f` with the RNG seeded for this call.
    fn seeded<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        self.calls += 1;
        let seed = rng::derive(self.seed, &[self.calls]);
        rng::scoped(seed, || f(self))
    }

    /// Slots waiting for a caller decision, in a stable order.
    pub fn pending(&self) -> Vec<usize> {
        (0..self.slots.len()).filter(|&i| self.slots[i].active).collect()
    }

    /// True once every game has finished and no new one will start.
    pub fn is_done(&self) -> bool {
        self.slots.iter().all(|s| !s.active)
    }

    pub fn games_finished(&self) -> usize {
        self.next_game - self.slots.iter().filter(|s| s.active).count()
    }

    /// Encodes the pending slots: (slot ids, obs `[m * OBS_SIZE]`, legal `[m * 40]`, player to move).
    pub fn observe(&self) -> (Vec<usize>, Vec<f32>, Vec<bool>, Vec<usize>) {
        let ids = self.pending();
        let obs: Vec<f32> = par_map(ids.len(), |k| encoding::encode(&self.slots[ids[k]].env.get_obs()))
            .concat();
        let mut legal = Vec::with_capacity(ids.len() * N_CARDS);
        let mut players = Vec::with_capacity(ids.len());
        for &i in &ids {
            let obs = self.slots[i].env.get_obs();
            legal.extend(encoding::legal_mask(&obs));
            players.push(obs.current_player_id);
        }
        (ids, obs, legal, players)
    }

    /// Plays one caller decision per pending slot (`actions[k]` is a canonical card id
    /// for `pending()[k]`), then the opponents' replies, and restarts finished games.
    pub fn step(&mut self, actions: &[i64]) -> Result<(), String> {
        let ids = self.pending();
        if actions.len() != ids.len() {
            return Err(format!("expected {} actions (one per pending game), got {}", ids.len(), actions.len()));
        }
        // validate everything before changing anything
        let mut moves = Vec::with_capacity(ids.len());
        for (&i, &a) in ids.iter().zip(actions) {
            let obs = self.slots[i].env.get_obs();
            let card = u8::try_from(a).ok().filter(|&c| (c as usize) < N_CARDS);
            let action = card.and_then(|c| encoding::action_for(&obs, c));
            match (card, action) {
                (Some(c), Some(act)) => moves.push((i, c, act)),
                _ => return Err(format!("illegal action {} in game slot {}", a, i)),
            }
        }
        let mut by_slot: Vec<Option<(u8, BriscolaAction)>> = vec![None; self.slots.len()];
        for (i, c, act) in moves {
            by_slot[i] = Some((c, act));
        }
        self.seeded(|g| g.apply(&by_slot));
        Ok(())
    }

    /// Plays the given caller moves (encoding them first when recording), then the
    /// opponents' replies.
    fn apply(&mut self, by_slot: &[Option<(u8, BriscolaAction)>]) {
        let record = self.record;
        par_for_each_mut(&mut self.slots, |i, slot| {
            let Some((card, action)) = by_slot[i] else { return };
            if record {
                let obs = slot.env.get_obs();
                slot.trajectory.push(Decision {
                    player: obs.current_player_id,
                    obs: encoding::encode(&obs),
                    legal: encoding::legal_mask(&obs),
                    action: card,
                });
            }
            slot.env.step_with_seat_draws(action);
        });
        self.advance_opponents();
    }

    /// Moves taken out since the last call.
    pub fn drain_samples(&mut self) -> Samples {
        std::mem::take(&mut self.samples)
    }

    pub fn drain_results(&mut self) -> Vec<GameResult> {
        std::mem::take(&mut self.results)
    }

    /// Lets the opponent move until each game waits on the caller or ends, then
    /// records finished games and starts new ones (repeating, since a new game may
    /// start with an opponent move).
    fn advance_opponents(&mut self) {
        loop {
            if let Some(opp) = &self.opponent {
                par_for_each_mut(&mut self.slots, |_, slot| {
                    while slot.active && !slot.env.done && slot.caller_seat != Some(slot.env.current_player_id) {
                        let action = opp.select_action(slot.env.get_obs());
                        slot.env.step_with_seat_draws(action);
                    }
                });
            }
            let finished: Vec<usize> = (0..self.slots.len())
                .filter(|&i| self.slots[i].active && self.slots[i].env.done)
                .collect();
            if finished.is_empty() {
                return;
            }
            for i in finished {
                self.finish_game(i);
                self.start_game(i);
            }
        }
    }

    fn finish_game(&mut self, i: usize) {
        let slot = &mut self.slots[i];
        let points = [slot.env.players[0].points, slot.env.players[1].points];
        self.results.push(GameResult { game: slot.game, caller_seat: slot.caller_seat, points });
        for d in slot.trajectory.drain(..) {
            let margin = points[d.player] - points[1 - d.player];
            self.samples.obs.extend_from_slice(&d.obs);
            self.samples.legal.extend_from_slice(&d.legal);
            self.samples.action.push(d.action as i64);
            self.samples.outcome.push(margin.signum() as f32);
            self.samples.margin.push(margin as f32);
            self.samples.game.push(slot.game as i64);
        }
        slot.active = false;
    }

    fn start_game(&mut self, i: usize) {
        if self.max_games.is_some_and(|m| self.next_game >= m) {
            self.slots[i].active = false;
            return;
        }
        let game = self.next_game;
        self.next_game += 1;
        let slot = &mut self.slots[i];
        slot.game = game;
        slot.trajectory.clear();
        slot.active = true;
        if self.paired {
            // the pair's first game deals a fresh deck; the second replays it, seats swapped
            let deal = game / 2;
            let deck = match self.pair_decks.remove(&deal) {
                Some(deck) => deck,
                None => {
                    let deck = BriscolaDealer::new().deck;
                    self.pair_decks.insert(deal, deck.clone());
                    deck
                }
            };
            slot.env.reset_with_deck(deck);
            slot.caller_seat = Some(game % 2);
        } else {
            slot.env.reset();
            slot.caller_seat = self.opponent.as_ref().map(|_| rng::random_range(0..2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::utils::try_make_agent;
    use crate::env::encoding::OBS_SIZE;

    /// Plays every pending game with its first legal card until all games end.
    fn play_out(games: &mut VecGames) {
        while !games.is_done() {
            let (ids, _, legal, _) = games.observe();
            let actions: Vec<i64> = (0..ids.len())
                .map(|k| legal[k * N_CARDS..(k + 1) * N_CARDS].iter().position(|&l| l).unwrap() as i64)
                .collect();
            games.step(&actions).unwrap();
        }
    }

    #[test]
    fn self_play_records_every_decision_with_outcomes() {
        let mut games = VecGames::new(8, None, false, Some(20), true, None).unwrap();
        play_out(&mut games);
        let results = games.drain_results();
        let samples = games.drain_samples();
        assert_eq!(results.len(), 20);
        assert_eq!(samples.len(), 20 * 40, "both seats' 40 decisions per game");
        assert_eq!(samples.obs.len(), samples.len() * OBS_SIZE);
        assert_eq!(samples.legal.len(), samples.len() * N_CARDS);
        for r in &results {
            assert_eq!(r.points[0] + r.points[1], 120);
        }
        // the two players of a game get opposite outcomes: they sum to zero per game
        let mut per_game: HashMap<i64, f32> = HashMap::new();
        for (g, o) in samples.game.iter().zip(&samples.outcome) {
            *per_game.entry(*g).or_default() += o;
        }
        assert!(per_game.values().all(|&s| s == 0.0));
        // every recorded action was legal
        for k in 0..samples.len() {
            assert!(samples.legal[k * N_CARDS + samples.action[k] as usize]);
        }
    }

    #[test]
    fn opponent_games_only_ask_for_the_caller_seat() {
        let opp = try_make_agent("bot").unwrap();
        let mut games = VecGames::new(4, Some(opp), true, Some(10), true, None).unwrap();
        while !games.is_done() {
            let (ids, _, legal, players) = games.observe();
            for (k, &i) in ids.iter().enumerate() {
                assert_eq!(Some(players[k]), games.slots[i].caller_seat);
            }
            let actions: Vec<i64> = (0..ids.len())
                .map(|k| legal[k * N_CARDS..(k + 1) * N_CARDS].iter().position(|&l| l).unwrap() as i64)
                .collect();
            games.step(&actions).unwrap();
        }
        let mut results = games.drain_results();
        results.sort_by_key(|r| r.game);
        assert_eq!(results.len(), 10);
        // pairs: seats alternate, and the caller made 20 decisions per game
        for r in &results {
            assert_eq!(r.caller_seat, Some(r.game % 2));
        }
        assert_eq!(games.drain_samples().len(), 10 * 20);
    }

    #[test]
    fn paired_games_replay_the_same_deal() {
        // both games of a pair start from one deck (the opponent may already have
        // led in the second, so compare the face-up card and the seat-1 hand)
        let opp = try_make_agent("bot").unwrap();
        let mut games = VecGames::new(2, Some(opp), true, Some(2), false, None).unwrap();
        let [a, b] = [&games.slots[0].env, &games.slots[1].env];
        assert_eq!(a.dealer.deck[0].id(), b.dealer.deck[0].id());
        assert_eq!(
            a.players[1].hand.iter().map(|c| c.id()).collect::<Vec<_>>(),
            b.players[1].hand.iter().map(|c| c.id()).collect::<Vec<_>>()
        );
        play_out(&mut games);
    }

    /// Same seed and same caller policy: identical games, samples and results.
    #[test]
    fn seeded_games_replay_exactly() {
        let run = |seed: u64| {
            let opp = try_make_agent("ismcts:100").unwrap();
            let mut games = VecGames::new(6, Some(opp), true, Some(12), true, Some(seed)).unwrap();
            play_out(&mut games);
            let mut results = games.drain_results();
            results.sort_by_key(|r| r.game);
            let s = games.drain_samples();
            (results, s.action, s.obs)
        };
        assert_eq!(run(9), run(9));
        assert_ne!(run(9).0, run(10).0);
    }

    #[test]
    fn illegal_or_miscounted_actions_are_rejected() {
        let mut games = VecGames::new(2, None, false, None, false, None).unwrap();
        assert!(games.step(&[0]).is_err(), "one action for two games");
        let (_, _, legal, _) = games.observe();
        let illegal = legal[..N_CARDS].iter().position(|&l| !l).unwrap() as i64;
        let legal1 = legal[N_CARDS..].iter().position(|&l| l).unwrap() as i64;
        assert!(games.step(&[illegal, legal1]).is_err());
        assert!(games.step(&[99, legal1]).is_err());
    }
}
