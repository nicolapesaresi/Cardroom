//! Games with AZ-ISMCTS players, network leaves batched across games: self-play
//! (training data) and matches (evaluation), against Rust agents or another network.
//!
//! Each worker thread keeps `batch` games in flight. Every step it advances each game
//! until an AZ search needs the network, evaluates those observations in one batch per
//! network, and hands the results back; each search stays strictly sequential. Every
//! game has its own random stream (from the seed and the game index), so a game does not
//! depend on which worker or batch it ran in (up to float rounding of batched
//! inference).
//!
//! Playout cap randomization (AZ players): each decision is a full search (`full_sims`,
//! root Dirichlet noise, recorded as a training sample when `record`) with probability
//! `p_full`, else a fast search (`fast_sims`, no noise, not recorded). Moves are sampled
//! ∝ visits for the first `temp_plies` plies of the game, then the most visited card is
//! played. Evaluation players use `p_full = 1`, no noise, `temp_plies = 0`.

use std::collections::VecDeque;

use crate::agents::algorithms::budget::Budget;
use crate::agents::algorithms::az::{AzParams, Search, SearchResult};
use crate::agents::belief::BeliefModel;
use crate::agents::BriscolaAgent;
use crate::agents::cheat::CheatAgent;
use crate::env::cards::BriscolaCard;
use crate::env::dealer::BriscolaDealer;
use crate::env::encoding::{N_CARDS, OBS_SIZE, action_for, canonical_id, encode, legal_mask};
use crate::env::env::BriscolaEnv;
use crate::nn::{Eval, Evaluator};
use crate::rng;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AzConfig {
    pub full_sims: usize,
    pub fast_sims: usize,
    pub p_full: f64,
    pub temp_plies: usize,
    pub temperature: f32,
    /// Search parameters; `dirichlet_eps` applies to full searches only.
    pub params: AzParams,
    /// Evaluation only (cheats): sample opponent hands from oracle beliefs
    /// `λ · truth + (1 − λ) · uniform` (`agents::belief::oracle_probs`); overrides `belief`.
    pub oracle: Option<f64>,
}

impl AzConfig {
    /// Self-play defaults agreed for training.
    pub fn self_play() -> Self {
        Self {
            full_sims: 800,
            fast_sims: 200,
            p_full: 0.25,
            temp_plies: 10,
            temperature: 1.0,
            params: AzParams { dirichlet_eps: 0.25, ..AzParams::default() },
            oracle: None,
        }
    }

    /// Playing strength: every move a `sims` search, no noise, most visited card.
    pub fn play(sims: usize, params: AzParams) -> Self {
        Self {
            full_sims: sims,
            fast_sims: sims,
            p_full: 1.0,
            temp_plies: 0,
            temperature: 0.0,
            params: AzParams { dirichlet_eps: 0.0, ..params },
            oracle: None,
        }
    }
}

/// Who plays a seat.
#[derive(Clone, Copy)]
pub enum Player<'a> {
    /// `belief`: belief-weighted determinization (model, uniform-hand weight), else uniform.
    Az { ev: &'a dyn Evaluator, cfg: AzConfig, record: bool, belief: Option<(&'a dyn BeliefModel, f64)> },
    Agent(&'a dyn BriscolaAgent),
    /// Sees the true state (evaluation reference only).
    Cheat(&'a CheatAgent),
}

/// Training samples (recorded full searches), one row per decision.
#[derive(Default, Debug)]
pub struct Samples {
    pub obs: Vec<f32>,
    pub legal: Vec<bool>,
    /// Root visit distribution over canonical card ids.
    pub policy: Vec<f32>,
    /// +1 / 0 / −1 for the deciding player.
    pub outcome: Vec<f32>,
    /// Final point margin for the deciding player.
    pub margin: Vec<f32>,
    pub game: Vec<u32>,
    pub ply: Vec<u8>,
    /// The opponent's true hand at the decision (canonical card ids, belief labels).
    pub opp_hand: Vec<bool>,
    /// Root diagnostics: network value and search value (searcher's view), the
    /// network's favourite card and the search's.
    pub net_value: Vec<f32>,
    pub root_value: Vec<f32>,
    pub net_best: Vec<u8>,
    pub search_best: Vec<u8>,
}

impl Samples {
    pub fn len(&self) -> usize {
        self.outcome.len()
    }

    pub fn is_empty(&self) -> bool {
        self.outcome.is_empty()
    }

    fn append(&mut self, mut other: Samples) {
        self.obs.append(&mut other.obs);
        self.legal.append(&mut other.legal);
        self.policy.append(&mut other.policy);
        self.outcome.append(&mut other.outcome);
        self.margin.append(&mut other.margin);
        self.game.append(&mut other.game);
        self.ply.append(&mut other.ply);
        self.opp_hand.append(&mut other.opp_hand);
        self.net_value.append(&mut other.net_value);
        self.root_value.append(&mut other.root_value);
        self.net_best.append(&mut other.net_best);
        self.search_best.append(&mut other.search_best);
    }
}

/// One finished game. `a_seat`: the seat of player A (`players[0]`).
#[derive(Clone, Debug, PartialEq)]
pub struct GameSummary {
    pub game: u32,
    pub a_seat: u8,
    pub points: [i32; 2],
    pub full_searches: u32,
    pub simulations: u64,
    /// The cards played, in order (canonical ids: trump = suit 0), and who played each.
    pub plays: Vec<u8>,
    pub seats: Vec<u8>,
    /// The face-up trump card (canonical id).
    pub face_up: u8,
    /// The shuffled deck (canonical ids), dealt from the end; the first card is `face_up`.
    /// With `plays` and the first of `seats`, the whole game (`env::record`, seat draws).
    pub deck: Vec<u8>,
}

struct Pending {
    player: usize,
    ply: u8,
    obs: Vec<f32>,
    legal: [bool; N_CARDS],
    opp_hand: [bool; N_CARDS],
    result: SearchResult,
}

struct Slot {
    game: u32,
    a_seat: usize,
    stream: rng::Stream,
    env: BriscolaEnv,
    deck: Vec<u8>,
    /// The search of the AZ player to move, with its full-search flag.
    search: Option<(Search, bool)>,
    ply: usize,
    pending: Vec<Pending>,
    full_searches: u32,
    simulations: u64,
}

struct Games<'a> {
    players: [Player<'a>; 2],
    paired: bool,
    seed: u64,
}

/// The deck `env` was dealt from, before any card is played.
fn dealt_deck(env: &BriscolaEnv) -> Vec<BriscolaCard> {
    let hands = env.turn_order.iter().flat_map(|&p| &env.players[p].hand);
    let mut dealt: Vec<BriscolaCard> = hands.copied().collect();
    dealt.reverse();
    env.dealer.deck.iter().copied().chain(dealt).collect()
}

/// The shuffled deck of deal `round` in a paired match played with `seed`.
pub fn paired_deck(seed: u64, round: u32) -> Vec<BriscolaCard> {
    rng::scoped(rng::derive(seed, &[u64::MAX, round as u64]), || BriscolaDealer::new().deck)
}

impl<'a> Games<'a> {
    fn player_of(&self, slot: &Slot, seat: usize) -> &Player<'a> {
        &self.players[usize::from(seat != slot.a_seat)]
    }

    fn start(&self, game: u32) -> Slot {
        let mut stream = rng::stream(rng::derive(self.seed, &[game as u64]));
        let (env, a_seat) = if self.paired {
            // both games of a deal share the deck (seat 0 leads), player A's seat swapped
            let deck = paired_deck(self.seed, game / 2);
            let mut env = BriscolaEnv::new();
            env.reset_with_deck(deck);
            (env, (game % 2) as usize)
        } else {
            rng::using(&mut stream, || (BriscolaEnv::new(), rng::random_range(0..2)))
        };
        let deck = dealt_deck(&env).iter().map(|c| canonical_id(c, env.dealer.briscola)).collect();
        Slot { game, a_seat, stream, env, deck, search: None, ply: 0, pending: vec![], full_searches: 0, simulations: 0 }
    }

    /// Advances `slot` until an AZ search needs the network (returns the observation and
    /// which player's network) or the game ends (`None`).
    fn advance(&self, slot: &mut Slot) -> Option<(Vec<f32>, usize)> {
        let mut stream = std::mem::replace(&mut slot.stream, rng::stream(0));
        let out = rng::using(&mut stream, || {
            loop {
                if slot.env.done {
                    return None;
                }
                let seat = slot.env.current_player_id;
                let who = usize::from(seat != slot.a_seat);
                match *self.player_of(slot, seat) {
                    Player::Agent(agent) => {
                        let action = agent.select_action(slot.env.get_obs());
                        slot.env.step_with_seat_draws(action);
                        slot.ply += 1;
                    }
                    Player::Cheat(agent) => {
                        let action = agent.select(&slot.env);
                        slot.env.step_with_seat_draws(action);
                        slot.ply += 1;
                    }
                    Player::Az { cfg, record, belief, .. } => {
                        if slot.search.is_none() {
                            let full = rng::unit_f64() < cfg.p_full;
                            let (sims, eps) = if full { (cfg.full_sims, cfg.params.dirichlet_eps) } else { (cfg.fast_sims, 0.0) };
                            let params = AzParams { dirichlet_eps: eps, ..cfg.params };
                            let obs = slot.env.get_obs();
                            let mut search = Search::new(&obs, Budget::Iterations(sims.max(1)), params);
                            if let Some(lambda) = cfg.oracle {
                                let probs = crate::agents::belief::oracle_probs(&slot.env, lambda);
                                search = search.with_sampler(crate::agents::belief::HandSampler::new(&obs, &probs, 0.0));
                            } else if let Some((model, eps)) = belief {
                                // one belief evaluation per move, at the root (not batched)
                                search = search.with_sampler(crate::agents::belief::root_sampler(&obs, model, eps));
                            }
                            slot.search = Some((search, full));
                        }
                        let (search, full) = slot.search.as_mut().expect("search just set");
                        if let Some(x) = search.request() {
                            return Some((x, who));
                        }
                        let full = *full;
                        let (search, _) = slot.search.take().expect("search in progress");
                        play_searched(slot, search.result(), &cfg, full && record);
                    }
                }
            }
        });
        slot.stream = stream;
        out
    }

    fn provide(slot: &mut Slot, eval: &Eval) {
        let Slot { stream, search, .. } = slot;
        let (s, _) = search.as_mut().expect("an evaluation was requested");
        rng::using(stream, || s.provide(eval)); // the root evaluation draws the noise
    }
}

/// Plays the searched card, recording full searches.
fn play_searched(slot: &mut Slot, r: SearchResult, cfg: &AzConfig, record: bool) {
    slot.simulations += r.simulations as u64;
    let temperature = if slot.ply < cfg.temp_plies { cfg.temperature } else { 0.0 };
    let card = r.sample(temperature);
    let obs = slot.env.get_obs();
    if record {
        slot.full_searches += 1;
        let mut opp_hand = [false; N_CARDS];
        for c in &slot.env.players[1 - slot.env.current_player_id].hand {
            opp_hand[canonical_id(c, obs.briscola) as usize] = true;
        }
        slot.pending.push(Pending {
            player: slot.env.current_player_id,
            ply: slot.ply as u8,
            obs: encode(&obs),
            legal: legal_mask(&obs),
            opp_hand,
            result: r,
        });
    }
    slot.env.step_with_seat_draws(action_for(&obs, card).expect("searched card is in hand"));
    slot.ply += 1;
}

fn finish(slot: Slot, out: &mut Samples, games: &mut Vec<GameSummary>) {
    let points = [slot.env.players[0].points, slot.env.players[1].points];
    for d in slot.pending {
        let margin = (points[d.player] - points[1 - d.player]) as f32;
        out.obs.extend(d.obs);
        out.legal.extend(d.legal);
        out.policy.extend(d.result.policy());
        out.outcome.push(margin.signum());
        out.margin.push(margin);
        out.game.push(slot.game);
        out.ply.push(d.ply);
        out.opp_hand.extend(d.opp_hand);
        out.net_value.push(d.result.net_value);
        out.root_value.push(d.result.root_value);
        let net_best = (0..N_CARDS)
            .filter(|&i| d.legal[i])
            .max_by(|&a, &b| d.result.prior[a].total_cmp(&d.result.prior[b]))
            .unwrap_or(0) as u8;
        out.net_best.push(net_best);
        out.search_best.push(d.result.best());
    }
    games.push(GameSummary {
        game: slot.game,
        a_seat: slot.a_seat as u8,
        points,
        full_searches: slot.full_searches,
        simulations: slot.simulations,
        plays: slot.env.played_cards_history.iter().map(|c| canonical_id(c, slot.env.dealer.briscola)).collect(),
        seats: slot.env.turn_history.iter().map(|&s| s as u8).collect(),
        face_up: canonical_id(&slot.env.dealer.briscola_spy, slot.env.dealer.briscola),
        deck: slot.deck,
    });
}

/// Plays games 0..n_games between `players[0]` (A) and `players[1]` (B) on the rayon
/// pool. `paired`: games 2k and 2k+1 share a deal with A's seat swapped; otherwise each
/// game has a random deal, first player and A seat. Results are sorted by game id.
pub fn play_games(players: [Player<'_>; 2], n_games: usize, paired: bool, batch: usize, seed: u64) -> (Samples, Vec<GameSummary>) {
    let g = Games { players, paired, seed };
    let evaluators: Vec<Option<&dyn Evaluator>> = g
        .players
        .iter()
        .map(|p| match p {
            Player::Az { ev, .. } => Some(*ev),
            Player::Agent(_) | Player::Cheat(_) => None,
        })
        .collect();
    let workers = crate::utils::par::current_threads().min(n_games.max(1));
    let parts = crate::utils::par::par_map(workers, |w| {
        let mut queue: VecDeque<u32> = (w..n_games).step_by(workers).map(|i| i as u32).collect();
        let mut slots: Vec<Option<Slot>> = (0..batch.max(1)).map(|_| queue.pop_front().map(|i| g.start(i))).collect();
        let mut samples = Samples::default();
        let mut games = vec![];
        let mut requests: [(Vec<f32>, Vec<usize>); 2] = Default::default();
        loop {
            for r in requests.iter_mut() {
                r.0.clear();
                r.1.clear();
            }
            for (i, entry) in slots.iter_mut().enumerate() {
                while let Some(slot) = entry {
                    match g.advance(slot) {
                        Some((x, who)) => {
                            requests[who].0.extend(x);
                            requests[who].1.push(i);
                            break;
                        }
                        None => {
                            finish(entry.take().expect("slot is active"), &mut samples, &mut games);
                            *entry = queue.pop_front().map(|i| g.start(i));
                        }
                    }
                }
            }
            if requests.iter().all(|r| r.1.is_empty()) {
                break;
            }
            for (who, (obs, ids)) in requests.iter().enumerate() {
                if ids.is_empty() {
                    continue;
                }
                let evals = evaluators[who].expect("only AZ players request evaluations").evaluate_batch(obs);
                for (&i, e) in ids.iter().zip(&evals) {
                    Games::provide(slots[i].as_mut().expect("waiting slot is active"), e);
                }
            }
        }
        (samples, games)
    });
    let mut all = Samples::default();
    let mut games = vec![];
    for (s, gs) in parts {
        all.append(s);
        games.extend(gs);
    }
    sort_by_game(&mut all);
    games.sort_by_key(|x| x.game);
    (all, games)
}

/// Self-play: both seats are the same recording AZ player.
pub fn self_play(ev: &dyn Evaluator, n_games: usize, cfg: &AzConfig, batch: usize, seed: u64) -> (Samples, Vec<GameSummary>) {
    self_play_with(ev, None, n_games, cfg, batch, seed)
}

/// `self_play` with belief-weighted determinization (model, uniform-hand weight).
pub fn self_play_with(
    ev: &dyn Evaluator,
    belief: Option<(&dyn BeliefModel, f64)>,
    n_games: usize,
    cfg: &AzConfig,
    batch: usize,
    seed: u64,
) -> (Samples, Vec<GameSummary>) {
    let p = Player::Az { ev, cfg: *cfg, record: true, belief };
    play_games([p, p], n_games, false, batch, seed)
}

/// Stable sort of the sample rows by game id (decisions keep their order).
fn sort_by_game(s: &mut Samples) {
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by_key(|&i| s.game[i]);
    fn take<T: Copy>(v: &[T], order: &[usize], width: usize) -> Vec<T> {
        order.iter().flat_map(|&i| v[i * width..(i + 1) * width].iter().copied()).collect()
    }
    *s = Samples {
        obs: take(&s.obs, &order, OBS_SIZE),
        legal: take(&s.legal, &order, N_CARDS),
        policy: take(&s.policy, &order, N_CARDS),
        outcome: take(&s.outcome, &order, 1),
        margin: take(&s.margin, &order, 1),
        game: take(&s.game, &order, 1),
        ply: take(&s.ply, &order, 1),
        opp_hand: take(&s.opp_hand, &order, N_CARDS),
        net_value: take(&s.net_value, &order, 1),
        root_value: take(&s.root_value, &order, 1),
        net_best: take(&s.net_best, &order, 1),
        search_best: take(&s.search_best, &order, 1),
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::random::RandomAgent;

    /// Deterministic stand-in network: priors and value from simple observation sums.
    struct Toy(f32);
    impl Evaluator for Toy {
        fn evaluate_batch(&self, obs: &[f32]) -> Vec<Eval> {
            obs.chunks(OBS_SIZE)
                .map(|o| {
                    let mut action = [0.0; N_CARDS];
                    for (i, a) in action.iter_mut().enumerate() {
                        *a = self.0 * (o[i * 50 + 48] - 0.3 * o[i * 50 + 49]); // card points vs rank
                    }
                    let s = o[OBS_SIZE - 8] - o[OBS_SIZE - 7];
                    Eval { action, wdl: [0.4 + 0.3 * s, 0.2, 0.4 - 0.3 * s], margin: s }
                })
                .collect()
        }
    }

    fn cfg() -> AzConfig {
        AzConfig { full_sims: 40, fast_sims: 10, ..AzConfig::self_play() }
    }

    #[test]
    fn self_play_games_complete_with_consistent_samples() {
        let (s, games) = rng::scoped(1, || self_play(&Toy(1.0), 12, &cfg(), 4, 7));
        assert_eq!(games.len(), 12);
        assert!(games.iter().all(|g| g.points[0] + g.points[1] == 120));
        let k = s.len();
        assert!(k > 0 && s.obs.len() == k * OBS_SIZE && s.policy.len() == k * N_CARDS);
        for i in 0..k {
            let pol = &s.policy[i * N_CARDS..(i + 1) * N_CARDS];
            let legal = &s.legal[i * N_CARDS..(i + 1) * N_CARDS];
            assert!((pol.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(pol.iter().zip(legal).all(|(&p, &l)| l || p == 0.0));
            assert!(legal[s.search_best[i] as usize] && legal[s.net_best[i] as usize]);
            // belief labels: the opponent's hand, never a card I hold or one already played
            let opp = &s.opp_hand[i * N_CARDS..(i + 1) * N_CARDS];
            let o = &s.obs[i * OBS_SIZE..(i + 1) * OBS_SIZE];
            let n_opp = opp.iter().filter(|&&x| x).count();
            assert!(n_opp <= 3, "opponent holds {} cards", n_opp);
            for c in (0..N_CARDS).filter(|&c| opp[c]) {
                let r = c * 50;
                assert!(o[r] == 0.0 && o[r + 4] == 0.0, "card {} in my hand or played", c);
                assert!(o[r + 1] == 1.0 || o[r + 3] == 1.0, "card {} neither known nor unseen", c);
            }
        }
        assert_eq!(s.opp_hand.len(), k * N_CARDS);
        assert!(s.game.windows(2).all(|w| w[0] <= w[1]));
        let frac = k as f64 / (12.0 * 40.0); // ~25% of 40 decisions per game
        assert!((0.1..0.45).contains(&frac), "full-search share {}", frac);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn games_do_not_depend_on_batching_or_workers() {
        let run = |batch: usize, threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| self_play(&Toy(1.0), 10, &cfg(), batch, 3)).1
        };
        let a = run(1, 1);
        assert_eq!(a, run(5, 1));
        assert_eq!(a, run(3, 4));
    }

    #[test]
    fn paired_matches_swap_seats_on_the_same_deal() {
        let random = RandomAgent::default();
        let az = Player::Az { ev: &Toy(1.0), cfg: AzConfig::play(20, AzParams::default()), record: false, belief: None };
        let (s, games) = play_games([az, Player::Agent(&random)], 8, true, 3, 5);
        assert!(s.is_empty());
        assert_eq!(games.iter().map(|g| g.a_seat).collect::<Vec<_>>(), vec![0, 1, 0, 1, 0, 1, 0, 1]);
        // With one simulation the search plays the network's top prior: deterministic, so
        // AZ vs itself on paired deals replays exactly (same deck, seat-fixed draws).
        let a = Player::Az { ev: &Toy(1.0), cfg: AzConfig::play(1, AzParams::default()), record: false, belief: None };
        let b = Player::Az { ev: &Toy(1.0), cfg: AzConfig::play(1, AzParams::default()), record: false, belief: None };
        let (_, games) = play_games([a, b], 6, true, 4, 9);
        for pair in games.chunks(2) {
            // identical players swapped between seats replay the same game seat by seat
            assert_eq!(pair[0].points, pair[1].points, "deal {}", pair[0].game / 2);
            assert_ne!(pair[0].a_seat, pair[1].a_seat);
        }
    }

    /// The recorded deck and plays give back every game, and a paired match's decks can also
    /// be rebuilt from its seed (as the lab does for matches played before decks were kept).
    #[test]
    fn recorded_games_replay_exactly() {
        use crate::env::record::{DrawRule, PlayRecord};
        let random = RandomAgent::default();
        let agent = Player::Agent(&random);
        for paired in [true, false] {
            let (_, games) = play_games([agent, agent], 20, paired, 4, 21);
            for g in &games {
                assert_eq!(g.deck[0], g.face_up);
                let record = PlayRecord { deck: g.deck.clone(), starter: g.seats[0] as usize, plays: g.plays.clone(), draws: DrawRule::Seat };
                let env = record.env_at(40).unwrap();
                assert_eq!([env.players[0].points, env.players[1].points], g.points);
                assert_eq!(env.turn_history.iter().map(|&s| s as u8).collect::<Vec<_>>(), g.seats);
                if paired {
                    let deck = paired_deck(21, g.game / 2);
                    assert_eq!(deck.iter().map(|c| canonical_id(c, deck[0].suit)).collect::<Vec<_>>(), g.deck);
                }
            }
        }
    }

    #[test]
    fn cheaters_beat_their_honest_counterpart() {
        use crate::agents::cheat::Reveal;
        use crate::agents::ismcts::ISMCTSAgent;
        let budget = Budget::Iterations(300);
        let honest = ISMCTSAgent::new("i".into(), budget);
        let score = |reveal| {
            let cheat = CheatAgent::new(reveal, budget);
            let (_, games) = play_games([Player::Cheat(&cheat), Player::Agent(&honest)], 200, true, 4, 11);
            let a: i32 = games.iter().map(|g| (g.points[g.a_seat as usize] - 60).signum()).sum();
            0.5 + a as f64 / (2.0 * games.len() as f64)
        };
        let (hand, all) = (score(Reveal::Hand), score(Reveal::All));
        assert!(hand > 0.55, "cheat-hand {}", hand);
        assert!(all > hand - 0.03 && all > 0.6, "cheat-all {} vs cheat-hand {}", all, hand);
    }

    #[test]
    fn two_networks_are_batched_separately() {
        let (strong, weak) = (Toy(1.0), Toy(-1.0));
        let a = Player::Az { ev: &strong, cfg: AzConfig::play(30, AzParams::default()), record: false, belief: None };
        let b = Player::Az { ev: &weak, cfg: AzConfig::play(30, AzParams::default()), record: false, belief: None };
        let (_, games) = play_games([a, b], 20, true, 5, 2);
        assert_eq!(games.len(), 20);
    }
}
