//! `cardroom.briscola`: the observation encoding contract, the suit-permutation
//! augmentation and `VecEnv` (many games stepped together for batched network play).

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use briscola::agents::spec::try_make_agent;
use briscola::env::encoding::{self, N_CARDS, OBS_SIZE};
use briscola::utils::vec_games::VecGames;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("N_CARDS", N_CARDS)?;
    m.add("OBS_SIZE", OBS_SIZE)?;
    m.add("CARD_FEATURES", encoding::CARD_FEATURES)?;
    m.add("GLOBAL_FEATURES", encoding::GLOBAL_FEATURES)?;
    m.add("CARD_FEATURE_NAMES", encoding::CARD_FEATURE_NAMES.to_vec())?;
    m.add("GLOBAL_FEATURE_NAMES", encoding::GLOBAL_FEATURE_NAMES.to_vec())?;
    let perms: Vec<(usize, usize, usize, usize)> = encoding::NON_TRUMP_PERMUTATIONS
        .iter()
        .map(|p| (p[0] as usize, p[1] as usize, p[2] as usize, p[3] as usize))
        .collect();
    m.add("NON_TRUMP_PERMUTATIONS", perms)?;
    m.add_class::<VecEnv>()?;
    m.add_class::<Net>()?;
    m.add_function(wrap_pyfunction!(card_name, m)?)?;
    m.add_function(wrap_pyfunction!(self_play, m)?)?;
    m.add_function(wrap_pyfunction!(az_match, m)?)?;
    m.add_function(wrap_pyfunction!(match_games, m)?)?;
    m.add_function(wrap_pyfunction!(posterior_probe, m)?)?;
    m.add_function(wrap_pyfunction!(permute_suits, m)?)?;
    m.add_function(wrap_pyfunction!(rebel_self_play, m)?)?;
    m.add_function(wrap_pyfunction!(rebel_exact_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(pbs_values, m)?)?;
    m.add("PBS_PUBLIC_SIZE", briscola::nn::pbs::PUBLIC_SIZE)?;
    m.add("PBS_CUT_HANDS", briscola::nn::pbs::CUT_HANDS)?;
    Ok(())
}

/// Many Briscola games in flight, stepped together.
///
/// `opponent`: an agent spec (`"bot"`, `"random"`, `"ismcts:1000"`, ...) playing one
/// seat, or `None` for self-play (the caller plays both seats). `paired`: games
/// 2k and 2k+1 share a deck with the caller's seat swapped. `max_games`: stop
/// starting new games after this many. `record`: keep training samples. `seed`:
/// same seed and same actions replay the same games.
#[pyclass(module = "cardroom.briscola")]
struct VecEnv {
    games: VecGames,
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (n_envs, opponent=None, paired=false, max_games=None, record=true, seed=None))]
    fn new(
        n_envs: usize,
        opponent: Option<&str>,
        paired: bool,
        max_games: Option<usize>,
        record: bool,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let opponent = opponent.map(try_make_agent).transpose().map_err(PyValueError::new_err)?;
        let games = VecGames::new(n_envs, opponent, paired, max_games, record, seed).map_err(PyValueError::new_err)?;
        Ok(Self { games })
    }

    /// Games waiting for a decision: `(slot ids [m], obs [m, OBS_SIZE] f32,
    /// legal [m, 40] bool, player to move [m])`. Actions for `step` follow this order.
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let (ids, obs, legal, players) = py.detach(|| self.games.observe());
        let m = ids.len();
        let ids = PyArray1::from_vec(py, ids.into_iter().map(|i| i as i64).collect());
        let obs = PyArray1::from_vec(py, obs).reshape([m, OBS_SIZE])?;
        let legal = PyArray1::from_vec(py, legal).reshape([m, N_CARDS])?;
        let players = PyArray1::from_vec(py, players.into_iter().map(|p| p as i64).collect());
        (ids, obs, legal, players).into_pyobject(py)
    }

    /// Plays one canonical card id per waiting game (in `observe` order), then the
    /// opponent's replies; finished games are recorded and replaced.
    fn step(&mut self, py: Python<'_>, actions: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let actions = actions.as_array().to_vec();
        let games = &mut self.games;
        py.detach(|| games.step(&actions)).map_err(PyValueError::new_err)
    }

    /// Training samples of the games finished since the last call, as a dict of
    /// arrays: obs [k, OBS_SIZE], legal [k, 40], action, outcome (+1/0/−1 for the
    /// deciding player), margin (final points difference), game.
    fn drain_samples<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.games.drain_samples();
        let k = s.len();
        let d = PyDict::new(py);
        d.set_item("obs", PyArray1::from_vec(py, s.obs).reshape([k, OBS_SIZE])?)?;
        d.set_item("legal", PyArray1::from_vec(py, s.legal).reshape([k, N_CARDS])?)?;
        d.set_item("action", PyArray1::from_vec(py, s.action))?;
        d.set_item("outcome", PyArray1::from_vec(py, s.outcome))?;
        d.set_item("margin", PyArray1::from_vec(py, s.margin))?;
        d.set_item("game", PyArray1::from_vec(py, s.game))?;
        Ok(d)
    }

    /// Games finished since the last call: dict of arrays `game`, `caller_seat`
    /// (−1 in self-play), `points0`, `points1`.
    fn drain_results<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.games.drain_results();
        let d = PyDict::new(py);
        d.set_item("game", PyArray1::from_vec(py, r.iter().map(|g| g.game as i64).collect()))?;
        d.set_item("caller_seat", PyArray1::from_vec(py, r.iter().map(|g| g.caller_seat.map_or(-1, |s| s as i64)).collect()))?;
        d.set_item("points0", PyArray1::from_vec(py, r.iter().map(|g| g.points[0] as i64).collect()))?;
        d.set_item("points1", PyArray1::from_vec(py, r.iter().map(|g| g.points[1] as i64).collect()))?;
        Ok(d)
    }

    /// True once all games have finished and no new one will start.
    #[getter]
    fn done(&self) -> bool {
        self.games.is_done()
    }

    #[getter]
    fn games_finished(&self) -> usize {
        self.games.games_finished()
    }
}

/// An ONNX network evaluated by the Rust inference code that the search and the
/// `net:` agents use (so Python can check it against torch).
#[pyclass(module = "cardroom.briscola")]
struct Net {
    evaluator: briscola::nn::onnx::OnnxEvaluator,
}

#[pymethods]
impl Net {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let evaluator = briscola::nn::onnx::OnnxEvaluator::load(path).map_err(PyValueError::new_err)?;
        Ok(Self { evaluator })
    }

    /// `obs [k, OBS_SIZE]` → `(action [k, 40], wdl [k, 3] probabilities, margin [k])`.
    fn evaluate<'py>(&self, py: Python<'py>, obs: PyReadonlyArray2<'py, f32>) -> PyResult<Bound<'py, PyTuple>> {
        use briscola::nn::Evaluator;
        let o = obs.as_array();
        if o.ncols() != OBS_SIZE {
            return Err(PyValueError::new_err(format!("obs must have {} columns", OBS_SIZE)));
        }
        let flat: Vec<f32> = o.iter().copied().collect();
        let k = o.nrows();
        let evals = py.detach(|| if k == 0 { vec![] } else { self.evaluator.evaluate_batch(&flat) });
        let action: Vec<f32> = evals.iter().flat_map(|e| e.action).collect();
        let wdl: Vec<f32> = evals.iter().flat_map(|e| e.wdl).collect();
        let margin: Vec<f32> = evals.iter().map(|e| e.margin).collect();
        let action = PyArray1::from_vec(py, action).reshape([k, N_CARDS])?;
        let wdl = PyArray1::from_vec(py, wdl).reshape([k, 3])?;
        (action, wdl, PyArray1::from_vec(py, margin)).into_pyobject(py)
    }
}

fn games_dict<'py>(py: Python<'py>, games: &[briscola::utils::az_games::GameSummary]) -> PyResult<Bound<'py, PyDict>> {
    let g = PyDict::new(py);
    g.set_item("game", PyArray1::from_vec(py, games.iter().map(|x| x.game as i64).collect()))?;
    g.set_item("a_seat", PyArray1::from_vec(py, games.iter().map(|x| x.a_seat as i64).collect()))?;
    g.set_item("points0", PyArray1::from_vec(py, games.iter().map(|x| x.points[0] as i64).collect()))?;
    g.set_item("points1", PyArray1::from_vec(py, games.iter().map(|x| x.points[1] as i64).collect()))?;
    g.set_item("full_searches", PyArray1::from_vec(py, games.iter().map(|x| x.full_searches as i64).collect()))?;
    g.set_item("simulations", PyArray1::from_vec(py, games.iter().map(|x| x.simulations as i64).collect()))?;
    let n = games.len();
    // the shuffled deck, dealt from the end (canonical ids, trump = suit 0): [n, 40]
    g.set_item("deck", PyArray1::from_vec(py, games.iter().flat_map(|x| x.deck.clone()).collect()).reshape([n, N_CARDS])?)?;
    // cards played in order (canonical ids) and who played them: [n, 40]
    let full = |v: &Vec<u8>| v.len() == N_CARDS;
    if games.iter().all(|x| full(&x.plays) && full(&x.seats)) {
        g.set_item("plays", PyArray1::from_vec(py, games.iter().flat_map(|x| x.plays.clone()).collect()).reshape([n, N_CARDS])?)?;
        g.set_item("seats", PyArray1::from_vec(py, games.iter().flat_map(|x| x.seats.clone()).collect()).reshape([n, N_CARDS])?)?;
    }
    g.set_item("face_up", PyArray1::from_vec(py, games.iter().map(|x| x.face_up).collect()))?;
    Ok(g)
}

fn load_net(path: &str) -> PyResult<briscola::nn::onnx::OnnxEvaluator> {
    briscola::nn::onnx::OnnxEvaluator::load(path).map_err(PyValueError::new_err)
}

fn belief_ref(b: &Option<(briscola::nn::onnx::OnnxEvaluator, f64)>) -> Option<(&dyn briscola::agents::belief::BeliefModel, f64)> {
    b.as_ref().map(|(m, e)| (m as &dyn briscola::agents::belief::BeliefModel, *e))
}

/// An optional belief model (ONNX with a `belief` output) with its uniform-hand weight.
fn load_belief(path: Option<&str>, eps: f64) -> PyResult<Option<(briscola::nn::onnx::OnnxEvaluator, f64)>> {
    if !(0.0..=1.0).contains(&eps) {
        return Err(PyValueError::new_err("belief_eps must be in [0, 1]"));
    }
    path.map(|p| briscola::nn::onnx::OnnxEvaluator::load_belief(p).map(|m| (m, eps)).map_err(PyValueError::new_err))
        .transpose()
}

/// AZ-ISMCTS self-play with the ONNX network at `model`, leaves batched across games
/// (`batch` games in flight per thread). Returns `(samples, games)`:
/// samples (full searches only): obs, legal, policy (root visits), outcome, margin,
/// game, ply, opp_hand (the opponent's true hand, canonical ids), net_value, root_value,
/// net_best, search_best; `belief_model`: ONNX with a `belief` output for belief-weighted
/// determinization (uniform hand mixed in with `belief_eps`);
/// games: game, a_seat, points0, points1, full_searches, simulations.
#[pyfunction]
#[pyo3(signature = (model, n_games, seed=0, full_sims=800, fast_sims=200, p_full=0.25, temp_plies=10,
    temperature=1.0, c_puct=1.25, margin_weight=0.05, prior_evals=1, dirichlet_alpha=1.0, dirichlet_eps=0.25, batch=32,
    belief_model=None, belief_eps=0.1))]
#[allow(clippy::too_many_arguments)]
fn self_play<'py>(
    py: Python<'py>,
    model: &str,
    n_games: usize,
    seed: u64,
    full_sims: usize,
    fast_sims: usize,
    p_full: f64,
    temp_plies: usize,
    temperature: f32,
    c_puct: f32,
    margin_weight: f32,
    prior_evals: u32,
    dirichlet_alpha: f32,
    dirichlet_eps: f32,
    batch: usize,
    belief_model: Option<&str>,
    belief_eps: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    use briscola::agents::az::AzParams;
    use briscola::utils::az_games::{AzConfig, self_play_with as run};
    if prior_evals == 0 || batch == 0 || !(0.0..=1.0).contains(&p_full) {
        return Err(PyValueError::new_err("need prior_evals >= 1, batch >= 1 and 0 <= p_full <= 1"));
    }
    let ev = load_net(model)?;
    let cfg = AzConfig {
        full_sims,
        fast_sims,
        p_full,
        temp_plies,
        temperature,
        params: AzParams { c_puct, margin_weight, prior_evals, dirichlet_alpha, dirichlet_eps, ..AzParams::default() },
        oracle: None,
    };
    let belief = load_belief(belief_model, belief_eps)?;
    let b = belief_ref(&belief);
    let (s, games) = py.detach(|| run(&ev, b, n_games, &cfg, batch, seed));
    let k = s.len();
    let d = PyDict::new(py);
    d.set_item("obs", PyArray1::from_vec(py, s.obs).reshape([k, OBS_SIZE])?)?;
    d.set_item("legal", PyArray1::from_vec(py, s.legal).reshape([k, N_CARDS])?)?;
    d.set_item("policy", PyArray1::from_vec(py, s.policy).reshape([k, N_CARDS])?)?;
    d.set_item("outcome", PyArray1::from_vec(py, s.outcome))?;
    d.set_item("margin", PyArray1::from_vec(py, s.margin))?;
    d.set_item("game", PyArray1::from_vec(py, s.game.into_iter().map(i64::from).collect()))?;
    d.set_item("ply", PyArray1::from_vec(py, s.ply.into_iter().map(i64::from).collect()))?;
    d.set_item("opp_hand", PyArray1::from_vec(py, s.opp_hand).reshape([k, N_CARDS])?)?;
    d.set_item("net_value", PyArray1::from_vec(py, s.net_value))?;
    d.set_item("root_value", PyArray1::from_vec(py, s.root_value))?;
    d.set_item("net_best", PyArray1::from_vec(py, s.net_best.into_iter().map(i64::from).collect()))?;
    d.set_item("search_best", PyArray1::from_vec(py, s.search_best.into_iter().map(i64::from).collect()))?;
    (d, games_dict(py, &games)?).into_pyobject(py)
}

/// Paired match: AZ-ISMCTS with `model` (player A, `sims` per move, no noise) against
/// `opponent`, an agent spec (`"bot"`, `"ismcts:1000"`, `"net:x.onnx"`, ...), or against
/// AZ with `opponent_model` (`opponent_sims`, `opponent_c_puct`, `opponent_prior_evals`
/// default to A's; both networks batched). Returns
/// the games dict (game, a_seat, points0, points1, ...); games 2k and 2k+1 share a deal.
#[pyfunction]
#[pyo3(signature = (model, rounds, opponent=None, opponent_model=None, sims=800, opponent_sims=None, seed=0,
    c_puct=1.25, margin_weight=0.05, prior_evals=1, batch=32, opponent_c_puct=None, opponent_prior_evals=None,
    belief_model=None, opponent_belief_model=None, belief_eps=0.1))]
#[allow(clippy::too_many_arguments)]
fn az_match<'py>(
    py: Python<'py>,
    model: &str,
    rounds: usize,
    opponent: Option<&str>,
    opponent_model: Option<&str>,
    sims: usize,
    opponent_sims: Option<usize>,
    seed: u64,
    c_puct: f32,
    margin_weight: f32,
    prior_evals: u32,
    batch: usize,
    opponent_c_puct: Option<f32>,
    opponent_prior_evals: Option<u32>,
    belief_model: Option<&str>,
    opponent_belief_model: Option<&str>,
    belief_eps: f64,
) -> PyResult<Bound<'py, PyDict>> {
    use briscola::agents::az::AzParams;
    use briscola::utils::az_games::{AzConfig, Player, play_games};
    if prior_evals == 0 || batch == 0 || sims == 0 {
        return Err(PyValueError::new_err("need sims, prior_evals and batch >= 1"));
    }
    let params = AzParams { c_puct, margin_weight, prior_evals, ..AzParams::default() };
    let ev = load_net(model)?;
    let belief_a = load_belief(belief_model, belief_eps)?;
    let belief_b = load_belief(opponent_belief_model, belief_eps)?;
    if belief_b.is_some() && opponent_model.is_none() {
        return Err(PyValueError::new_err("opponent_belief_model needs opponent_model"));
    }
    let a = Player::Az { ev: &ev, cfg: AzConfig::play(sims, params), record: false, belief: belief_ref(&belief_a) };
    let games = match (opponent, opponent_model) {
        (Some(spec), None) => {
            let agent = try_make_agent(spec).map_err(PyValueError::new_err)?;
            py.detach(|| play_games([a, Player::Agent(agent.as_ref())], 2 * rounds, true, batch, seed).1)
        }
        (None, Some(path)) => {
            let ev_b = load_net(path)?;
            let params_b = AzParams {
                c_puct: opponent_c_puct.unwrap_or(c_puct),
                prior_evals: opponent_prior_evals.unwrap_or(prior_evals).max(1),
                ..params
            };
            let b = Player::Az { ev: &ev_b, cfg: AzConfig::play(opponent_sims.unwrap_or(sims), params_b), record: false, belief: belief_ref(&belief_b) };
            py.detach(|| play_games([a, b], 2 * rounds, true, batch, seed).1)
        }
        _ => return Err(PyValueError::new_err("give exactly one of opponent (agent spec) or opponent_model (ONNX path)")),
    };
    games_dict(py, &games)
}

enum OwnedPlayer {
    Az(briscola::nn::onnx::OnnxEvaluator, briscola::utils::az_games::AzConfig, Option<(briscola::nn::onnx::OnnxEvaluator, f64)>),
    Agent(Box<dyn briscola::agents::BriscolaAgent>),
    Cheat(briscola::agents::cheat::CheatAgent),
}

impl OwnedPlayer {
    /// `az:<model.onnx>[:sims][:c=X][:mw=Y][:pe=K][:belief=<model.onnx>][:be=E][:oracle=λ][:keyed]`, `cheat-hand:N`,
    /// `cheat-all:N`, or any agent spec.
    fn parse(spec: &str) -> PyResult<Self> {
        use briscola::agents::algorithms::budget::Budget;
        use briscola::agents::az::AzParams;
        use briscola::agents::cheat::{CheatAgent, Reveal};
        use briscola::utils::az_games::AzConfig;
        let bad = |m: String| PyValueError::new_err(format!("{}: {}", spec, m));
        let mut parts = spec.split(':');
        match parts.next().unwrap_or_default() {
            "az" => {
                let path = parts.next().ok_or_else(|| bad("az needs a model path".into()))?;
                let (mut sims, mut p) = (800usize, AzParams::default());
                let (mut belief, mut eps, mut oracle) = (None, None, None);
                for part in parts {
                    match part.split_once('=') {
                        None if part == "keyed" => p.info.keyed = true,
                        None => sims = part.parse().map_err(|_| bad(format!("bad sims '{}'", part)))?,
                        Some(("c", v)) => p.c_puct = v.parse().map_err(|_| bad(format!("bad c '{}'", v)))?,
                        Some(("mw", v)) => p.margin_weight = v.parse().map_err(|_| bad(format!("bad mw '{}'", v)))?,
                        Some(("pe", v)) => p.prior_evals = v.parse::<u32>().map_err(|_| bad(format!("bad pe '{}'", v)))?.max(1),
                        Some(("belief", v)) => belief = Some(v.to_string()),
                        // evaluation only: oracle beliefs λ·truth + (1−λ)·uniform (cheats)
                        Some(("oracle", v)) => {
                            oracle = Some(v.parse::<f64>().ok().filter(|l| (0.0..=1.0).contains(l)).ok_or_else(|| bad(format!("bad oracle '{}'", v)))?)
                        }
                        Some(("be", v)) => {
                            eps = Some(v.parse::<f64>().ok().filter(|e| (0.0..=1.0).contains(e)).ok_or_else(|| bad(format!("bad be '{}'", v)))?)
                        }
                        Some((k, _)) => return Err(bad(format!("unknown az option '{}'", k))),
                    }
                }
                if eps.is_some() && belief.is_none() {
                    return Err(bad("be= needs belief=<model.onnx>".into()));
                }
                let belief = belief
                    .map(|b| briscola::nn::onnx::OnnxEvaluator::load_belief(&b).map_err(PyValueError::new_err))
                    .transpose()?
                    .map(|m| (m, eps.unwrap_or(briscola::agents::belief::DEFAULT_BELIEF_EPS)));
                if oracle.is_some() && belief.is_some() {
                    return Err(bad("oracle= and belief= exclude each other".into()));
                }
                Ok(Self::Az(load_net(path)?, AzConfig { oracle, ..AzConfig::play(sims.max(1), p) }, belief))
            }
            kind @ ("cheat-hand" | "cheat-all") => {
                let n: usize = parts.next().unwrap_or("30000").parse().map_err(|_| bad("bad budget".into()))?;
                let reveal = if kind == "cheat-hand" { Reveal::Hand } else { Reveal::All };
                Ok(Self::Cheat(CheatAgent::new(reveal, Budget::Iterations(n.max(1)))))
            }
            _ => Ok(Self::Agent(try_make_agent(spec).map_err(PyValueError::new_err)?)),
        }
    }

    fn player(&self) -> briscola::utils::az_games::Player<'_> {
        use briscola::utils::az_games::Player;
        match self {
            Self::Az(ev, cfg, belief) => Player::Az {
                ev,
                cfg: *cfg,
                record: false,
                belief: belief.as_ref().map(|(m, e)| (m as &dyn briscola::agents::belief::BeliefModel, *e)),
            },
            Self::Agent(a) => Player::Agent(a.as_ref()),
            Self::Cheat(c) => Player::Cheat(c),
        }
    }
}

/// Paired match between any two players: `az:<model.onnx>[:sims][:c=X][:mw=Y][:pe=K]`
/// (`:belief=<model.onnx>[:be=E]`: belief-weighted determinization; also for `ismcts:`),
/// `cheat-hand:N` / `cheat-all:N` (ISMCTS that sees the opponent's hand / the whole
/// deal: evaluation references only), or any agent spec. Games 2k and 2k+1 share a
/// deal with seats swapped; AZ leaves are batched across games. Returns the games dict.
#[pyfunction]
#[pyo3(signature = (a, b, rounds, seed=0, batch=32))]
fn match_games<'py>(py: Python<'py>, a: &str, b: &str, rounds: usize, seed: u64, batch: usize) -> PyResult<Bound<'py, PyDict>> {
    use briscola::utils::az_games::play_games;
    let (pa, pb) = (OwnedPlayer::parse(a)?, OwnedPlayer::parse(b)?);
    let games = py.detach(|| play_games([pa.player(), pb.player()], 2 * rounds, true, batch.max(1), seed).1);
    games_dict(py, &games)
}

/// Policy-posterior probe (belief "C", evaluation only): `agent` (an agent spec, e.g.
/// `az:<net>:800`) plays `games` games against itself; at every decision while the deck
/// is not empty the mover's beliefs about the opponent's hand are recorded. Methods, in
/// order: uniform, the belief model `belief` (if given), then the exact posterior under
/// `net`'s raw policy for each `(tau, eps)` in `models`. Returns a dict: ply [n],
/// unseen [n, 40] bool, truth [n, 40] bool, probs [methods, n, 40] f32.
#[pyfunction]
#[pyo3(signature = (agent, net, models, games, seed=0, belief=None))]
fn posterior_probe<'py>(
    py: Python<'py>,
    agent: &str,
    net: &str,
    models: Vec<(f32, f32)>,
    games: usize,
    seed: u64,
    belief: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    use briscola::agents::belief::posterior::{Emission, probe};
    let agent = try_make_agent(agent).map_err(PyValueError::new_err)?;
    let net = load_net(net)?;
    let belief = load_belief(belief, 0.0)?;
    let models: Vec<Emission> = models.into_iter().map(|(tau, eps)| Emission { tau, eps }).collect();
    if models.iter().any(|m| m.tau <= 0.0 || !(0.0..=1.0).contains(&m.eps)) {
        return Err(PyValueError::new_err("models need tau > 0 and eps in [0, 1]"));
    }
    let rows = py.detach(|| {
        probe(agent.as_ref(), &net, belief.as_ref().map(|(b, _)| b as &dyn briscola::agents::belief::BeliefModel), &models, games, seed)
    });
    let n = rows.len();
    let methods = rows.first().map_or(0, |r| r.probs.len());
    let bitsv = |m: u64| (0..N_CARDS).map(move |c| m >> c & 1 == 1);
    let d = PyDict::new(py);
    d.set_item("ply", PyArray1::from_vec(py, rows.iter().map(|r| r.ply as i64).collect()))?;
    d.set_item("unseen", PyArray1::from_vec(py, rows.iter().flat_map(|r| bitsv(r.unseen)).collect()).reshape([n, N_CARDS])?)?;
    d.set_item("truth", PyArray1::from_vec(py, rows.iter().flat_map(|r| bitsv(r.truth)).collect()).reshape([n, N_CARDS])?)?;
    let mut probs = Vec::with_capacity(methods * n * N_CARDS);
    for m in 0..methods {
        for r in &rows {
            probs.extend_from_slice(&r.probs[m]);
        }
    }
    d.set_item("probs", PyArray1::from_vec(py, probs).reshape([methods, n, N_CARDS])?)?;
    Ok(d)
}

/// Human-readable name of a canonical card id, e.g. `"A trump"`, `"3 s1"`.
#[pyfunction]
fn card_name(id: usize) -> PyResult<String> {
    if id >= N_CARDS {
        return Err(PyValueError::new_err(format!("card id {} out of range", id)));
    }
    const FACES: [&str; 10] = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
    let suit = match id / 10 {
        0 => "trump".to_string(),
        s => format!("s{}", s),
    };
    Ok(format!("{} {}", FACES[id % 10], suit))
}

type Permuted<'py> = (
    Option<Bound<'py, PyArray2<f32>>>,
    Option<Bound<'py, PyArray2<bool>>>,
    Option<Bound<'py, PyArray1<i64>>>,
    Option<Bound<'py, PyArray2<f32>>>,
);

/// Relabels the non-trump suits of a batch with `perm` (one of
/// `NON_TRUMP_PERMUTATIONS`; it maps canonical suit `s` to `perm[s]`). Any of
/// `obs [k, OBS_SIZE]`, `legal [k, 40]`, `cards [k]` (card ids) and
/// `policy [k, 40]` may be given; returns `(obs, legal, cards, policy)`, `None`
/// where not given.
#[pyfunction]
#[pyo3(signature = (perm, obs=None, legal=None, cards=None, policy=None))]
fn permute_suits<'py>(
    py: Python<'py>,
    perm: [u8; 4],
    obs: Option<PyReadonlyArray2<'py, f32>>,
    legal: Option<PyReadonlyArray2<'py, bool>>,
    cards: Option<PyReadonlyArray1<'py, i64>>,
    policy: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Permuted<'py>> {
    let map = encoding::card_permutation(perm)
        .ok_or_else(|| PyValueError::new_err(format!("not a non-trump suit permutation: {:?}", perm)))?;

    let obs = obs
        .map(|o| {
            let o = o.as_array();
            if o.ncols() != OBS_SIZE {
                return Err(PyValueError::new_err(format!("obs must have {} columns", OBS_SIZE)));
            }
            let mut out = Array2::<f32>::zeros(o.raw_dim());
            for (src, mut dst) in o.rows().into_iter().zip(out.rows_mut()) {
                let src = src.to_vec();
                encoding::permute_obs(perm, &src, dst.as_slice_mut().expect("fresh array is contiguous"));
            }
            Ok(out.into_pyarray(py))
        })
        .transpose()?;

    // per-card columns: new column map[old] takes old column `old`
    fn columns<'py, T: Copy + Default + numpy::Element>(
        py: Python<'py>,
        a: Option<PyReadonlyArray2<'py, T>>,
        map: &[u8; N_CARDS],
    ) -> PyResult<Option<Bound<'py, PyArray2<T>>>> {
        a.map(|a| {
            let a = a.as_array();
            if a.ncols() != N_CARDS {
                return Err(PyValueError::new_err(format!("expected {} columns", N_CARDS)));
            }
            let mut out = Array2::<T>::default(a.raw_dim());
            for (old, &new) in map.iter().enumerate() {
                out.column_mut(new as usize).assign(&a.column(old));
            }
            Ok(out.into_pyarray(py))
        })
        .transpose()
    }
    let legal = columns(py, legal, &map)?;
    let policy = columns(py, policy, &map)?;

    let cards = cards
        .map(|c| {
            c.as_array()
                .iter()
                .map(|&id| match usize::try_from(id).ok().filter(|&i| i < N_CARDS) {
                    Some(i) => Ok(map[i] as i64),
                    None => Err(PyValueError::new_err(format!("card id {} out of range", id))),
                })
                .collect::<PyResult<Array1<i64>>>()
                .map(|a| a.into_pyarray(py))
        })
        .transpose()?;

    Ok((obs, legal, cards, policy))
}

fn examples_dict<'py>(py: Python<'py>, e: briscola::utils::rebel_games::Examples) -> PyResult<Bound<'py, PyDict>> {
    use briscola::nn::pbs::{CUT_HANDS, PUBLIC_SIZE};
    let n = e.len();
    let d = PyDict::new(py);
    let shaped = |v: Vec<f32>, shape: &[usize]| numpy::ndarray::ArrayD::from_shape_vec(shape.to_vec(), v).expect("shape");
    d.set_item("public", shaped(e.public, &[n, PUBLIC_SIZE]).into_pyarray(py))?;
    d.set_item("ranges", shaped(e.ranges, &[n, 2, CUT_HANDS]).into_pyarray(py))?;
    d.set_item("targets", shaped(e.targets, &[n, 4, CUT_HANDS]).into_pyarray(py))?;
    let mask = numpy::ndarray::ArrayD::from_shape_vec(vec![n, 2, CUT_HANDS], e.mask).expect("shape");
    d.set_item("mask", mask.into_pyarray(py))?;
    d.set_item("trick", Array1::from(e.trick).into_pyarray(py))?;
    d.set_item("game", Array1::from(e.game).into_pyarray(py))?;
    Ok(d)
}

/// ReBeL self-play with the PBS value network `model`: `games` games on all cores (network
/// on one thread per game). Returns `(examples, stats)`: examples are the value network's
/// training data (public [n, PUBLIC_SIZE], ranges [n, 2, 820], targets [n, 4, 820]: result
/// and margin of the next leader's hands then the other's, mask [n, 2, 820], trick [n], game
/// [n]); stats: searches. `end_deck`: search to the end of the game once at most this many
/// cards are left to draw (`None`: always stop at the network after one trick).
#[pyfunction]
#[pyo3(signature = (model, games, iterations=100, margin_weight=0.05, explore=0.25, mix=0.01, seed=0, end_deck=Some(briscola::agents::algorithms::cfr::END_DECK)))]
fn rebel_self_play<'py>(
    py: Python<'py>,
    model: &str,
    games: usize,
    iterations: usize,
    margin_weight: f32,
    explore: f64,
    mix: f32,
    seed: u64,
    end_deck: Option<usize>,
) -> PyResult<Bound<'py, PyTuple>> {
    use briscola::agents::algorithms::cfr::Utility;
    use briscola::utils::rebel_games::{RebelConfig, self_play};
    let net = briscola::nn::pbs::PbsNet::load(model, 1).map_err(PyValueError::new_err)?;
    let cfg = RebelConfig { iterations: iterations.max(1), utility: Utility::win_first(margin_weight), explore, mix, end_deck };
    let (e, searches) = py.detach(|| self_play(&net, games, &cfg, seed));
    let stats = PyDict::new(py);
    stats.set_item("searches", searches)?;
    (examples_dict(py, e)?, stats).into_pyobject(py)
}

/// `n` fixed cuts before the last draw with exact targets (same layout as `rebel_self_play`).
#[pyfunction]
#[pyo3(signature = (n, seed=0))]
fn rebel_exact_cuts<'py>(py: Python<'py>, n: usize, seed: u64) -> PyResult<Bound<'py, PyDict>> {
    let e = py.detach(|| briscola::utils::rebel_games::exact_last_cuts(n, seed));
    examples_dict(py, e)
}

/// Runs the exported PBS value network from Rust (to check it against PyTorch).
#[pyfunction]
fn pbs_values<'py>(
    py: Python<'py>,
    model: &str,
    public: PyReadonlyArray2<'py, f32>,
    ranges: PyReadonlyArray2<'py, f32>,
    hands: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let net = briscola::nn::pbs::PbsNet::load(model, 1).map_err(PyValueError::new_err)?;
    let n = public.as_array().nrows();
    let v = net
        .values(public.as_slice()?, ranges.as_slice()?, hands.as_slice()?)
        .map_err(PyValueError::new_err)?;
    let h = hands.len()?;
    Ok(Array2::from_shape_vec((n, 4 * h), v).map_err(|e| PyValueError::new_err(e.to_string()))?.into_pyarray(py))
}
