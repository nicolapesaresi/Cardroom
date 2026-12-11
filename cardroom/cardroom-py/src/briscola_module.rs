//! `cardroom.briscola`: the observation encoding contract, the suit-permutation
//! augmentation and `VecEnv` (many games stepped together for batched network play).

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use briscola::agents::utils::try_make_agent;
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
    m.add_function(wrap_pyfunction!(card_name, m)?)?;
    m.add_function(wrap_pyfunction!(permute_suits, m)?)?;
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
