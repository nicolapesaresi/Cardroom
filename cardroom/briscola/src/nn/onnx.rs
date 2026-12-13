//! ONNX Runtime back-end (CPU). One single-threaded session per concurrent caller,
//! from a pool: callers are the search/agent threads themselves, so ORT's own thread
//! pools stay at one thread and do not fight rayon.
//!
//! The runtime is loaded dynamically from `ORT_DYLIB_PATH` (the library shipped with the
//! `onnxruntime` Python wheel; `briscola/__init__.py` sets it, `make ort-path` prints it).
//! The binaries `ort` can download (ORT 1.31) were ~7× slower on Apple silicon and gave
//! wrong batch-1 results with graph optimizations on.
//!
//! Model contract (see `cardroom-python/briscola/export.py`): input `obs` [B, OBS_SIZE]
//! f32; outputs `action` [B, 40], `value` [B, 3] (W/D/L logits), `margin` [B].

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;

use super::{Eval, Evaluator, softmax3};
use crate::env::encoding::{N_CARDS, OBS_SIZE};

fn environment() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let path = std::env::var("ORT_DYLIB_PATH").map_err(|_| {
            "ORT_DYLIB_PATH is not set: point it at libonnxruntime (`make ort-path` prints the one \
             from the onnxruntime Python package)"
                .to_string()
        })?;
        ort::init_from(&path)
            .map_err(|e| format!("cannot load ONNX Runtime from {}: {}", path, e))?
            .with_name("cardroom")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(Clone::clone)
}

pub struct OnnxEvaluator {
    model: Vec<u8>,
    pool: Mutex<Vec<Session>>,
}

impl OnnxEvaluator {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let model = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
        let ev = Self { model, pool: Mutex::new(vec![]) };
        let session = ev.new_session()?; // fail early on a bad model
        let names: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
        for want in ["action", "value", "margin"] {
            if !names.contains(&want) {
                return Err(format!("{}: missing output '{}' (has {:?})", path.display(), want, names));
            }
        }
        ev.pool.lock().unwrap().push(session);
        Ok(ev)
    }

    fn new_session(&self) -> Result<Session, String> {
        let err = |e: ort::Error| e.to_string();
        Session::builder(environment()?)
            .map_err(err)?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| e.to_string())?
            .with_intra_threads(1)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .commit_from_memory(&self.model)
            .map_err(err)
    }

    fn run(&self, session: &mut Session, obs: &[f32]) -> Result<Vec<Eval>, String> {
        let n = obs.len() / OBS_SIZE;
        let input = TensorRef::from_array_view(([n, OBS_SIZE], obs)).map_err(|e| e.to_string())?;
        let outputs = session.run(ort::inputs!["obs" => input]).map_err(|e| e.to_string())?;
        let (_, action) = outputs["action"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, value) = outputs["value"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, margin) = outputs["margin"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        Ok((0..n)
            .map(|i| Eval {
                action: action[i * N_CARDS..(i + 1) * N_CARDS].try_into().expect("40 action scores"),
                wdl: softmax3(&value[i * 3..i * 3 + 3]),
                margin: margin[i],
            })
            .collect())
    }
}

impl Evaluator for OnnxEvaluator {
    fn evaluate_batch(&self, obs: &[f32]) -> Vec<Eval> {
        assert_eq!(obs.len() % OBS_SIZE, 0, "observations must be OBS_SIZE floats each");
        let pooled = self.pool.lock().unwrap().pop();
        let mut session = pooled.unwrap_or_else(|| self.new_session().expect("model loaded once already"));
        let out = self.run(&mut session, obs).expect("ONNX inference");
        self.pool.lock().unwrap().push(session);
        out
    }
}
