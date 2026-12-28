use godot::prelude::*;
use std::sync::Arc;
use std::thread::JoinHandle;
use briscola::agents::BriscolaAgent;
use briscola::agents::spec::try_make_agent;
use crate::briscola_game::BriscolaEnvNode;

/// Any agent built from a spec name (`agents::spec`), e.g. `bot`, `ismcts:1000ms:c=0.7` or
/// the network agents `az:<model.onnx>:800:mw=0.5:belief=<model.onnx>:keyed`,
/// `net:<model.onnx>` and `rebel:<model.onnx>:100:mw=0.5`. Model paths must be absolute file
/// paths (`ProjectSettings.globalize_path`).
///
/// `select_action` searches on the calling (main) thread. `start_action` + `poll_action`
/// search on a background thread so the UI keeps running: Godot objects stay on the main
/// thread, only the observation and the agent cross over.
#[derive(GodotClass)]
#[class(base=Node)]
pub struct SpecAgentNode {
    inner: Option<Arc<dyn BriscolaAgent>>,
    pending: Option<JoinHandle<i32>>,
    base: Base<Node>,
}

#[godot_api]
impl INode for SpecAgentNode {
    fn init(base: Base<Node>) -> Self {
        Self { inner: None, pending: None, base }
    }
}

#[godot_api]
impl SpecAgentNode {
    /// Builds the agent; returns "" on success, else the error (bad spec, missing model,
    /// ONNX Runtime not found).
    #[func]
    fn configure(&mut self, spec: GString) -> GString {
        match try_make_agent(&spec.to_string()) {
            Ok(agent) => {
                self.inner = Some(Arc::from(agent));
                GString::new()
            }
            Err(e) => {
                self.inner = None;
                GString::from(e.as_str())
            }
        }
    }

    #[func]
    fn select_action(&self, env: Gd<BriscolaEnvNode>) -> i32 {
        let agent = self.inner.as_ref().expect("SpecAgentNode used before a successful configure");
        agent.select_action(env.bind().inner.get_obs()).idx() as i32
    }

    /// Starts choosing a move for the current position on a background thread; collect it
    /// with `poll_action`. A move still being chosen is abandoned (it finishes unseen).
    #[func]
    fn start_action(&mut self, env: Gd<BriscolaEnvNode>) {
        let agent = self.inner.clone().expect("SpecAgentNode used before a successful configure");
        let obs = env.bind().inner.get_obs();
        self.pending = Some(std::thread::spawn(move || agent.select_action(obs).idx() as i32));
    }

    /// The move started by `start_action` once it is chosen (an action index), -1 while it is
    /// not, -2 if the agent crashed.
    #[func]
    fn poll_action(&mut self) -> i32 {
        if !self.pending.as_ref().is_some_and(|h| h.is_finished()) {
            return -1;
        }
        self.pending.take().expect("checked above").join().unwrap_or(-2)
    }
}
