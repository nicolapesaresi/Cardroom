use godot::prelude::*;
use briscola::agents::random::RandomAgent;
use briscola::agents::bot::BotAgent;
use briscola::agents::mcts::MCTSAgent;
use briscola::agents::ismcts::{ISMCTSAgent, Rollout};
use briscola::agents::algorithms::budget::Budget;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;
use briscola::agents::BriscolaAgent;
use briscola::agents::spec::try_make_agent;
use crate::briscola_game::BriscolaEnvNode;

#[derive(GodotClass)]
#[class(base=Node)]
pub struct RandomAgentNode {
    inner: RandomAgent,
    base: Base<Node>,
}

#[godot_api]
impl INode for RandomAgentNode {
    fn init(base: Base<Node>) -> Self {
        Self { inner: RandomAgent::default(), base }
    }
}

#[godot_api]
impl RandomAgentNode {
    #[func]
    fn select_action(&self, env: Gd<BriscolaEnvNode>) -> i32 {
        self.inner.select_action(env.bind().inner.get_obs()).idx() as i32
    }
}

#[derive(GodotClass)]
#[class(base=Node)]
pub struct BotAgentNode {
    inner: BotAgent,
    base: Base<Node>,
}

#[godot_api]
impl INode for BotAgentNode {
    fn init(base: Base<Node>) -> Self {
        Self { inner: BotAgent::default(), base }
    }
}

#[godot_api]
impl BotAgentNode {
    #[func]
    fn select_action(&self, env: Gd<BriscolaEnvNode>) -> i32 {
        self.inner.select_action(env.bind().inner.get_obs()).idx() as i32
    }
}

#[derive(GodotClass)]
#[class(base=Node)]
pub struct MCTSAgentNode {
    inner: MCTSAgent,
    base: Base<Node>,
}

#[godot_api]
impl INode for MCTSAgentNode {
    fn init(base: Base<Node>) -> Self {
        Self { inner: MCTSAgent::default(), base }
    }
}

#[godot_api]
impl MCTSAgentNode {
    #[func]
    fn select_action(&self, env: Gd<BriscolaEnvNode>) -> i32 {
        self.inner.select_action(env.bind().inner.get_obs()).idx() as i32
    }
}

/// ISMCTS, 1 s per move unless `configure` is called (the search runs on the main thread).
#[derive(GodotClass)]
#[class(base=Node)]
pub struct ISMCTSAgentNode {
    inner: ISMCTSAgent,
    base: Base<Node>,
}

#[godot_api]
impl INode for ISMCTSAgentNode {
    fn init(base: Base<Node>) -> Self {
        let budget = Budget::Time(Duration::from_millis(1000));
        Self { inner: ISMCTSAgent::new("ISMCTS".to_string(), budget), base }
    }
}

#[godot_api]
impl ISMCTSAgentNode {
    /// Rebuilds the agent. With `use_time` each move gets `time_ms` milliseconds,
    /// otherwise `iterations` iterations. `bot_rollout` picks Bot-rule playouts
    /// over random ones.
    #[func]
    fn configure(&mut self, use_time: bool, time_ms: i64, iterations: i64, bot_rollout: bool, exploration: f64, threads: i64) {
        let budget = if use_time {
            Budget::Time(Duration::from_millis(time_ms.max(1) as u64))
        } else {
            Budget::Iterations(iterations.max(1) as usize)
        };
        let rollout = if bot_rollout { Rollout::Bot } else { Rollout::Random };
        self.inner = ISMCTSAgent::new("ISMCTS".to_string(), budget)
            .with_rollout(rollout)
            .with_exploration(exploration)
            .with_threads(threads.max(1) as usize);
    }

    #[func]
    fn select_action(&self, env: Gd<BriscolaEnvNode>) -> i32 {
        self.inner.select_action(env.bind().inner.get_obs()).idx() as i32
    }
}

/// Any agent built from a spec name (`agents::spec`), e.g. the network agents
/// `az:<model.onnx>:800:mw=0.5:belief=<model.onnx>:keyed`, `net:<model.onnx>` or
/// `rebel:<model.onnx>:100:mw=0.5`. Model paths must be absolute file paths
/// (`ProjectSettings.globalize_path`).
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

    /// The move started by `start_action` once it is chosen (an action index), else -1.
    #[func]
    fn poll_action(&mut self) -> i32 {
        if !self.pending.as_ref().is_some_and(|h| h.is_finished()) {
            return -1;
        }
        self.pending.take().expect("checked above").join().expect("agent thread panicked")
    }
}
