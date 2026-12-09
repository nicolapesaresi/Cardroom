use godot::prelude::*;
use briscola::agents::random::RandomAgent;
use briscola::agents::bot::BotAgent;
use briscola::agents::mcts::MCTSAgent;
use briscola::agents::ismcts::ISMCTSAgent;
use briscola::agents::algorithms::budget::Budget;
use std::time::Duration;
use briscola::agents::generic::BriscolaAgent;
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

/// ISMCTS with a 1 s thinking budget per move (the search runs on the main thread).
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
    #[func]
    fn select_action(&self, env: Gd<BriscolaEnvNode>) -> i32 {
        self.inner.select_action(env.bind().inner.get_obs()).idx() as i32
    }
}
