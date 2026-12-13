//! Network agent without search: plays the highest-scoring legal card of an
//! [`Evaluator`] (the raw policy of an AZ net, or the greedy Q of a DMC net).

use std::sync::Arc;

use super::generic::BriscolaAgent;
use crate::env::encoding::{action_for, encode, legal_mask};
use crate::env::env::BriscolaObs;
use crate::env::player::BriscolaAction;
use crate::nn::Evaluator;

pub struct NetAgent {
    name: String,
    evaluator: Arc<dyn Evaluator>,
}

impl NetAgent {
    pub fn new(name: String, evaluator: Arc<dyn Evaluator>) -> Self {
        Self { name, evaluator }
    }
}

impl BriscolaAgent for NetAgent {
    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        let eval = self.evaluator.evaluate(&encode(&obs));
        let card = eval.best_legal(&legal_mask(&obs)).expect("a legal card");
        action_for(&obs, card).expect("legal card is in hand")
    }

    fn name(&self) -> &str {
        &self.name
    }
}
