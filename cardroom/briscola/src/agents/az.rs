//! AZ-ISMCTS agent: the network-guided search of `algorithms::az`, optionally with
//! belief-weighted determinization (`belief`).

use std::sync::Arc;

use super::BriscolaAgent;
use super::algorithms::az::Search;
use super::algorithms::budget::Budget;
use super::belief::{BeliefModel, root_sampler};
use crate::env::encoding::action_for;
use crate::env::env::BriscolaObs;
use crate::env::player::BriscolaAction;
use crate::nn::Evaluator;

pub use super::algorithms::az::AzParams;

/// AZ-ISMCTS agent: most visited card, no noise.
pub struct AzAgent {
    name: String,
    evaluator: Arc<dyn Evaluator>,
    budget: Budget,
    params: AzParams,
    belief: Option<(Arc<dyn BeliefModel>, f64)>,
}

impl AzAgent {
    pub const DEFAULT_BUDGET: Budget = Budget::Iterations(800);

    pub fn new(name: String, evaluator: Arc<dyn Evaluator>, budget: Budget, params: AzParams) -> Self {
        Self { name, evaluator, budget, params, belief: None }
    }

    /// Belief-weighted determinization (see `ISMCTSAgent::with_belief`).
    pub fn with_belief(mut self, model: Arc<dyn BeliefModel>, eps: f64) -> Self {
        self.belief = Some((model, eps));
        self
    }
}

impl BriscolaAgent for AzAgent {
    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction {
        let sampler = self.belief.as_ref().map(|(m, eps)| root_sampler(&obs, m.as_ref(), *eps));
        let mut s = Search::new(&obs, self.budget, self.params);
        if let Some(sampler) = sampler {
            s = s.with_sampler(sampler);
        }
        while let Some(x) = s.request() {
            s.provide(&self.evaluator.evaluate(&x));
        }
        let r = s.result();
        action_for(&obs, r.best()).expect("searched card is in hand")
    }

    fn name(&self) -> &str {
        &self.name
    }
}
