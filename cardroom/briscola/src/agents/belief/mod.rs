//! Beliefs about the opponent's hidden cards.
//!
//! - `sampler`: belief models and belief-weighted determinization (hand sampling), plus
//!   oracle beliefs for evaluation.
//! - `posterior`: the exact policy posterior (an evaluation tool for belief quality).

pub mod posterior;
pub mod sampler;

pub use sampler::{BeliefModel, HandSampler, oracle_probs, root_sampler};

/// Default weight of the uniform hand mixed into belief-weighted determinization.
pub const DEFAULT_BELIEF_EPS: f64 = 0.1;
