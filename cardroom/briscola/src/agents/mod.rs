//! Who plays the game: one file per agent, plus what agents are built from.
//!
//! - Agents (each implements [`BriscolaAgent`]): `human`, `random`, `bot`, `mcts`,
//!   `ismcts`, `cheat` (evaluation only), `net`, `az`, `rebel`.
//! - `spec`: builds agents from CLI names (`az:<model.onnx>:800:keyed`, ...).
//! - `algorithms`: the searches behind the agents (MCTS, ISMCTS, AZ-ISMCTS, minimax,
//!   budgets, opponent modelling) and the ReBeL building blocks (public belief states, CFR).
//! - `belief`: beliefs about the opponent's hidden cards.

use crate::env::env::BriscolaObs;
use crate::env::player::BriscolaAction;

pub mod algorithms;
pub mod belief;
pub mod spec;

pub mod analysis;
pub mod az;
pub mod bot;
pub mod cheat;
pub mod human;
pub mod ismcts;
pub mod mcts;
pub mod net;
pub mod random;
pub mod rebel;

/// `Send + Sync` so agents can be shared across rayon worker threads
/// (parallel benchmarks and endgame evaluation).
pub trait BriscolaAgent: Send + Sync {
    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction;
    fn name(&self) -> &str;
}
