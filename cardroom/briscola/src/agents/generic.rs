use crate::env::env::BriscolaObs;
use crate::env::player::BriscolaAction;

/// `Send + Sync` so agents can be shared across rayon worker threads
/// (parallel benchmarks and endgame evaluation).
pub trait BriscolaAgent: Send + Sync {
    fn select_action(&self, obs: BriscolaObs) -> BriscolaAction;
    fn name(&self) -> &str;
}
