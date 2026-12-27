//! Opponent modelling for single-observer ISMCTS and AZ-ISMCTS.
//!
//! A single-observer tree keys every node by the public history (cards played). That has
//! two known flaws when the opponent's decisions are searched in it:
//!
//! - **The opponent sees our hand.** Every determinization carries our *true* hand, so
//!   the opponent's statistics are learned in worlds where it always answers our real
//!   cards.
//! - **The opponent's choices are averaged over its possible hands** (strategy fusion
//!   for the opponent): one node serves every hand it might hold.
//!
//! [`InfoModel::keyed`] fixes the second: opponent decisions are keyed by (public history,
//! opponent hand), so its statistics (and, in AZ, its priors) are per hand it holds, with
//! the shared statistics as a prior. Our nodes stay keyed by the public history only.
//!
//! The first flaw is left to public-belief-state search (ReBeL). A two-sided variant
//! (alternating iterations, our hand re-dealt from the opponent's view) and a `sharp`
//! option were tried and removed (no gain; see the commit that removed them).

/// How the searcher models the opponent's information (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InfoModel {
    pub keyed: bool,
}

impl InfoModel {
    /// Name suffix for agent labels, e.g. `:keyed`.
    pub fn label(&self) -> String {
        if self.keyed { ":keyed".to_string() } else { String::new() }
    }
}

/// Bitmask of card ids (any id < 64).
pub(crate) fn mask(ids: impl IntoIterator<Item = u8>) -> u64 {
    ids.into_iter().fold(0, |m, c| m | 1u64 << c)
}
