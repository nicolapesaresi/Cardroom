//! Neural-network evaluation of observations, shared by the network agents and the
//! network-guided search. The search only sees the [`Evaluator`] trait, so inference
//! back-ends can be swapped (ONNX Runtime now behind the `onnx` feature; `tract` later
//! for Godot/web) and tests can use a stub.

#[cfg(feature = "onnx")]
pub mod onnx;
pub mod pbs;

use crate::env::encoding::{N_CARDS, OBS_SIZE};

/// Network outputs for one observation, from the observing player's point of view.
#[derive(Clone, Debug, PartialEq)]
pub struct Eval {
    /// One raw score per canonical card id (policy logits for AZ, Q-values for DMC).
    pub action: [f32; N_CARDS],
    /// Win / draw / loss probabilities (softmax of the value head).
    pub wdl: [f32; 3],
    /// Predicted final point margin / 120.
    pub margin: f32,
}

impl Eval {
    /// Scalar value used by the search: P(win) − P(loss) + margin_weight · margin.
    pub fn value(&self, margin_weight: f32) -> f32 {
        self.wdl[0] - self.wdl[2] + margin_weight * self.margin
    }

    /// Softmax of the action scores over the legal cards (zero elsewhere).
    pub fn policy(&self, legal: &[bool; N_CARDS]) -> [f32; N_CARDS] {
        let max = (0..N_CARDS).filter(|&i| legal[i]).map(|i| self.action[i]).fold(f32::NEG_INFINITY, f32::max);
        let mut p = [0.0; N_CARDS];
        let mut sum = 0.0;
        for i in 0..N_CARDS {
            if legal[i] {
                p[i] = (self.action[i] - max).exp();
                sum += p[i];
            }
        }
        if sum > 0.0 {
            p.iter_mut().for_each(|x| *x /= sum);
        }
        p
    }

    /// Highest-scoring legal card (first one on ties).
    pub fn best_legal(&self, legal: &[bool; N_CARDS]) -> Option<u8> {
        let mut best: Option<(usize, f32)> = None;
        for i in (0..N_CARDS).filter(|&i| legal[i]) {
            if best.is_none_or(|(_, s)| self.action[i] > s) {
                best = Some((i, self.action[i]));
            }
        }
        best.map(|(i, _)| i as u8)
    }
}

/// Evaluates encoded observations. Shared across threads: implementations handle their
/// own concurrency (e.g. a pool of inference sessions).
pub trait Evaluator: Send + Sync {
    /// `obs` holds `n` encoded observations back to back (`n · OBS_SIZE` floats).
    fn evaluate_batch(&self, obs: &[f32]) -> Vec<Eval>;

    fn evaluate(&self, obs: &[f32]) -> Eval {
        debug_assert_eq!(obs.len(), OBS_SIZE);
        self.evaluate_batch(obs).pop().expect("one observation in, one evaluation out")
    }
}

/// Softmax of three logits (W/D/L), for inference back-ends.
pub fn softmax3(logits: &[f32]) -> [f32; 3] {
    let m = logits[0].max(logits[1]).max(logits[2]);
    let e = [(logits[0] - m).exp(), (logits[1] - m).exp(), (logits[2] - m).exp()];
    let s = e[0] + e[1] + e[2];
    [e[0] / s, e[1] / s, e[2] / s]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(action: &[(usize, f32)]) -> Eval {
        let mut a = [0.0; N_CARDS];
        for &(i, v) in action {
            a[i] = v;
        }
        Eval { action: a, wdl: [0.5, 0.1, 0.4], margin: 0.2 }
    }

    #[test]
    fn policy_is_a_distribution_over_legal_cards_only() {
        let e = eval(&[(3, 1.0), (7, 2.0), (9, 50.0)]);
        let mut legal = [false; N_CARDS];
        legal[3] = true;
        legal[7] = true;
        let p = e.policy(&legal);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(p[9], 0.0);
        assert!(p[7] > p[3]);
        assert_eq!(e.best_legal(&legal), Some(7));
    }

    #[test]
    fn value_combines_wdl_and_margin() {
        let e = eval(&[]);
        assert!((e.value(0.0) - 0.1).abs() < 1e-6);
        assert!((e.value(0.5) - 0.2).abs() < 1e-6);
        let s = softmax3(&[1.0, 1.0, 1.0]);
        assert!((s[0] - 1.0 / 3.0).abs() < 1e-6);
    }
}
