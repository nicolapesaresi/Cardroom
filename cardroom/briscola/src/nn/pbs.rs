//! The value network of ReBeL: expected result and margin of every hand at a cut (a trick
//! was played, the draw is pending), given both players' ranges. See `agents::algorithms::cfr`.
//!
//! Contract: `cardroom-python/briscola/models/pbs.py`. Players are described in the order
//! they act next (leader first), so seats carry no meaning. Hands have fixed ids over
//! canonical card ids (40 single cards, then the 780 pairs in `HandTable` order); each call
//! names the hands it is about, so late tricks cost less.

#[cfg(feature = "onnx")]
use std::path::Path;
#[cfg(feature = "onnx")]
use std::sync::Mutex;

#[cfg(feature = "onnx")]
use ort::session::Session;
#[cfg(feature = "onnx")]
use ort::value::TensorRef;

#[cfg(feature = "onnx")]
use super::onnx::new_session;
#[cfg(any(feature = "onnx", test))]
use crate::agents::algorithms::cfr::Cut;
#[cfg(feature = "onnx")]
use crate::agents::algorithms::cfr::CutValue;
use crate::agents::algorithms::pbs::{HandTable, PublicState, bits};
use crate::env::encoding::N_CARDS;

/// Hands of one or two cards.
pub const CUT_HANDS: usize = 40 + 780;
/// Unplayed cards, face-up trump, then: points of both players, deck size, hand size.
pub const PUBLIC_SIZE: usize = 2 * N_CARDS + 4;

#[cfg(feature = "onnx")]
/// Cuts per network call (bounds the buffers; speed is flat from 64 up).
const CHUNK: usize = 256;

/// Network id of every local hand of `k` cards.
pub fn hand_ids(cards: &[u8], k: usize) -> Vec<i64> {
    assert!(k == 1 || k == 2, "cuts leave one or two cards in hand");
    HandTable::get(cards.len()).cards[k]
        .iter()
        .map(|h| {
            let m = h[..k].iter().fold(0u64, |m, &c| m | 1 << cards[c as usize]);
            (HandTable::index(m) + if k == 2 { N_CARDS } else { 0 }) as i64
        })
        .collect()
}

#[cfg(any(feature = "onnx", test))]
fn encode(cut: &Cut<'_>, public: &mut [f32], ranges: &mut [f32]) {
    encode_public(&cut.state, cut.hand_size, public);
    let order = [cut.state.leader, 1 - cut.state.leader];
    for (p, to) in order.into_iter().zip(ranges.chunks_exact_mut(cut.ranges[0].len())) {
        let z: f32 = cut.ranges[p].iter().sum();
        let scale = if z > 0.0 { 1.0 / z } else { 0.0 };
        to.iter_mut().zip(cut.ranges[p]).for_each(|(t, w)| *t = w * scale);
    }
}

/// Encodes a cut over all `CUT_HANDS` hand ids (`ranges`: [2, CUT_HANDS], zeros elsewhere),
/// as training stores it. Returns the hand ids of the local hands.
pub fn encode_dense(state: &PublicState, k: usize, cards: &[u8], r: [&[f32]; 2], public: &mut [f32], ranges: &mut [f32]) -> Vec<usize> {
    encode_public(state, k, &mut public[..PUBLIC_SIZE]);
    let ids: Vec<usize> = hand_ids(cards, k).into_iter().map(|i| i as usize).collect();
    for (i, p) in [state.leader, 1 - state.leader].into_iter().enumerate() {
        let z: f32 = r[p].iter().sum();
        let scale = if z > 0.0 { 1.0 / z } else { 0.0 };
        let to = &mut ranges[i * CUT_HANDS..(i + 1) * CUT_HANDS];
        to.fill(0.0);
        ids.iter().zip(r[p]).for_each(|(&id, w)| to[id] = w * scale);
    }
    ids
}

fn encode_public(s: &PublicState, hand_size: usize, public: &mut [f32]) {
    public.fill(0.0);
    bits(s.unplayed).for_each(|c| public[c] = 1.0);
    if let Some(f) = s.face_up {
        public[N_CARDS + f as usize] = 1.0;
    }
    public[2 * N_CARDS..].copy_from_slice(&[
        s.points[s.leader] as f32 / 120.0,
        s.points[1 - s.leader] as f32 / 120.0,
        s.deck as f32 / 40.0,
        hand_size as f32 / 2.0,
    ]);
}

#[cfg(feature = "onnx")]
pub struct PbsNet {
    model: Vec<u8>,
    threads: usize,
    pool: Mutex<Vec<Session>>,
}

#[cfg(feature = "onnx")]
impl PbsNet {
    /// `threads` per call: 1 when many searches run in parallel, more for a single one.
    pub fn load(path: impl AsRef<Path>, threads: usize) -> Result<Self, String> {
        let path = path.as_ref();
        let model = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
        let net = Self { model, threads, pool: Mutex::new(vec![]) };
        net.run(&[0.0; PUBLIC_SIZE], &[0.0; 4], &[0, 1], |v| v.len() == 8)
            .and_then(|ok| if ok { Ok(()) } else { Err("wrong output size".to_string()) })
            .map_err(|e| format!("{}: not a PBS value network: {}", path.display(), e))?;
        Ok(net)
    }

    /// Raw outputs for encoded inputs (checks against the PyTorch model).
    pub fn values(&self, public: &[f32], ranges: &[f32], hands: &[i64]) -> Result<Vec<f32>, String> {
        self.run(public, ranges, hands, |v| v.to_vec())
    }

    fn run<T>(&self, public: &[f32], ranges: &[f32], hands: &[i64], read: impl FnOnce(&[f32]) -> T) -> Result<T, String> {
        let pooled = self.pool.lock().unwrap().pop();
        let mut session = match pooled {
            Some(s) => s,
            None => new_session(&self.model, self.threads)?,
        };
        let out = {
            let n = public.len() / PUBLIC_SIZE;
            let err = |e: ort::Error| e.to_string();
            let public = TensorRef::from_array_view(([n, PUBLIC_SIZE], public)).map_err(err)?;
            let ranges = TensorRef::from_array_view(([n, 2 * hands.len()], ranges)).map_err(err)?;
            let hands = TensorRef::from_array_view(([hands.len()], hands)).map_err(err)?;
            let outputs = session
                .run(ort::inputs!["public" => public, "ranges" => ranges, "hands" => hands])
                .map_err(|e| e.to_string())?;
            let (_, v) = outputs["values"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            read(v)
        };
        self.pool.lock().unwrap().push(session);
        Ok(out)
    }
}

#[cfg(feature = "onnx")]
impl CutValue for PbsNet {
    fn evaluate(&self, cuts: &[Cut<'_>], out: &mut [f32]) {
        // every cut of a search has the same cards and hand size
        let (cards, k) = (cuts[0].cards, cuts[0].hand_size);
        assert!(cuts.iter().all(|c| c.hand_size == k && c.cards.len() == cards.len()));
        let hands = hand_ids(cards, k);
        let len = hands.len();
        let (mut public, mut ranges) = (vec![], vec![]);
        for (cuts, out) in cuts.chunks(CHUNK).zip(out.chunks_mut(CHUNK * 4 * len)) {
            public.resize(cuts.len() * PUBLIC_SIZE, 0.0);
            ranges.resize(cuts.len() * 2 * len, 0.0);
            for ((c, x), r) in cuts.iter().zip(public.chunks_exact_mut(PUBLIC_SIZE)).zip(ranges.chunks_exact_mut(2 * len)) {
                encode(c, x, r);
            }
            self.run(&public, &ranges, &hands, |values| {
                for ((c, out), v) in cuts.iter().zip(out.chunks_exact_mut(4 * len)).zip(values.chunks_exact(4 * len)) {
                    let (leader, other) = v.split_at(2 * len);
                    let seats = if c.state.leader == 0 { [leader, other] } else { [other, leader] };
                    out[..2 * len].copy_from_slice(seats[0]);
                    out[2 * len..].copy_from_slice(seats[1]);
                }
            })
            .expect("ONNX inference");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::algorithms::pbs::{Belief, PublicState};
    use crate::env::env::BriscolaEnv;

    #[test]
    fn hand_ids_are_canonical() {
        // local cards 0, 1, 2 are canonical cards 4, 7, 30
        let cards = [4, 7, 30];
        assert_eq!(hand_ids(&cards, 1), vec![4, 7, 30]);
        let pair = |a: i64, b: i64| 40 + b * (b - 1) / 2 + a;
        assert_eq!(hand_ids(&cards, 2), vec![pair(4, 7), pair(4, 30), pair(7, 30)]);
        let all: Vec<u8> = (0..40).collect();
        assert_eq!(hand_ids(&all, 2), (40..820).collect::<Vec<i64>>());
    }

    /// The same position with the seats swapped is the same network input.
    #[test]
    fn encoding_does_not_depend_on_seats() {
        crate::rng::seed(5);
        let b = Belief::uniform(PublicState::from_env(&BriscolaEnv::new()));
        let (lead, reply) = {
            let mut pool = bits(b.state.pool());
            (pool.next().unwrap(), pool.next().unwrap())
        };
        let state = b.state.after_trick(lead, reply);
        let cards = b.state.cards();
        let len = b.table().len(2);
        let ranges: [Vec<f32>; 2] = std::array::from_fn(|_| (0..len).map(|_| crate::rng::unit_f64() as f32).collect());
        let run = |state: PublicState, r: [&[f32]; 2]| {
            let (mut x, mut y) = (vec![0.0; PUBLIC_SIZE], vec![0.0; 2 * len]);
            encode(&Cut { state, cards: &cards, hand_size: 2, ranges: r }, &mut x, &mut y);
            (x, y)
        };
        let mut swapped = state;
        swapped.leader = 1 - state.leader;
        swapped.points = [state.points[1], state.points[0]];
        let (x, y) = run(state, [&ranges[0], &ranges[1]]);
        assert_eq!((x.clone(), y.clone()), run(swapped, [&ranges[1], &ranges[0]]));
        assert_eq!(x[..40].iter().sum::<f32>(), 38.0);
        assert!((y[..len].iter().sum::<f32>() - 1.0).abs() < 1e-4);
    }
}
