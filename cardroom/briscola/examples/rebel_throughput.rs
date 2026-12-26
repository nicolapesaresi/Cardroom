//! Is ReBeL on the full game affordable? Times complete one-trick searches with a value
//! network: one search at a time by trick (latency when playing), then whole self-play games
//! on every core (training examples per 12 hours, all work included).
//!   cargo run --release --features onnx --example rebel_throughput -- net.onnx [iterations] [games]
//! With `converge` instead of the iterations: how far the training target (each hand's value)
//! after N iterations is from its value after many, by trick.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use briscola::agents::algorithms::cfr::{Cut, CutValue, Solver, Utility};
use briscola::agents::algorithms::pbs::{Belief, PublicState, bits, rank_below};
use briscola::env::env::BriscolaEnv;
use briscola::nn::pbs::PbsNet;
use briscola::rng;
use briscola::utils::par::{current_threads, par_map};

/// Adds up the time spent in the network.
struct Timed(PbsNet, AtomicU64);
impl CutValue for Timed {
    fn evaluate(&self, cuts: &[Cut<'_>], out: &mut [f32]) {
        let t = Instant::now();
        self.0.evaluate(cuts, out);
        self.1.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// A card (canonical id) drawn from the public strategy: P(card) over the whole range.
fn sample(b: &Belief, p: usize, probs: &[f32], blocked: Option<usize>) -> usize {
    let (t, k, cards) = (b.table(), b.state.hand_size(), b.state.cards());
    let mut w = vec![0.0f64; cards.len()];
    for (h, &r) in b.ranges[p].iter().enumerate() {
        if blocked.is_none_or(|c| t.masks[k][h] >> rank_below(b.state.unplayed, c) & 1 == 0) {
            (0..k).for_each(|i| w[t.cards[k][h][i] as usize] += (r * probs[h * k + i]) as f64);
        }
    }
    let mut x = rng::unit_f64() * w.iter().sum::<f64>();
    let pick = w.iter().position(|&w| {
        x -= w;
        w > 0.0 && x <= 0.0
    });
    cards[pick.unwrap_or_else(|| w.iter().rposition(|&w| w > 0.0).expect("a playable card"))] as usize
}

/// One self-play game (public play only); returns the searches made.
fn game(net: &dyn CutValue, iterations: usize) -> usize {
    let mut b = Belief::uniform(PublicState::from_env(&BriscolaEnv::new()));
    let mut searches = 0;
    while b.state.hand_size() > 0 {
        let mut s = Solver::new(&b, Utility::win_first(0.05), Some((1, net)));
        s.run(iterations);
        std::hint::black_box(s.root_values()); // the training target
        searches += 1;
        let lead_probs = s.lead_strategy();
        let lead = sample(&b, b.state.leader, &lead_probs, None);
        let reply_probs = s.reply_strategy(lead);
        let reply = sample(&b, 1 - b.state.leader, &reply_probs, Some(lead));
        b = b.after_trick(lead, &lead_probs, reply, &reply_probs).after_draw();
    }
    searches
}

/// The network plus the points already won. An untrained network alone barely cares which
/// cards are played; with the score there is something at stake in every trick.
struct Scored<'a>(&'a PbsNet);
impl CutValue for Scored<'_> {
    fn evaluate(&self, cuts: &[Cut<'_>], out: &mut [f32]) {
        self.0.evaluate(cuts, out);
        let len = 4 * cuts[0].ranges[0].len();
        for (c, out) in cuts.iter().zip(out.chunks_exact_mut(len)) {
            let d = (c.state.points[0] - c.state.points[1]) as f32 / 120.0;
            for (p, out) in out.chunks_exact_mut(len / 2).enumerate() {
                let d = if p == 0 { d } else { -d };
                let (result, margin) = out.split_at_mut(len / 4);
                result.iter_mut().for_each(|v| *v += (3.0 * d).tanh());
                margin.iter_mut().for_each(|v| *v += d);
            }
        }
    }
}

fn converge(net: &PbsNet) {
    const STEPS: [usize; 6] = [10, 25, 50, 100, 200, 400];
    const REFERENCE: usize = 2000;
    println!("mean |value - value after {REFERENCE} iterations| over both ranges (spread of values), after {STEPS:?}");
    let rows = par_map(16, |i| {
        let trick = [1, 5, 10, 15][i / 4];
        let mut env = BriscolaEnv::new();
        for _ in 0..2 * (trick - 1) {
            let legal = env.get_legal_actions();
            env.step(legal[rng::random_range(0..legal.len())]);
        }
        let mut b = Belief::uniform(PublicState::from_env(&env));
        // uneven ranges, as play produces
        b.ranges.iter_mut().flatten().for_each(|w| *w *= (3.0 * rng::unit_f64()).exp() as f32);
        let scored = Scored(net);
        let mut s = Solver::new(&b, Utility::win_first(0.05), Some((1, &scored)));
        let mut done = 0;
        let mut values = |to: usize| {
            s.run(to - done);
            done = to;
            s.root_values().result
        };
        let at: Vec<_> = STEPS.iter().map(|&n| values(n)).collect();
        let reference = values(REFERENCE);
        let mean = |f: &dyn Fn(usize, usize) -> f32| -> f64 {
            let z: f64 = b.ranges.iter().flatten().map(|w| *w as f64).sum();
            (0..2).map(|p| b.ranges[p].iter().enumerate().map(|(h, w)| *w as f64 * f(p, h) as f64).sum::<f64>()).sum::<f64>() / z
        };
        let m = [0, 1].map(|p| {
            let z: f32 = b.ranges[p].iter().sum();
            b.ranges[p].iter().zip(&reference[p]).map(|(w, v)| w * v).sum::<f32>() / z
        });
        let spread = mean(&|p, h| (reference[p][h] - m[p]).powi(2)).sqrt();
        (trick, spread, at.iter().map(|v| mean(&|p, h| (v[p][h] - reference[p][h]).abs())).collect::<Vec<_>>())
    });
    for four in rows.chunks(4) {
        let avg = |f: &dyn Fn(&(usize, f64, Vec<f64>)) -> f64| four.iter().map(f).sum::<f64>() / 4.0;
        print!("trick {:>2} ({:.3})", four[0].0, avg(&|r| r.1));
        (0..STEPS.len()).for_each(|i| print!("  {:.5}", avg(&|r| r.2[i])));
        println!();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("usage: rebel_throughput net.onnx [iterations] [games]");
    let iterations: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(200);
    rng::seed(0);
    if args.get(1).is_some_and(|a| a == "converge") {
        return converge(&PbsNet::load(path, 1).expect("network"));
    }

    println!("one search, {iterations} iterations: trick, cuts, seconds (network share) by network threads 1 / 6");
    let nets = [1, 6].map(|t| Timed(PbsNet::load(path, t).expect("network"), AtomicU64::new(0)));
    let mut env = BriscolaEnv::new();
    for trick in 1..=18 {
        if [1, 2, 4, 7, 10, 13, 17, 18].contains(&trick) {
            let b = Belief::uniform(PublicState::from_env(&env));
            let pool = bits(b.state.pool()).count();
            print!("{trick:>3} {:>6}", pool * (pool - 1));
            for net in &nets {
                net.1.store(0, Relaxed);
                let t = Instant::now();
                let mut s = Solver::new(&b, Utility::win_first(0.05), Some((1, net)));
                s.run(iterations);
                std::hint::black_box(s.root_values());
                let dt = t.elapsed().as_secs_f64();
                print!("   {dt:>7.3} ({:>3.0}%)", net.1.load(Relaxed) as f64 / 1e7 / dt);
            }
            println!();
        }
        for _ in 0..2 {
            let legal = env.get_legal_actions();
            env.step(legal[rng::random_range(0..legal.len())]);
        }
    }

    let threads = current_threads();
    let games: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2 * threads);
    nets[0].1.store(0, Relaxed);
    let t = Instant::now();
    let searches: usize = par_map(games, |_| game(&nets[0], iterations)).into_iter().sum();
    let dt = t.elapsed().as_secs_f64();
    // every search but the first of a game gives the value of the cut before it
    let examples = (searches - games) as f64;
    println!("\nself-play, {threads} threads: {games} games in {dt:.1} s, network {:.0}% of thread time",
        nets[0].1.load(Relaxed) as f64 / 1e7 / dt / threads as f64);
    println!("per 12 h: {:.0} games, {:.0} examples", games as f64 / dt * 43200.0, examples / dt * 43200.0);
}
