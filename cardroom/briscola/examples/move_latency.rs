//! Wall-clock time per move of whole agents (spec names as in `agents::spec`), measured on
//! the moves of games the agent plays against itself. Run on an otherwise idle machine.
//!   ORT_DYLIB_PATH=$(make -s ort-path) cargo run --release --features onnx \
//!       --example move_latency -- [--games N] <spec> [<spec> ...]
use std::time::Instant;

use briscola::agents::spec::make_agent;
use briscola::env::env::BriscolaEnv;
use briscola::rng;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut games = 4usize;
    if let Some(i) = args.iter().position(|a| a == "--games") {
        games = args[i + 1].parse().expect("--games N");
        args.drain(i..=i + 1);
    }
    println!("{:<60} {:>6} {:>9} {:>9} {:>9}", "agent", "moves", "mean ms", "p95 ms", "max ms");
    for spec in &args {
        let agent = make_agent(spec);
        rng::seed(0);
        let mut ms: Vec<f64> = vec![];
        for _ in 0..games {
            let mut env = BriscolaEnv::new();
            while !env.done {
                let obs = env.get_obs();
                let multi = obs.player.hand.len() > 1; // a forced move is not searched
                let t = Instant::now();
                let a = agent.select_action(obs);
                if multi {
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
                env.step(a);
            }
        }
        ms.sort_by(f64::total_cmp);
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        let p95 = ms[(ms.len() as f64 * 0.95) as usize - 1];
        println!("{:<60} {:>6} {:>9.1} {:>9.1} {:>9.1}", spec, ms.len(), mean, p95, ms[ms.len() - 1]);
    }
}
