//! Parameter sweep: benchmarks every point of a grid against a reference and appends
//! one CSV row per point. Settings already in the CSV are skipped, so an interrupted
//! sweep resumes where it stopped.
//!
//!   cargo run --release --example sweep -- \
//!     --agent "ismcts:{b}:c={c}:mw={mw}" --vs "ismcts:{b}" \
//!     --rounds 300 --out ../../runs/sweeps/stage_a.csv \
//!     b=1000,10000 c=0.3,0.5,0.7,1.0,1.4 mw=0,0.01,0.03,0.05
//!
//! `{name}` placeholders in `--agent` and `--vs` take every combination of the
//! `name=v1,v2,...` lists (the first list varies slowest). `--threads N` sizes the
//! pool of games played in parallel. `--seed N` makes each point reproducible
//! (its seed is derived from N and the point's agents, so resuming does not change it).
//! `--sequential` plays one round at a time, leaving the whole thread pool to
//! root-parallel agents (e.g. `ismcts:500ms:t=18`).
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use briscola::agents::utils::try_make_agent;
use briscola::rng;
use briscola::utils::benchmark::{BenchmarkSummary, play_rounds};
use briscola::utils::cli::{flag, init_threads, option_value};

const HEADER: &str = "agent,vs,rounds,games,wins,losses,draws,score,score_se,decisive_win_rate,avg_margin,seconds";

fn usage() -> ! {
    eprintln!("Usage: sweep --agent <template> --vs <template> [--rounds N] [--out file.csv] [--threads N] [--seed N] [--sequential] name=v1,v2,...");
    std::process::exit(1);
}

/// Every combination of the grid variables, as (name, value) lists.
fn combinations(vars: &[(String, Vec<String>)]) -> Vec<Vec<(String, String)>> {
    vars.iter().fold(vec![vec![]], |acc, (name, values)| {
        acc.iter()
            .flat_map(|combo| values.iter().map(move |v| {
                let mut c = combo.clone();
                c.push((name.clone(), v.clone()));
                c
            }))
            .collect()
    })
}

/// Stable string hash (FNV-1a), for per-point seeds.
fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

fn fill(template: &str, combo: &[(String, String)]) -> String {
    combo.iter().fold(template.to_string(), |t, (k, v)| t.replace(&format!("{{{}}}", k), v))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(agent_t), Some(vs_t)) = (option_value(&args, "--agent"), option_value(&args, "--vs")) else { usage() };
    let rounds: usize = option_value(&args, "--rounds").and_then(|s| s.parse().ok()).unwrap_or(300);
    let out = option_value(&args, "--out").unwrap_or_else(|| "sweep.csv".to_string());
    init_threads(&args);

    let seed: Option<u64> = option_value(&args, "--seed").and_then(|s| s.parse().ok());
    let value_opts = ["--agent", "--vs", "--rounds", "--out", "--threads", "--seed"];
    let vars: Vec<(String, Vec<String>)> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && (*i == 0 || !value_opts.contains(&args[i - 1].as_str())))
        .map(|(_, a)| {
            let Some((name, values)) = a.split_once('=') else { usage() };
            (name.to_string(), values.split(',').map(str::to_string).collect())
        })
        .collect();

    let points: Vec<(String, String)> = combinations(&vars)
        .iter()
        .map(|combo| (fill(&agent_t, combo), fill(&vs_t, combo)))
        .collect();
    // validate every spec before spending hours on the first ones
    for (a, v) in &points {
        for spec in [a, v] {
            if let Err(e) = try_make_agent(spec) {
                eprintln!("Invalid agent '{}': {}", spec, e);
                std::process::exit(1);
            }
        }
    }

    if let Some(dir) = Path::new(&out).parent() {
        fs::create_dir_all(dir).expect("cannot create output directory");
    }
    let done: HashSet<(String, String)> = fs::read_to_string(&out)
        .unwrap_or_default()
        .lines()
        .skip(1)
        .filter_map(|l| {
            let mut f = l.split(',');
            Some((f.next()?.to_string(), f.next()?.to_string()))
        })
        .collect();
    let mut file = OpenOptions::new().create(true).append(true).open(&out).expect("cannot open output");
    if done.is_empty() && fs::metadata(&out).map(|m| m.len() == 0).unwrap_or(true) {
        writeln!(file, "{}", HEADER).unwrap();
    }

    let todo: Vec<_> = points.iter().filter(|(a, v)| !done.contains(&(a.clone(), v.clone()))).collect();
    eprintln!("{} points, {} already done, {} to run ({} rounds each) → {}", points.len(), points.len() - todo.len(), todo.len(), rounds, out);

    for (i, (a, v)) in todo.iter().enumerate() {
        let agents = vec![try_make_agent(a).unwrap(), try_make_agent(v).unwrap()];
        if let Some(seed) = seed {
            rng::seed(rng::derive(seed, &[fnv1a(a), fnv1a(v)]));
        }
        let start = Instant::now();
        let results = if flag(&args, "--sequential") {
            (0..rounds).flat_map(|_| play_rounds(&agents, 1, false)).collect()
        } else {
            play_rounds(&agents, rounds, true)
        };
        let secs = start.elapsed().as_secs_f64();
        let s = BenchmarkSummary::from_rounds(&results);
        let se = s.score_se(&results);
        writeln!(
            file,
            "{},{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.2},{:.1}",
            a, v, s.rounds, s.games(), s.wins, s.losses, s.draws, s.score(), se, s.decisive_win_rate(), s.avg_margin(), secs
        )
        .unwrap();
        file.flush().unwrap();
        eprintln!(
            "[{}/{}] {} vs {}: score {:.1}% ± {:.1}, margin {:+.1}  ({:.0}s)",
            i + 1, todo.len(), a, v, s.score() * 100.0, se * 100.0, s.avg_margin(), secs
        );
    }
}
