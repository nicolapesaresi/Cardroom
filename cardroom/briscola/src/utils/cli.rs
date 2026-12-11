//! Tiny argument helpers shared by the examples.

/// Options that take a value (the value is not a positional argument).
const VALUE_OPTIONS: &[&str] = &["--threads", "--seed"];

/// Positional arguments: everything that is not an option or an option's value.
pub fn positional(args: &[String]) -> Vec<&str> {
    let mut out = vec![];
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
        } else if VALUE_OPTIONS.contains(&a.as_str()) {
            skip_next = true;
        } else if !a.starts_with("--") {
            out.push(a.as_str());
        }
    }
    out
}

pub fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

pub fn option_value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

/// Sizes rayon's global thread pool from `--threads N` (default: all cores).
/// Without the `parallel` feature everything runs on one thread.
pub fn init_threads(args: &[String]) {
    let Some(n) = option_value(args, "--threads").and_then(|s| s.parse::<usize>().ok()) else {
        return;
    };
    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(n.max(1))
        .build_global()
        .expect("rayon thread pool already initialised");
    #[cfg(not(feature = "parallel"))]
    eprintln!("--threads {} ignored: built without the `parallel` feature", n);
}

/// Seeds the main thread's RNG from `--seed N`, making runs with iteration
/// budgets reproducible (time budgets still depend on machine speed).
/// Returns the seed, if given.
pub fn init_seed(args: &[String]) -> Option<u64> {
    let seed = option_value(args, "--seed").and_then(|s| s.parse::<u64>().ok())?;
    crate::rng::seed(seed);
    Some(seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> { v.iter().map(|x| x.to_string()).collect() }

    #[test]
    fn positional_skips_options_and_their_values() {
        let args = s(&["bot", "--threads", "4", "mcts", "--csv", "100"]);
        assert_eq!(positional(&args), vec!["bot", "mcts", "100"]);
        assert!(flag(&args, "--csv"));
        assert_eq!(option_value(&args, "--threads").as_deref(), Some("4"));
    }
}
