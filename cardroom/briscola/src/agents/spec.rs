use super::algorithms::budget::Budget;
use super::belief::DEFAULT_BELIEF_EPS;
use super::bot::BotAgent;
use super::BriscolaAgent;
use super::ismcts::{ISMCTSAgent, Rollout};
use super::mcts::MCTSAgent;
use super::random::RandomAgent;
use crate::agents::human::HumanAgent;

pub const AVAILABLE: &str = "human, bot, random, mcts[:<budget>][:c=X][:t=N], \
ismcts[:<budget>][:c=X][:mw=Y][:t=N][:belief=<model.onnx>][:be=E][:keyed], ismcts-bot[...same as ismcts], \
net:<model.onnx>, az:<model.onnx>[:<budget>][:c=X][:mw=Y][:pe=K][:belief=<model.onnx>][:be=E][:keyed], \
rebel:<value_net.onnx>[:<iterations>][:mw=Y][:t=N][:end=D|off]";

/// Search settings parsed from a CLI spec such as `ismcts:10000:c=0.5:mw=0.01:t=4`.
#[derive(Clone, Debug, Default, PartialEq)]
struct SearchSpec {
    budget: Option<Budget>,
    c: Option<f64>,
    mw: Option<f64>,
    threads: Option<usize>,
    prior_evals: Option<u32>,
    /// Belief model (ONNX with a `belief` output) and the uniform-hand weight.
    belief: Option<String>,
    belief_eps: Option<f64>,
    /// `keyed`: opponent modelling (`algorithms::infoset`).
    info: super::algorithms::infoset::InfoModel,
}

impl SearchSpec {
    /// Parses the `:`-separated parts after the agent kind: a budget (`N` iterations or
    /// `Nms`) and `key=value` settings. `allow_mw` rejects `mw` for agents without it.
    fn parse(parts: &[&str], allow_mw: bool) -> Result<Self, String> {
        Self::parse_with(parts, allow_mw, false)
    }

    /// `allow_pe`: accept `pe=K` (AZ prior evaluations per node).
    fn parse_with(parts: &[&str], allow_mw: bool, allow_pe: bool) -> Result<Self, String> {
        let mut spec = SearchSpec::default();
        for part in parts {
            match part.split_once('=') {
                Some(("c", v)) => spec.c = Some(v.parse().map_err(|_| format!("bad c '{}'", v))?),
                Some(("mw", v)) if allow_mw => {
                    spec.mw = Some(v.parse().map_err(|_| format!("bad mw '{}'", v))?)
                }
                Some(("pe", v)) if allow_pe => {
                    spec.prior_evals = Some(v.parse().ok().filter(|&n| n > 0).ok_or(format!("bad pe '{}'", v))?)
                }
                Some(("belief", v)) if allow_mw => {
                    if v.is_empty() {
                        return Err("belief needs a model path".into());
                    }
                    spec.belief = Some(v.to_string())
                }
                Some(("be", v)) if allow_mw => {
                    spec.belief_eps =
                        Some(v.parse().ok().filter(|e| (0.0..=1.0).contains(e)).ok_or(format!("bad be '{}'", v))?)
                }
                Some(("t", v)) => {
                    spec.threads = Some(v.parse().ok().filter(|&n| n > 0).ok_or(format!("bad t '{}'", v))?)
                }
                Some((k, _)) => return Err(format!("unknown setting '{}'", k)),
                None if allow_mw && *part == "keyed" => spec.info.keyed = true,
                None if spec.budget.is_none() => {
                    spec.budget = Some(Budget::parse(part).ok_or(format!(
                        "bad budget '{}': use N (iterations) or Nms (milliseconds), N > 0",
                        part
                    ))?)
                }
                None => return Err(format!("budget given twice ('{}')", part)),
            }
        }
        if spec.belief_eps.is_some() && spec.belief.is_none() {
            return Err("be= needs belief=<model.onnx>".into());
        }
        Ok(spec)
    }

    /// Name suffix listing the settings that were given, e.g. `1000:c0.5:mw0.01`.
    fn label(&self) -> String {
        let mut out = self.budget.map(|b| b.label()).unwrap_or_default();
        let mut push = |s: String| {
            if !out.is_empty() {
                out.push(':');
            }
            out.push_str(&s);
        };
        if let Some(c) = self.c { push(format!("c{}", c)); }
        if let Some(mw) = self.mw { push(format!("mw{}", mw)); }
        if let Some(t) = self.threads { push(format!("t{}", t)); }
        if let Some(k) = self.prior_evals { push(format!("pe{}", k)); }
        if let Some(b) = &self.belief {
            let stem = std::path::Path::new(b).file_stem().and_then(|s| s.to_str()).unwrap_or(b);
            push(format!("belief({})", stem));
        }
        if let Some(e) = self.belief_eps { push(format!("be{}", e)); }
        if self.info.keyed { push("keyed".into()); }
        out
    }
}

/// Builds an agent from its CLI name, exiting with a message if the name is invalid.
pub fn make_agent(name: &str) -> Box<dyn BriscolaAgent> {
    try_make_agent(name).unwrap_or_else(|e| {
        eprintln!("Invalid agent '{}': {}. Available: {}", name, e, AVAILABLE);
        std::process::exit(1);
    })
}

/// Builds an agent from its CLI name. Search agents take `:`-separated options:
/// a budget (`N` iterations or `Nms` per move), `c=X` (exploration), `mw=Y`
/// (ISMCTS margin weight) and `t=N` (root-parallel threads), e.g.
/// `ismcts:10000:c=0.5:mw=0.01`. `ismcts-bot` uses Bot-rule playouts (comparison only).
pub fn try_make_agent(name: &str) -> Result<Box<dyn BriscolaAgent>, String> {
    let mut parts = name.split(':');
    let kind = parts.next().unwrap_or_default();
    let rest: Vec<&str> = parts.collect();
    let agent: Box<dyn BriscolaAgent> = match kind {
        "human" | "bot" | "random" if !rest.is_empty() => return Err("takes no options".into()),
        "human" => Box::new(HumanAgent::default()),
        "bot" => Box::new(BotAgent::default()),
        "random" => Box::new(RandomAgent::default()),
        "mcts" => {
            let spec = SearchSpec::parse(&rest, false)?;
            let mut a = MCTSAgent::new(format!("MCTS{}", spec.label()), MCTSAgent::DEFAULT_SIMULATIONS);
            if let Some(b) = spec.budget { a = a.with_budget(b); }
            if let Some(c) = spec.c { a = a.with_exploration(c as f32); }
            if let Some(t) = spec.threads { a = a.with_threads(t); }
            Box::new(a)
        }
        "ismcts" | "ismcts-bot" => {
            let spec = SearchSpec::parse(&rest, true)?;
            let prefix = if kind == "ismcts" { "ISMCTS" } else { "ISMCTSBot" };
            let mut a = ISMCTSAgent::new(format!("{}{}", prefix, spec.label()), spec.budget.unwrap_or(ISMCTSAgent::DEFAULT_BUDGET));
            if kind == "ismcts-bot" { a = a.with_rollout(Rollout::Bot); }
            if let Some(c) = spec.c { a = a.with_exploration(c); }
            if let Some(mw) = spec.mw { a = a.with_margin_weight(mw); }
            if let Some(t) = spec.threads { a = a.with_threads(t); }
            if let Some(path) = &spec.belief {
                a = a.with_belief(belief_model(path)?, spec.belief_eps.unwrap_or(DEFAULT_BELIEF_EPS));
            }
            Box::new(a.with_info(spec.info))
        }
        "net" => {
            let path = rest.join(":");
            if path.is_empty() {
                return Err("net needs a model path: net:<model.onnx>".into());
            }
            Box::new(net_agent(&path)?)
        }
        "az" => {
            let (path, opts) = rest.split_first().ok_or("az needs a model path: az:<model.onnx>[:options]")?;
            let spec = SearchSpec::parse_with(opts, true, true)?;
            if spec.threads.is_some() {
                return Err("az takes no t= (one search thread)".into());
            }
            Box::new(az_agent(path, &spec)?)
        }
        "rebel" => {
            let (path, opts) = rest.split_first().ok_or("rebel needs a value network: rebel:<model.onnx>[:options]")?;
            Box::new(rebel_agent(path, opts)?)
        }
        _ => return Err("unknown agent".into()),
    };
    Ok(agent)
}

/// `net:<path>`: greedy network agent (needs the `onnx` feature).
#[cfg(feature = "onnx")]
fn net_agent(path: &str) -> Result<super::net::NetAgent, String> {
    let evaluator = crate::nn::onnx::OnnxEvaluator::load(path)?;
    let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path);
    Ok(super::net::NetAgent::new(format!("Net({})", stem), std::sync::Arc::new(evaluator)))
}

/// `az:<path>[:options]`: AZ-ISMCTS guided by the network.
#[cfg(feature = "onnx")]
fn az_agent(path: &str, spec: &SearchSpec) -> Result<super::az::AzAgent, String> {
    use super::az::{AzAgent, AzParams};
    let evaluator = crate::nn::onnx::OnnxEvaluator::load(path)?;
    let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path);
    let d = AzParams::default();
    let params = AzParams {
        c_puct: spec.c.map_or(d.c_puct, |c| c as f32),
        margin_weight: spec.mw.map_or(d.margin_weight, |m| m as f32),
        prior_evals: spec.prior_evals.unwrap_or(d.prior_evals),
        info: spec.info,
        ..d
    };
    let label = spec.label();
    let name = if label.is_empty() { format!("AZ({})", stem) } else { format!("AZ({}){}", stem, label) };
    let mut a = AzAgent::new(name, std::sync::Arc::new(evaluator), spec.budget.unwrap_or(AzAgent::DEFAULT_BUDGET), params);
    if let Some(path) = &spec.belief {
        a = a.with_belief(belief_model(path)?, spec.belief_eps.unwrap_or(DEFAULT_BELIEF_EPS));
    }
    Ok(a)
}

/// `rebel:<path>[:iterations][:mw=Y][:t=N][:end=D|off]`: ReBeL with a PBS value network;
/// `t` = network threads (1 when many games run in parallel); `end` = search to the end of
/// the game once at most D cards are left to draw (default `cfr::END_DECK`), `off` never.
#[cfg(feature = "onnx")]
fn rebel_agent(path: &str, opts: &[&str]) -> Result<super::rebel::RebelAgent, String> {
    use super::rebel::RebelAgent;
    let (mut iterations, mut mw, mut threads) = (RebelAgent::DEFAULT_ITERATIONS, 0.05f32, 1usize);
    let mut end_deck = Some(crate::agents::algorithms::cfr::END_DECK);
    let mut label = String::new();
    for part in opts {
        match part.split_once('=') {
            None => iterations = part.parse().ok().filter(|&n| n > 0).ok_or(format!("bad iterations '{}'", part))?,
            Some(("mw", v)) => mw = v.parse().map_err(|_| format!("bad mw '{}'", v))?,
            Some(("t", v)) => threads = v.parse().ok().filter(|&n| n > 0).ok_or(format!("bad t '{}'", v))?,
            Some(("end", "off")) => end_deck = None,
            Some(("end", v)) => end_deck = Some(v.parse().map_err(|_| format!("bad end '{}'", v))?),
            Some((k, _)) => return Err(format!("unknown setting '{}'", k)),
        }
        label.push(':');
        label.push_str(part);
    }
    let net = crate::nn::pbs::PbsNet::load(path, threads)?;
    let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path);
    Ok(RebelAgent::new(format!("ReBeL({}){}", stem, label), std::sync::Arc::new(net), iterations, mw).with_end_deck(end_deck))
}

#[cfg(not(feature = "onnx"))]
fn rebel_agent(_path: &str, _opts: &[&str]) -> Result<super::rebel::RebelAgent, String> {
    Err("network agents need the briscola crate built with the `onnx` feature".into())
}

/// `belief=<path>`: an ONNX model with a `belief` output.
#[cfg(feature = "onnx")]
pub fn belief_model(path: &str) -> Result<std::sync::Arc<dyn super::belief::BeliefModel>, String> {
    Ok(std::sync::Arc::new(crate::nn::onnx::OnnxEvaluator::load_belief(path)?))
}

#[cfg(not(feature = "onnx"))]
pub fn belief_model(_path: &str) -> Result<std::sync::Arc<dyn super::belief::BeliefModel>, String> {
    Err("belief models need the briscola crate built with the `onnx` feature".into())
}

#[cfg(not(feature = "onnx"))]
fn az_agent(_path: &str, _spec: &SearchSpec) -> Result<super::az::AzAgent, String> {
    Err("network agents need the briscola crate built with the `onnx` feature".into())
}

#[cfg(not(feature = "onnx"))]
fn net_agent(_path: &str) -> Result<super::net::NetAgent, String> {
    Err("network agents need the briscola crate built with the `onnx` feature".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case("mcts", "MCTS")]
    #[case("mcts:300", "MCTS300")]
    #[case("mcts:200ms", "MCTS200ms")]
    #[case("ismcts", "ISMCTS")]
    #[case("ismcts:300", "ISMCTS300")]
    #[case("ismcts:200ms", "ISMCTS200ms")]
    #[case("ismcts-bot:300", "ISMCTSBot300")]
    #[case("ismcts:1000:c=0.5:mw=0.01", "ISMCTS1000:c0.5:mw0.01")]
    #[case("ismcts:c=1.4", "ISMCTSc1.4")]
    #[case("ismcts:200ms:t=4", "ISMCTS200ms:t4")]
    #[case("mcts:500:c=1", "MCTS500:c1")]
    #[case("ismcts:300:keyed", "ISMCTS300:keyed")]
    #[case("ismcts:keyed", "ISMCTSkeyed")]
    fn cli_names_build_the_right_agent(#[case] spec: &str, #[case] name: &str) {
        assert_eq!(make_agent(spec).name(), name);
    }

    #[rstest]
    #[case("bot:5")]
    #[case("mcts:300:mw=0.1")]
    #[case("ismcts:300:300")]
    #[case("ismcts:c=abc")]
    #[case("ismcts:t=0")]
    #[case("ismcts:foo=1")]
    #[case("ismcts:300:two")]
    #[case("ismcts:300:sharp")]
    #[case("nope")]
    #[case("net")]
    #[case("net:/no/such/model.onnx")]
    #[case("az")]
    #[case("az:/no/such/model.onnx:200")]
    #[case("rebel")]
    #[case("rebel:/no/such/model.onnx")]
    #[case("rebel:/no/such/model.onnx:end=x")]
    #[case("ismcts:300:pe=2")]
    #[case("mcts:300:belief=x.onnx")]
    #[case("ismcts:300:be=0.1")]
    #[case("ismcts:300:belief=")]
    #[case("ismcts:300:belief=/no/such/model.onnx")]
    #[case("ismcts:300:belief=x.onnx:be=2")]
    #[case("mcts:300:keyed")]
    #[case("ismcts:300:keyed:keyed:400")]
    fn invalid_specs_are_rejected(#[case] spec: &str) {
        assert!(try_make_agent(spec).is_err());
    }
}
