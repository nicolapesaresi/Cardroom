//! Endgame evaluation: grades an agent's play in the last three tricks (deck
//! empty, perfect information) against exact minimax.
//!
//! Port of the old Python `EndgameEvaluator`. The agent plays one seat against a
//! minimax opponent; each of its decisions is compared with the exact value of
//! every legal action.

use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use crate::agents::algorithms::minimax::{action_values, minimax};
use crate::agents::bot::BotAgent;
use crate::agents::generic::BriscolaAgent;
use crate::env::env::BriscolaEnv;

#[derive(Clone, Debug)]
pub struct EndgameRecord {
    /// Agent decisions with more than one legal action (forced moves are skipped).
    pub decisions: u32,
    /// Decisions whose exact point margin equals the best achievable one.
    pub point_optimal: u32,
    /// Decisions that keep the best achievable result (win / draw / loss).
    pub result_optimal: u32,
    pub agent_pts: i32,
    /// Agent points if both sides played minimax from the endgame start.
    pub optimal_pts: i32,
    /// `optimal_pts - agent_pts` (>= 0, the opponent plays optimally).
    pub regret_points: i32,
    /// 1 if the final result is worse than the optimal one.
    pub regret_result: u8,
}

/// Plays Bot vs Bot until the deck is empty, leaving 3 cards in each hand and an
/// empty table. Bot is used so that the positions are plausible.
pub fn generate_endgame() -> BriscolaEnv {
    let bot = BotAgent::default();
    let mut env = BriscolaEnv::new();
    while !env.dealer.deck.is_empty() {
        let action = bot.select_action(env.get_obs());
        env.step(action);
    }
    debug_assert!(env.cards_on_table.is_empty());
    debug_assert!(env.players.iter().all(|p| p.hand.len() == 3));
    env
}

fn margin(env: &BriscolaEnv, seat: usize) -> i32 {
    env.players[seat].points - env.players[1 - seat].points
}

/// Evaluates `agent` playing `seat` from the endgame `start` against minimax.
pub fn evaluate_endgame(start: &BriscolaEnv, agent: &dyn BriscolaAgent, seat: usize) -> EndgameRecord {
    // Reference line: minimax for both sides.
    let mut optimal = start.clone();
    while !optimal.done {
        let action = minimax(optimal.get_obs());
        optimal.step(action);
    }
    let optimal_margin = margin(&optimal, seat);

    let mut env = start.clone();
    let (mut decisions, mut point_optimal, mut result_optimal) = (0, 0, 0);
    while !env.done {
        let action = if env.current_player_id == seat {
            let action = agent.select_action(env.get_obs());
            let values = action_values(&env);
            if values.len() > 1 {
                let best = values.iter().map(|&(_, v)| v).max().unwrap();
                let chosen = values.iter().find(|&&(a, _)| a == action).unwrap().1;
                decisions += 1;
                point_optimal += u32::from(chosen == best);
                result_optimal += u32::from(chosen.signum() == best.signum());
            }
            action
        } else {
            minimax(env.get_obs())
        };
        env.step(action);
    }

    let agent_pts = env.players[seat].points;
    let optimal_pts = optimal.players[seat].points;
    EndgameRecord {
        decisions,
        point_optimal,
        result_optimal,
        agent_pts,
        optimal_pts,
        regret_points: optimal_pts - agent_pts,
        regret_result: u8::from(margin(&env, seat).signum() < optimal_margin.signum()),
    }
}

/// Generates `n_endgames` endgames and evaluates the agent in both seats of each
/// (in parallel). Prints a CSV (one row per endgame and seat) or a summary.
pub fn evaluate_n_endgames(agent: &dyn BriscolaAgent, n_endgames: usize, csv: bool) {
    let pb = ProgressBar::new(n_endgames as u64);
    pb.set_style(
        ProgressStyle::with_template("{spinner:.green} [{bar:40.cyan/blue}] {pos}/{len}  ({per_sec}, eta {eta})")
            .unwrap()
            .progress_chars("=>-"),
    );

    let records: Vec<[EndgameRecord; 2]> = (0..n_endgames)
        .into_par_iter()
        .map(|_| {
            let start = generate_endgame();
            let pair = [evaluate_endgame(&start, agent, 0), evaluate_endgame(&start, agent, 1)];
            pb.inc(1);
            pair
        })
        .collect();
    pb.finish_and_clear();

    if csv {
        println!("endgame,seat,agent,decisions,point_optimal,result_optimal,agent_pts,optimal_pts,regret_points,regret_result");
        for (i, pair) in records.iter().enumerate() {
            for (seat, r) in pair.iter().enumerate() {
                println!(
                    "{},{},{},{},{},{},{},{},{},{}",
                    i + 1, seat, agent.name(), r.decisions, r.point_optimal, r.result_optimal,
                    r.agent_pts, r.optimal_pts, r.regret_points, r.regret_result,
                );
            }
        }
        return;
    }

    let all: Vec<&EndgameRecord> = records.iter().flatten().collect();
    let n = all.len() as f64;
    let decisions: u32 = all.iter().map(|r| r.decisions).sum();
    let point_opt: u32 = all.iter().map(|r| r.point_optimal).sum();
    let result_opt: u32 = all.iter().map(|r| r.result_optimal).sum();
    let regret_pts: i32 = all.iter().map(|r| r.regret_points).sum();
    let regret_res: u32 = all.iter().map(|r| r.regret_result as u32).sum();
    println!("Endgame evaluation of {} vs minimax: {} endgames x 2 seats", agent.name(), n_endgames);
    println!("  Point-optimal decisions:  {:5.1}%  ({}/{})", point_opt as f64 / decisions as f64 * 100.0, point_opt, decisions);
    println!("  Result-optimal decisions: {:5.1}%  ({}/{})", result_opt as f64 / decisions as f64 * 100.0, result_opt, decisions);
    println!("  Avg points lost per endgame: {:.2}", regret_pts as f64 / n);
    println!("  Endgames with a worse result: {:.1}%  ({}/{})", regret_res as f64 / n * 100.0, regret_res, all.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::random::RandomAgent;

    #[test]
    fn generated_endgames_start_after_the_last_draw() {
        for _ in 0..20 {
            let env = generate_endgame();
            assert!(env.dealer.deck.is_empty());
            assert!(env.cards_on_table.is_empty());
            assert!(env.players.iter().all(|p| p.hand.len() == 3));
            assert!(!env.done);
        }
    }

    #[test]
    fn minimax_agent_is_always_optimal() {
        // Bot plays minimax once the deck is empty, so it must have zero regret.
        let bot = BotAgent::default();
        for _ in 0..30 {
            let start = generate_endgame();
            for seat in 0..2 {
                let r = evaluate_endgame(&start, &bot, seat);
                assert_eq!(r.decisions, 2);
                assert_eq!(r.point_optimal, r.decisions);
                assert_eq!(r.result_optimal, r.decisions);
                assert_eq!(r.regret_points, 0);
                assert_eq!(r.regret_result, 0);
            }
        }
    }

    #[test]
    fn regret_is_never_negative() {
        let random = RandomAgent::default();
        for _ in 0..50 {
            let start = generate_endgame();
            for seat in 0..2 {
                let r = evaluate_endgame(&start, &random, seat);
                assert!(r.regret_points >= 0);
                // a point-optimal move is always result-optimal
                assert!(r.point_optimal <= r.result_optimal);
                assert!(r.result_optimal <= r.decisions);
            }
        }
    }
}
