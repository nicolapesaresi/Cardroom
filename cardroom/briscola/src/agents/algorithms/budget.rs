//! Search budgets shared by the tree-search agents: a fixed number of
//! iterations or a wall-clock time limit.

use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    Iterations(usize),
    Time(Duration),
}

impl Budget {
    /// Parses a CLI budget: `500` (iterations) or `200ms` (time limit). Zero is rejected.
    pub fn parse(spec: &str) -> Option<Self> {
        let budget = match spec.strip_suffix("ms") {
            Some(ms) => Budget::Time(Duration::from_millis(ms.parse().ok()?)),
            None => Budget::Iterations(spec.parse().ok()?),
        };
        (budget != Budget::Iterations(0) && budget != Budget::Time(Duration::ZERO)).then_some(budget)
    }

    /// Short label for agent names: `500` or `200ms`.
    pub fn label(&self) -> String {
        match self {
            Budget::Iterations(n) => n.to_string(),
            Budget::Time(d) => format!("{}ms", d.as_millis()),
        }
    }

    /// Share of the budget for worker `t` of `threads`: iterations are split
    /// (remainder to the first workers), a time limit applies to every worker.
    pub fn split(self, t: usize, threads: usize) -> Self {
        match self {
            Budget::Iterations(n) => Budget::Iterations(n / threads + usize::from(t < n % threads)),
            time => time,
        }
    }

    /// Starts counting now: call `tick()` before every iteration.
    pub fn start(self) -> BudgetClock {
        self.start_at(Instant::now())
    }

    /// Counts a time limit from `start`, so parallel (or queued) searches of one
    /// move share a single deadline.
    pub fn start_at(self, start: Instant) -> BudgetClock {
        BudgetClock { budget: self, start, done: 0 }
    }
}

pub struct BudgetClock {
    budget: Budget,
    start: Instant,
    done: usize,
}

impl BudgetClock {
    /// Whether another iteration may run (and counts it).
    pub fn tick(&mut self) -> bool {
        let more = match self.budget {
            Budget::Iterations(n) => self.done < n,
            Budget::Time(limit) => self.start.elapsed() < limit,
        };
        self.done += usize::from(more);
        more
    }
}
