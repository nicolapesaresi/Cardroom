//! Counterfactual regret minimization over a public belief state (`pbs`): finds an
//! equilibrium of the next tricks for *every* hand both players could hold.
//!
//! The tree is public (cards played); each node carries vectors over hands. Regret updates
//! are simultaneous with linear weighting (Linear CFR). The search stops after a number of
//! tricks, before the draw, where a [`CutValue`] (the value network) gives each hand's
//! value; without a limit it runs to the final score.
//!
//! Information sets are (public history, current hand). Merging the draw orders that lead
//! to the same hand loses nothing: they have the same future and the same beliefs.
//!
//! Once the whole rest of the game is a small tree ([`horizon`]), the search plays to the end
//! instead of stopping at the cut: from trick 17 (one hidden draw left) it has about 100k
//! nodes, 0.2 s for 100 iterations; from trick 16 millions. This is a size limit, not an
//! endgame rule: the same CFR, with no network error at the leaves.

use crate::agents::algorithms::pbs::{Belief, Draw, HandTable, PublicState, bits, rank_below};

/// Weights of the final result (+1 / 0 / −1) and of the margin (points / 120).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Utility {
    pub result: f32,
    pub margin: f32,
}

impl Utility {
    pub fn win_first(margin_weight: f32) -> Self {
        Self { result: 1.0, margin: margin_weight }
    }

    fn of(&self, components: [f32; 2]) -> f32 {
        self.result * components[0] + self.margin * components[1]
    }
}

/// Default for [`horizon`]: play to the end once at most this many cards are left to draw
/// (the face-up trump included), i.e. from trick 17.
pub const END_DECK: usize = 2;

/// The search limit at `root`: to the end of the game once at most `end_deck` cards are left
/// to draw, else one trick and `net`.
pub fn horizon<'a>(root: &PublicState, end_deck: Option<usize>, net: &'a dyn CutValue) -> Option<(usize, &'a dyn CutValue)> {
    if end_deck.is_some_and(|d| root.deck <= d) { None } else { Some((1, net)) }
}

/// A position where the search stops: a trick was just played, the draw is pending.
pub struct Cut<'a> {
    pub state: PublicState,
    /// Canonical ids of the local cards the ranges are indexed by.
    pub cards: &'a [u8],
    pub hand_size: usize,
    /// Unnormalized; hands holding cards already played have weight 0.
    pub ranges: [&'a [f32]; 2],
}

/// Values at the cut. `out` holds, for each cut in order, player 0's expected result per hand,
/// its expected margin per hand, then the same for player 1 (each from that player's view,
/// given its hand and the other player's range).
pub trait CutValue: Send + Sync {
    fn evaluate(&self, cuts: &[Cut<'_>], out: &mut [f32]);
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Lead,
    Reply { lead: usize },
    /// Trick over, the next one follows (after the draw, if any).
    Between,
    Cut,
    End,
}

const NONE: usize = usize::MAX;

struct Node {
    kind: Kind,
    state: PublicState,
    /// Local cards the hands can hold here.
    pool: u64,
    hand: [usize; 2],
    /// Tricks left to search (the current one included).
    tricks: usize,
    /// First child; a decision node has one child per pool card, in card order.
    child: usize,
    /// Offsets of each player's vectors in `reach` and `cfv`.
    vec: [usize; 2],
    /// Offset of the actor's strategy, `NONE` if the move is forced.
    strat: usize,
    /// The actor has not acted before in this tree.
    first: bool,
}

impl Node {
    fn actor(&self) -> usize {
        match self.kind {
            Kind::Reply { .. } => 1 - self.state.leader,
            _ => self.state.leader,
        }
    }

    fn is_decision(&self) -> bool {
        matches!(self.kind, Kind::Lead | Kind::Reply { .. })
    }
}

/// What the upward pass does at decision nodes.
#[derive(Clone, Copy, PartialEq)]
enum Up {
    Learn,
    Evaluate,
    BestResponse(usize),
}

/// Expected result and margin of every root hand, per player, given the other's range.
pub struct RootValues {
    pub result: [Vec<f32>; 2],
    pub margin: [Vec<f32>; 2],
}

/// One player's strategies for the root trick, in `Belief` layout (`[hand · k + i]`).
#[derive(Clone, Debug)]
pub struct TrickPolicy {
    pub lead: Vec<f32>,
    /// The reply to each possible lead, by the lead's rank among `pool`.
    replies: Vec<Vec<f32>>,
    /// Local cards the leader could play.
    pool: u64,
    layout: u64,
}

impl TrickPolicy {
    /// The reply strategy to `lead` (canonical id).
    pub fn reply(&self, lead: usize) -> &[f32] {
        &self.replies[rank_below(self.pool, rank_below(self.layout, lead))]
    }
}

pub struct Solver<'a> {
    table: &'static HandTable,
    layout: PublicState,
    cards: Vec<u8>,
    utility: Utility,
    cut: Option<&'a dyn CutValue>,
    nodes: Vec<Node>,
    reach: Vec<f32>,
    cfv: Vec<f32>,
    regret: Vec<f32>,
    /// Sum of the past strategies, weighted by reach and iteration.
    sum: Vec<f32>,
    /// Strategy in use: the current one while learning, else the average.
    strat: Vec<f32>,
    cut_nodes: Vec<usize>,
    /// Raw outputs of the last cut evaluation.
    cut_out: Vec<f32>,
    iterations: usize,
}

impl<'a> Solver<'a> {
    /// `cut`: stop after this many tricks and ask this evaluator; `None` plays to the end.
    pub fn new(root: &Belief, utility: Utility, cut: Option<(usize, &'a dyn CutValue)>) -> Self {
        let layout = root.state;
        assert!(!layout.draw_pending() && layout.hand_size() > 0, "a search starts with a trick to play");
        let mut s = Self {
            table: root.table(),
            layout,
            cards: layout.cards(),
            utility,
            cut: cut.map(|c| c.1),
            nodes: vec![],
            reach: vec![],
            cfv: vec![],
            regret: vec![],
            sum: vec![],
            strat: vec![],
            cut_nodes: vec![],
            cut_out: vec![],
            iterations: 0,
        };
        let tricks = cut.map_or(usize::MAX, |c| c.0);
        assert!(tricks > 0, "search at least one trick");
        s.build(tricks);
        for p in 0..2 {
            let v = s.nodes[0].vec[p];
            s.reach[v..v + root.ranges[p].len()].copy_from_slice(&root.ranges[p]);
        }
        s
    }

    /// Breadth first, so every node's vectors come before its children's.
    fn build(&mut self, tricks: usize) {
        let k = self.layout.hand_size();
        let (mut vectors, mut strategies) = (0, 0);
        let mut push = |nodes: &mut Vec<Node>, kind, state: PublicState, pool, hand: [usize; 2], tricks, t: &HandTable, first| {
            let vec = [vectors, vectors + t.len(hand[0])];
            vectors += t.len(hand[0]) + t.len(hand[1]);
            let mut n = Node { kind, state, pool, hand, tricks, child: 0, vec, strat: NONE, first };
            if n.is_decision() && hand[n.actor()] > 1 {
                n.strat = strategies;
                strategies += t.len(hand[n.actor()]) * hand[n.actor()];
            }
            nodes.push(n);
        };
        let t = self.table;
        let layout = self.layout;
        let root_pool = layout.to_local(layout.pool());
        let mut nodes = vec![];
        push(&mut nodes, Kind::Lead, layout, root_pool, [k, k], tricks, t, true);
        let mut i = 0;
        while i < nodes.len() {
            let child = nodes.len();
            let Node { kind, state, pool, hand, tricks, first, .. } = nodes[i];
            match kind {
                Kind::Lead => {
                    let mut h = hand;
                    h[state.leader] -= 1;
                    for a in bits(pool) {
                        push(&mut nodes, Kind::Reply { lead: a }, state, pool & !(1 << a), h, tricks, t, first);
                    }
                }
                Kind::Reply { lead } => {
                    for b in bits(pool) {
                        let s = state.after_trick(self.cards[lead] as usize, self.cards[b] as usize);
                        let k = s.hand_size();
                        let kind = match (k + s.deck, tricks) {
                            (0, _) => Kind::End,
                            (_, 1) => Kind::Cut,
                            _ => Kind::Between,
                        };
                        push(&mut nodes, kind, s, pool & !(1 << b), [k, k], tricks - 1, t, false);
                        if kind == Kind::Cut {
                            self.cut_nodes.push(nodes.len() - 1);
                        }
                    }
                }
                Kind::Between => {
                    let s = state.after_draw();
                    let k = s.hand_size();
                    let pool = bits(s.pool()).fold(0, |m, c| m | 1 << rank_below(layout.unplayed, c));
                    push(&mut nodes, Kind::Lead, s, pool, [k, k], tricks, t, false);
                }
                Kind::Cut | Kind::End => {}
            }
            nodes[i].child = child;
            i += 1;
        }
        self.nodes = nodes;
        self.reach = vec![0.0; vectors];
        self.cfv = vec![0.0; vectors];
        self.regret = vec![0.0; strategies];
        self.sum = vec![0.0; strategies];
        self.strat = vec![0.0; strategies];
        let cut_size: usize = self.cut_nodes.iter().map(|&i| 4 * self.table.len(self.nodes[i].hand[0])).sum();
        self.cut_out = vec![0.0; cut_size];
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Runs `n` more iterations, then switches to the average strategy.
    pub fn run(&mut self, n: usize) {
        self.iterate(n);
        self.finish();
    }

    /// Like [`run`](Self::run), and also returns the strategy one iteration played, drawn
    /// with probability ∝ its weight in the average (∝ its number, under linear weighting):
    /// self-play moves on by it (ReBeL).
    pub fn run_sampled(&mut self, n: usize) -> TrickPolicy {
        assert!(n > 0 && self.iterations == 0, "a fresh solver and at least one iteration");
        let mut x = crate::rng::unit_f64() * (n * (n + 1) / 2) as f64;
        let t = (1..=n).find(|&i| {
            x -= i as f64;
            x < 0.0
        });
        let t = t.unwrap_or(n);
        self.iterate(t - 1);
        self.load_strategy(false);
        let policy = self.policy();
        self.iterate(n - t + 1);
        self.finish();
        policy
    }

    /// The average strategy of the root trick (after `run`).
    pub fn average_policy(&self) -> TrickPolicy {
        self.policy()
    }

    fn policy(&self) -> TrickPolicy {
        let root = &self.nodes[0];
        TrickPolicy {
            lead: self.node_strategy(0),
            replies: (0..bits(root.pool).count()).map(|i| self.node_strategy(root.child + i)).collect(),
            pool: root.pool,
            layout: self.layout.unplayed,
        }
    }

    fn finish(&mut self) {
        self.load_strategy(true);
        self.down();
        self.evaluate_cuts();
    }

    fn iterate(&mut self, n: usize) {
        for _ in 0..n {
            // linear weighting: iteration i ends up with weight ∝ i
            let d = self.iterations as f32 / (self.iterations + 1) as f32;
            self.iterations += 1;
            self.regret.iter_mut().for_each(|x| *x *= d);
            self.sum.iter_mut().for_each(|x| *x *= d);
            self.load_strategy(false);
            self.down();
            self.accumulate();
            self.evaluate_cuts();
            self.up(Up::Learn, self.utility);
        }
    }

    /// Sets `strat` to the average strategy, or to regret matching on the current regrets.
    fn load_strategy(&mut self, average: bool) {
        let from = if average { &self.sum } else { &self.regret };
        for n in self.nodes.iter().filter(|n| n.strat != NONE) {
            let k = n.hand[n.actor()];
            let len = self.table.len(k) * k;
            let src = from[n.strat..n.strat + len].chunks_exact(k);
            for (out, w) in self.strat[n.strat..n.strat + len].chunks_exact_mut(k).zip(src) {
                let z: f32 = w.iter().map(|x| x.max(0.0)).sum();
                for (o, x) in out.iter_mut().zip(w) {
                    *o = if z > 0.0 { x.max(0.0) / z } else { 1.0 / k as f32 };
                }
            }
        }
    }

    /// Adds the current strategy, weighted by its player's reach, to the average. At a
    /// player's first decision the reach is the (constant) root weight of the hand, so it is
    /// left out: hands of weight 0 then get a meaningful strategy too.
    fn accumulate(&mut self) {
        for n in self.nodes.iter().filter(|n| n.strat != NONE) {
            let (p, k) = (n.actor(), n.hand[n.actor()]);
            for h in 0..self.table.len(k) {
                let w = if n.first { 1.0 } else { self.reach[n.vec[p] + h] };
                if w > 0.0 {
                    for j in n.strat + h * k..n.strat + (h + 1) * k {
                        self.sum[j] += w * self.strat[j];
                    }
                }
            }
        }
    }

    /// Both players' ranges at every node, under the strategy in use.
    fn down(&mut self) {
        let t = self.table;
        for n in &self.nodes {
            if matches!(n.kind, Kind::Cut | Kind::End) {
                continue;
            }
            let (before, after) = self.reach.split_at_mut(self.nodes[n.child].vec[0]);
            let base = before.len();
            let ranges: [&[f32]; 2] = std::array::from_fn(|p| &before[n.vec[p]..n.vec[p] + t.len(n.hand[p])]);
            if n.kind == Kind::Between {
                let (c, draw, k) = (&self.nodes[n.child], Draw::pending(&n.state, &self.layout), n.hand[0]);
                for p in 0..2 {
                    let out = &mut after[c.vec[p] - base..][..t.len(c.hand[p])];
                    draw.push(t, k, n.pool, p == n.state.leader, ranges[p], out);
                }
                continue;
            }
            let (p, q) = (n.actor(), 1 - n.actor());
            let k = n.hand[p];
            for (c, a) in self.nodes[n.child..].iter().zip(bits(n.pool)) {
                let out = &mut after[c.vec[p] - base..][..t.len(k - 1)];
                for (g, o) in out.iter_mut().enumerate() {
                    let m = t.masks[k - 1][g];
                    *o = if m & !c.pool != 0 {
                        0.0
                    } else {
                        let h = t.add(k - 1, g, a);
                        let s = if n.strat == NONE { 1.0 } else { self.strat[n.strat + h * k + rank_below(m, a)] };
                        ranges[p][h] * s
                    };
                }
                let out = &mut after[c.vec[q] - base..][..t.len(n.hand[q])];
                for ((o, &r), &m) in out.iter_mut().zip(ranges[q]).zip(&t.masks[n.hand[q]]) {
                    *o = if m >> a & 1 == 1 { 0.0 } else { r };
                }
            }
        }
    }

    /// Asks the evaluator for the values of every cut, given the ranges in `reach`.
    fn evaluate_cuts(&mut self) {
        let Some(cut) = self.cut else { return };
        let cuts: Vec<Cut> = self
            .cut_nodes
            .iter()
            .map(|&i| {
                let n = &self.nodes[i];
                let len = self.table.len(n.hand[0]);
                let ranges = std::array::from_fn(|p| &self.reach[n.vec[p]..n.vec[p] + len]);
                Cut { state: n.state, cards: &self.cards, hand_size: n.hand[0], ranges }
            })
            .collect();
        if !cuts.is_empty() {
            cut.evaluate(&cuts, &mut self.cut_out);
        }
    }

    /// Counterfactual values from the leaves to the root, for `utility`.
    fn up(&mut self, mode: Up, utility: Utility) {
        let t = self.table;
        let mut cut_end = self.cut_out.len();
        let mut mass = vec![0.0; t.len(t.masks.len() - 1)];
        let mut masses = [mass.clone(), mass.clone()];
        for i in (0..self.nodes.len()).rev() {
            let n = &self.nodes[i];
            match n.kind {
                Kind::End => {
                    let d = n.state.points[0] - n.state.points[1];
                    let u = utility.of([d.signum() as f32, d as f32 / 120.0]);
                    self.cfv[n.vec[0]] = self.reach[n.vec[1]] * u;
                    self.cfv[n.vec[1]] = -self.reach[n.vec[0]] * u;
                }
                Kind::Cut => {
                    let len = t.len(n.hand[0]);
                    let out = &self.cut_out[cut_end - 4 * len..cut_end];
                    cut_end -= 4 * len;
                    for p in 0..2 {
                        let opp = &self.reach[n.vec[1 - p]..n.vec[1 - p] + len];
                        t.disjoint_mass(n.hand[0], opp, &mut mass[..len]);
                        let (result, margin) = out[2 * p * len..2 * (p + 1) * len].split_at(len);
                        for h in 0..len {
                            self.cfv[n.vec[p] + h] = mass[h] * utility.of([result[h], margin[h]]);
                        }
                        masses[p][..len].copy_from_slice(&mass[..len]);
                    }
                    // what one player wins the other loses: split the evaluator's error evenly
                    let dot = |p: usize, x: &[f32]| -> f32 {
                        self.reach[n.vec[p]..n.vec[p] + len].iter().zip(x).map(|(r, x)| r * x).sum()
                    };
                    let z = dot(0, &masses[0][..len]);
                    if z > 0.0 {
                        let total: f32 = (0..2).map(|p| dot(p, &self.cfv[n.vec[p]..n.vec[p] + len])).sum();
                        let shift = total / (2.0 * z);
                        for p in 0..2 {
                            let v = &mut self.cfv[n.vec[p]..n.vec[p] + len];
                            v.iter_mut().zip(&masses[p]).for_each(|(v, m)| *v -= shift * m);
                        }
                    }
                }
                Kind::Between => {
                    let c = &self.nodes[n.child];
                    let draw = Draw::pending(&n.state, &self.layout);
                    let (before, after) = self.cfv.split_at_mut(c.vec[0]);
                    for p in 0..2 {
                        let values = &after[c.vec[p] - before.len()..][..t.len(c.hand[p])];
                        let out = &mut before[n.vec[p]..n.vec[p] + t.len(n.hand[p])];
                        draw.pull(t, n.hand[p], n.pool, p == n.state.leader, values, out);
                    }
                }
                Kind::Lead | Kind::Reply { .. } => {
                    let (p, q) = (n.actor(), 1 - n.actor());
                    let k = n.hand[p];
                    let (before, after) = self.cfv.split_at_mut(self.nodes[n.child].vec[0]);
                    let base = before.len();
                    for (h, &m) in t.masks[k].iter().enumerate().filter(|(_, m)| **m & !n.pool == 0) {
                        let mut v = [0.0; 3];
                        for (j, c) in bits(m).enumerate() {
                            let c = &self.nodes[n.child + rank_below(n.pool, c)];
                            v[j] = after[c.vec[p] - base + t.without[k][h][j] as usize];
                        }
                        let v = &v[..k];
                        let value = if mode == Up::BestResponse(p) {
                            v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                        } else if n.strat == NONE {
                            v[0]
                        } else {
                            let at = n.strat + h * k;
                            let value = v.iter().zip(&self.strat[at..at + k]).map(|(v, s)| v * s).sum();
                            if mode == Up::Learn {
                                self.regret[at..at + k].iter_mut().zip(v).for_each(|(r, v)| *r += v - value);
                            }
                            value
                        };
                        before[n.vec[p] + h] = value;
                    }
                    let out = &mut before[n.vec[q]..n.vec[q] + t.len(n.hand[q])];
                    out.fill(0.0);
                    for (c, a) in self.nodes[n.child..].iter().zip(bits(n.pool)) {
                        let values = &after[c.vec[q] - base..][..out.len()];
                        for ((o, &v), &m) in out.iter_mut().zip(values).zip(&t.masks[n.hand[q]]) {
                            if m >> a & 1 == 0 && m & !n.pool == 0 {
                                *o += v;
                            }
                        }
                    }
                }
            }
        }
    }

    /// The average strategy for the lead: `[hand · hand_size + i]` = probability of playing
    /// the hand's `i`-th card (`Belief` layout).
    pub fn lead_strategy(&self) -> Vec<f32> {
        self.node_strategy(0)
    }

    /// The average strategy of the reply to `lead` (canonical id), same layout.
    pub fn reply_strategy(&self, lead: usize) -> Vec<f32> {
        self.node_strategy(self.nodes[0].child + rank_below(self.nodes[0].pool, rank_below(self.layout.unplayed, lead)))
    }

    fn node_strategy(&self, i: usize) -> Vec<f32> {
        let n = &self.nodes[i];
        let k = n.hand[n.actor()];
        let len = self.table.len(k) * k;
        if n.strat == NONE { vec![1.0; len] } else { self.strat[n.strat..n.strat + len].to_vec() }
    }

    /// Value of every root hand when both players follow the average strategy.
    pub fn root_values(&mut self) -> RootValues {
        let mut component = |u| {
            self.up(Up::Evaluate, u);
            self.root_per_hand()
        };
        RootValues {
            result: component(Utility { result: 1.0, margin: 0.0 }),
            margin: component(Utility { result: 0.0, margin: 1.0 }),
        }
    }

    /// Passes the average strategy's values for `utility` up the tree, for
    /// [`hand_value`](Self::hand_value) and [`card_value`](Self::card_value) (after `run`).
    pub fn evaluate(&mut self, utility: Utility) {
        self.up(Up::Evaluate, utility);
    }

    /// A decision of the root trick: the lead, or the reply to `lead` (canonical id).
    fn decision(&self, lead: Option<usize>) -> &Node {
        let root = &self.nodes[0];
        lead.map_or(root, |c| &self.nodes[root.child + rank_below(root.pool, rank_below(self.layout.unplayed, c))])
    }

    /// Player `p`'s range at a decision of the root trick, over its hands there (the leader's
    /// no longer hold the card led), and their size.
    pub fn range(&self, lead: Option<usize>, p: usize) -> (&[f32], usize) {
        let n = self.decision(lead);
        (&self.reach[n.vec[p]..n.vec[p] + self.table.len(n.hand[p])], n.hand[p])
    }

    /// Weight of the other player's hands that can go with `p` holding `hand` (local cards).
    fn mass_against(&self, lead: Option<usize>, p: usize, hand: u64) -> f32 {
        let (range, k) = self.range(lead, 1 - p);
        range.iter().zip(&self.table.masks[k]).filter(|(_, m)| **m & hand == 0).map(|(r, _)| r).sum()
    }

    /// Player `p`'s expected value at a decision of the root trick when it holds `hand`
    /// (canonical ids), in the utility last passed to [`evaluate`](Self::evaluate).
    pub fn hand_value(&self, lead: Option<usize>, p: usize, hand: u64) -> f32 {
        let hand = self.layout.to_local(hand);
        self.cfv[self.decision(lead).vec[p] + HandTable::index(hand)] / self.mass_against(lead, p, hand)
    }

    /// The same for the player to move if it plays `card` now and follows the average
    /// strategy afterwards.
    pub fn card_value(&self, lead: Option<usize>, hand: u64, card: usize) -> f32 {
        let n = self.decision(lead);
        let (p, hand, card) = (n.actor(), self.layout.to_local(hand), rank_below(self.layout.unplayed, card));
        debug_assert!(hand >> card & 1 == 1, "the card is in hand");
        let child = &self.nodes[n.child + rank_below(n.pool, card)];
        self.cfv[child.vec[p] + HandTable::index(hand & !(1 << card))] / self.mass_against(lead, p, hand)
    }

    fn root_per_hand(&self) -> [Vec<f32>; 2] {
        let (n, t) = (&self.nodes[0], self.table);
        std::array::from_fn(|p| {
            let len = t.len(n.hand[p]);
            let mut mass = vec![0.0; len];
            t.disjoint_mass(n.hand[p], &self.reach[n.vec[1 - p]..n.vec[1 - p] + len], &mut mass);
            let cfv = &self.cfv[n.vec[p]..n.vec[p] + len];
            cfv.iter().zip(&mass).map(|(v, m)| if *m > 0.0 { v / m } else { 0.0 }).collect()
        })
    }

    /// Player `p`'s expected value at the root from the last upward pass.
    fn root_mean(&self, p: usize) -> f64 {
        let (n, t) = (&self.nodes[0], self.table);
        let len = t.len(n.hand[p]);
        let (own, opp) = (&self.reach[n.vec[p]..n.vec[p] + len], &self.reach[n.vec[1 - p]..n.vec[1 - p] + len]);
        let mut mass = vec![0.0; len];
        t.disjoint_mass(n.hand[p], opp, &mut mass);
        let z: f64 = own.iter().zip(&mass).map(|(r, m)| *r as f64 * *m as f64).sum();
        let v: f64 = own.iter().zip(&self.cfv[n.vec[p]..n.vec[p] + len]).map(|(r, v)| *r as f64 * *v as f64).sum();
        v / z
    }

    /// Training targets for the cut `pre` this search started after (`pre` is the belief
    /// before the draw; the root is `pre.after_draw()`): each hand's expected result and
    /// margin before the draw, under the average strategy. Indexed like `pre.ranges`; 0 for
    /// hands the other player's range rules out.
    pub fn cut_targets(&mut self, pre: &Belief) -> RootValues {
        let root = &self.nodes[0];
        assert_eq!(pre.state.after_draw(), root.state, "the search must start after this cut");
        let (t, k) = (self.table, pre.state.hand_size());
        let draw = Draw::pending(&pre.state, &pre.state);
        let pool = pre.state.to_local(pre.state.pool());
        // the root ranges are the pushed ranges divided by their sum (`Belief::after_draw`)
        let (mut z, mut mass) = ([0.0f32; 2], [vec![0.0; t.len(k)], vec![0.0; t.len(k)]]);
        for p in 0..2 {
            let mut pushed = vec![0.0; t.len(draw.grow(k))];
            draw.push(t, k, pool, p == pre.state.leader, &pre.ranges[p], &mut pushed);
            z[p] = pushed.iter().sum();
            t.disjoint_mass(k, &pre.ranges[p], &mut mass[p]);
        }
        let mut component = |u: Utility| -> [Vec<f32>; 2] {
            self.up(Up::Evaluate, u);
            let root = &self.nodes[0];
            std::array::from_fn(|p| {
                let cfv = &self.cfv[root.vec[p]..root.vec[p] + t.len(root.hand[p])];
                let mut out = vec![0.0; t.len(k)];
                draw.pull(t, k, pool, p == pre.state.leader, cfv, &mut out);
                let (z, mass) = (z[1 - p], &mass[1 - p]);
                out.iter_mut().zip(mass).for_each(|(v, &m)| *v = if m > 0.0 { *v * z / m } else { 0.0 });
                out
            })
        };
        RootValues {
            result: component(Utility { result: 1.0, margin: 0.0 }),
            margin: component(Utility { result: 0.0, margin: 1.0 }),
        }
    }

    /// Player 0's expected utility when both follow the average strategy.
    pub fn value(&mut self) -> f64 {
        self.up(Up::Evaluate, self.utility);
        self.root_mean(0)
    }

    /// How much a perfect opponent gains against the average strategy, averaged over the two
    /// seats, in units of `utility` (0 = equilibrium). Only for searches to the end: at a cut
    /// the values depend on the ranges, so no best response is defined.
    pub fn exploitability(&mut self, utility: Utility) -> f64 {
        assert!(self.cut.is_none(), "exploitability needs a search to the end of the game");
        let gain: f64 = (0..2)
            .map(|p| {
                self.up(Up::BestResponse(p), utility);
                self.root_mean(p)
            })
            .sum();
        gain / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::algorithms::minimax::action_values;
    use crate::env::cards::BriscolaCard;
    use crate::env::encoding::{N_CARDS, canonical_id};
    use crate::env::env::BriscolaEnv;

    const MIX: Utility = Utility { result: 1.0, margin: 0.05 };
    const MARGIN: Utility = Utility { result: 0.0, margin: 1.0 };

    /// A game played at random (so every hand stays equally likely) up to `deck` cards left.
    fn position(seed: u64, deck: usize) -> (BriscolaEnv, Vec<BriscolaCard>) {
        crate::rng::seed(seed);
        let mut env = BriscolaEnv::new();
        let trump = env.dealer.briscola;
        let mut cards = vec![env.dealer.deck[0]; N_CARDS];
        for c in env.dealer.deck.iter().chain(env.players.iter().flat_map(|p| p.hand.iter())) {
            cards[canonical_id(c, trump) as usize] = *c;
        }
        while env.dealer.deck.len() > deck {
            for _ in 0..2 {
                let legal = env.get_legal_actions();
                env.step(*crate::rng::choose(&legal).unwrap());
            }
        }
        (env, cards)
    }

    /// `env` with the given hands (local to `b`) and hidden deck order.
    fn deal(env: &BriscolaEnv, b: &Belief, cards: &[BriscolaCard], hands: [u64; 2], hidden: &[usize]) -> BriscolaEnv {
        let ids = b.state.cards();
        let card = |c: usize| cards[ids[c] as usize];
        let mut e = env.clone();
        for p in 0..2 {
            e.players[p].hand = bits(hands[p]).map(card).collect();
        }
        e.dealer.deck.truncate(1);
        e.dealer.deck.extend(hidden.iter().map(|&c| card(c)));
        if b.state.deck == 0 {
            e.dealer.deck.clear();
        }
        e
    }

    fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
        if items.is_empty() {
            return vec![vec![]];
        }
        (0..items.len())
            .flat_map(|i| {
                let mut rest = items.to_vec();
                let x = rest.remove(i);
                permutations(&rest).into_iter().map(move |mut p| {
                    p.push(x);
                    p
                })
            })
            .collect()
    }

    /// Expected utility of player 0 by playing every line of the real engine under the
    /// solver's strategy. `at_cut` values the positions where the search stops.
    fn play_out(s: &Solver, i: usize, env: &BriscolaEnv, at_cut: &dyn Fn(&BriscolaEnv) -> f32) -> f64 {
        let n = &s.nodes[i];
        match n.kind {
            Kind::End => {
                assert!(env.done);
                let d = env.players[0].points - env.players[1].points;
                s.utility.of([d.signum() as f32, d as f32 / 120.0]) as f64
            }
            Kind::Cut => at_cut(env) as f64,
            Kind::Between => play_out(s, n.child, env, at_cut),
            _ => {
                let p = env.current_player_id;
                assert_eq!(p, n.actor());
                let trump = env.dealer.briscola;
                let local = |c: &BriscolaCard| rank_below(s.layout.unplayed, canonical_id(c, trump) as usize);
                let hand = env.players[p].hand.iter().fold(0u64, |m, c| m | 1 << local(c));
                let k = n.hand[p];
                assert_eq!(hand.count_ones() as usize, k);
                env.get_legal_actions()
                    .into_iter()
                    .map(|a| {
                        let c = local(&env.players[p].hand[a.idx()]);
                        let at = n.strat.wrapping_add(HandTable::index(hand) * k + rank_below(hand, c));
                        let prob = if n.strat == NONE { 1.0 } else { s.strat[at] as f64 };
                        let mut next = env.clone();
                        next.step(a);
                        prob * play_out(s, n.child + rank_below(n.pool, c), &next, at_cut)
                    })
                    .sum()
            }
        }
    }

    /// Player 0's expected utility over every deal of `b`, using the real engine.
    fn engine_value(s: &Solver, b: &Belief, env: &BriscolaEnv, cards: &[BriscolaCard], at_cut: &dyn Fn(&BriscolaEnv) -> f32) -> f64 {
        let (t, k) = (b.table(), b.state.hand_size());
        let pool = b.state.to_local(b.state.pool());
        let (mut total, mut mass) = (0.0, 0.0);
        for (h0, &w0) in b.ranges[0].iter().enumerate().filter(|(_, w)| **w > 0.0) {
            for (h1, &w1) in b.ranges[1].iter().enumerate().filter(|(_, w)| **w > 0.0) {
                let hands = [t.masks[k][h0], t.masks[k][h1]];
                if hands[0] & hands[1] != 0 {
                    continue;
                }
                let hidden: Vec<usize> = bits(pool & !hands[0] & !hands[1]).collect();
                let orders = permutations(&hidden);
                let w = w0 as f64 * w1 as f64;
                mass += w;
                for o in &orders {
                    let e = deal(env, b, cards, hands, o);
                    total += w / orders.len() as f64 * play_out(s, 0, &e, at_cut);
                }
            }
        }
        total / mass
    }

    fn randomize(s: &mut Solver) {
        s.sum.iter_mut().for_each(|x| *x = crate::rng::unit_f64().powi(3) as f32 + 0.01);
        s.run(0);
    }

    fn random_ranges(b: &mut Belief) {
        b.ranges.iter_mut().flatten().for_each(|w| *w *= crate::rng::unit_f64() as f32);
    }

    /// Arbitrary strategies and ranges from trick 17: the solver's expected value equals the
    /// real engine's over every deal and every line of play (rules, points, last draw).
    #[test]
    fn values_match_the_engine_to_the_end() {
        for seed in 0..3 {
            let (env, cards) = position(seed, 2);
            let mut b = Belief::uniform(PublicState::from_env(&env));
            random_ranges(&mut b);
            let mut s = Solver::new(&b, MIX, None);
            randomize(&mut s);
            let want = engine_value(&s, &b, &env, &cards, &|_| unreachable!());
            let got = s.value();
            assert!((got - want).abs() < 1e-5, "solver {} vs engine {}", got, want);
        }
    }

    /// Cut values that depend on both hands: player 0 − player 1 card points held, plus the
    /// score so far.
    struct HandPoints;
    fn held(points: [i32; 2], hands: [i32; 2]) -> f32 {
        (points[0] - points[1]) as f32 / 120.0 + (hands[0] - hands[1]) as f32 / 10.0
    }
    impl CutValue for HandPoints {
        fn evaluate(&self, cuts: &[Cut<'_>], out: &mut [f32]) {
            let mut at = 0;
            for c in cuts {
                let t = HandTable::get(c.cards.len());
                let (masks, len) = (&t.masks[c.hand_size], t.len(c.hand_size));
                let pts = |m: u64| bits(m).map(|x| crate::agents::algorithms::pbs::card_points(c.cards[x] as usize)).sum::<i32>();
                for p in 0..2 {
                    for h in 0..len {
                        let (mut v, mut z) = (0.0, 0.0);
                        for g in (0..len).filter(|&g| masks[g] & masks[h] == 0) {
                            let w = c.ranges[1 - p][g];
                            let pair = if p == 0 { [pts(masks[h]), pts(masks[g])] } else { [pts(masks[g]), pts(masks[h])] };
                            v += w * held(c.state.points, pair) * [1.0, -1.0][p];
                            z += w;
                        }
                        out[at + 2 * p * len + h] = 0.0;
                        out[at + (2 * p + 1) * len + h] = if z > 0.0 { v / z } else { 0.0 };
                    }
                }
                at += 4 * len;
            }
        }
    }

    /// The same check two tricks deep from trick 15, through a draw of hidden cards and with
    /// values at the cut.
    #[test]
    fn values_match_the_engine_through_hidden_draws_and_cuts() {
        for seed in 0..2 {
            let (env, cards) = position(10 + seed, 6);
            let mut b = Belief::uniform(PublicState::from_env(&env));
            // a few hands per player keep the enumeration small
            random_ranges(&mut b);
            for r in &mut b.ranges {
                let keep: Vec<usize> = (0..4).map(|_| crate::rng::random_range(0..r.len())).collect();
                r.iter_mut().enumerate().filter(|(i, _)| !keep.contains(i)).for_each(|(_, w)| *w = 0.0);
            }
            if b.mass() == 0.0 {
                panic!("pick another seed: no compatible hands");
            }
            let mut s = Solver::new(&b, MARGIN, Some((2, &HandPoints)));
            randomize(&mut s);
            // the engine has already drawn after the second trick: take the drawn card back
            let at_cut = |e: &BriscolaEnv| {
                let pts = |p: usize| e.players[p].hand[..2].iter().map(|c| c.points).sum::<i32>();
                held([e.players[0].points, e.players[1].points], [pts(0), pts(1)])
            };
            let want = engine_value(&s, &b, &env, &cards, &at_cut);
            let got = s.value();
            assert!((got - want).abs() < 1e-5, "solver {} vs engine {}", got, want);
        }
    }

    /// Deck empty: no hidden cards, so every hand's value must be its minimax margin.
    #[test]
    fn matches_minimax_when_the_deck_is_empty() {
        for seed in 0..10 {
            let (env, cards) = position(20 + seed, 0);
            let b = Belief::uniform(PublicState::from_env(&env));
            let mut s = Solver::new(&b, MARGIN, None);
            s.run(1000);
            let v = s.root_values();
            let (t, all) = (b.table(), (1u64 << b.state.n()) - 1);
            let l = b.state.leader;
            for (h, &m) in t.masks[3].iter().enumerate() {
                let hands = if l == 0 { [m, all & !m] } else { [all & !m, m] };
                let e = deal(&env, &b, &cards, hands, &[]);
                let best = action_values(&e).iter().map(|a| a.1).max().unwrap() as f32;
                let got = v.margin[l][h] * 120.0;
                assert!((got - best).abs() < 1.0, "seed {} hand {}: cfr {} vs minimax {}", seed, h, got, best);
            }
            assert!(s.exploitability(MARGIN) * 120.0 < 0.5);
        }
    }

    /// Hidden cards (trick 17 to the end): exploitability goes to zero, and values are
    /// zero-sum.
    #[test]
    fn exploitability_goes_to_zero_with_hidden_cards() {
        for seed in 0..4 {
            let (env, _) = position(40 + seed, 2);
            let mut b = Belief::uniform(PublicState::from_env(&env));
            random_ranges(&mut b);
            let mut s = Solver::new(&b, MIX, None);
            let mut e = vec![];
            for n in [1, 9, 90, 900] {
                s.run(n);
                e.push(s.exploitability(MIX));
            }
            println!("seed {} exploitability after 1/10/100/1000 iterations: {:?}", seed, e);
            assert!(e.iter().all(|&x| x > -1e-5));
            assert!(e[3] < 2e-3, "{:?}", e);
            assert!(e[3] < e[0] / 10.0 || e[0] < 1e-3, "{:?}", e);
            let v0 = s.value();
            assert!((v0 + s.root_mean(1)).abs() < 1e-5);
        }
    }

    /// Belief before the draw after a random trick from a position with `deck` cards left
    /// (uniform strategies, so every hand stays possible).
    fn pre_draw(seed: u64, deck: usize) -> (BriscolaEnv, Belief) {
        let (env, _) = position(seed, deck);
        let mut b = Belief::uniform(PublicState::from_env(&env));
        random_ranges(&mut b);
        let k = b.state.hand_size();
        let flat = vec![1.0 / k as f32; b.table().len(k) * k];
        let mut cards = bits(b.state.pool());
        let (lead, reply) = (cards.next().unwrap(), cards.next().unwrap());
        (env, b.after_trick(lead, &flat, reply, &flat))
    }

    /// Before the last draw nothing stays hidden afterwards, so each hand's target must be
    /// its exact value: the minimax margin averaged over the other player's range.
    #[test]
    fn cut_targets_are_exact_at_the_last_draw() {
        for seed in 0..3 {
            let (env, pre) = pre_draw(90 + seed, 2);
            assert!(pre.state.deck == 2 && pre.state.draw_pending());
            let mut s = Solver::new(&pre.after_draw(), MARGIN, None);
            s.run(1000);
            let got = s.cut_targets(&pre);
            let cards = pre.state.cards();
            let exact = Exact { env: env.clone(), cards: position(90 + seed, 2).1, memo: Default::default() };
            let k = pre.state.hand_size();
            let len = pre.table().len(k);
            let mut want = vec![0.0; 4 * len];
            let cut = Cut { state: pre.state, cards: &cards, hand_size: k, ranges: [&pre.ranges[0], &pre.ranges[1]] };
            exact.evaluate(&[cut], &mut want);
            let (mut n, mut worst) = (0, 0.0f32);
            for p in 0..2 {
                for h in 0..len {
                    let w = want[(2 * p + 1) * len + h];
                    if got.margin[p][h] != 0.0 || w != 0.0 {
                        worst = worst.max((got.margin[p][h] - w).abs() * 120.0);
                        n += 1;
                    }
                }
            }
            assert!(n >= 20 && worst < 1.0, "{} hands, worst error {} points", n, worst);
        }
    }

    /// With hidden draws, the targets weighted by the joint belief must add up to the game
    /// value the search found.
    #[test]
    fn cut_targets_average_to_the_search_value() {
        for seed in 0..3 {
            let (_, pre) = pre_draw(95 + seed, 8);
            assert!(pre.state.deck == 8 && pre.state.draw_pending());
            let mut s = Solver::new(&pre.after_draw(), MIX, Some((1, &HandPoints)));
            s.run(50);
            let target = s.cut_targets(&pre);
            let t = pre.table();
            let k = pre.state.hand_size();
            for p in 0..2 {
                let mut mass = vec![0.0; t.len(k)];
                t.disjoint_mass(k, &pre.ranges[1 - p], &mut mass);
                let z: f64 = pre.ranges[p].iter().zip(&mass).map(|(r, m)| *r as f64 * *m as f64).sum();
                let avg: f64 = (0..t.len(k))
                    .map(|h| pre.ranges[p][h] as f64 * mass[h] as f64 * MIX.of([target.result[p][h], target.margin[p][h]]) as f64)
                    .sum::<f64>()
                    / z;
                s.up(Up::Evaluate, MIX);
                assert!((avg - s.root_mean(p)).abs() < 1e-4, "player {}: {} vs {}", p, avg, s.root_mean(p));
            }
        }
    }

    /// The sampled iteration is a real strategy (sums to 1 per hand) and different seeds
    /// pick different iterations.
    #[test]
    fn sampled_iteration_is_a_strategy() {
        let (env, _) = position(99, 8);
        let b = Belief::uniform(PublicState::from_env(&env));
        let k = b.state.hand_size();
        let mut seen = std::collections::HashSet::new();
        for seed in 0..8 {
            crate::rng::seed(seed);
            let mut s = Solver::new(&b, MIX, Some((1, &HandPoints)));
            let p = s.run_sampled(30);
            for (h, &m) in b.table().masks[k].iter().enumerate() {
                if m & !b.state.to_local(b.state.pool()) == 0 {
                    let sum: f32 = p.lead[h * k..(h + 1) * k].iter().sum();
                    assert!((sum - 1.0).abs() < 1e-4);
                }
            }
            seen.insert(p.lead.iter().map(|x| (x * 1e6) as i64).sum::<i64>());
            assert_eq!(s.iterations, 30);
        }
        assert!(seen.len() > 1);
    }

    /// Following the average strategy must reach every position as often as the past
    /// strategies did on average (iteration i weighted by i). This is what CFR's guarantee
    /// is about, and it only holds if the average is weighted by reach.
    #[test]
    fn average_strategy_reproduces_the_average_play() {
        let (env, _) = position(50, 2);
        let mut b = Belief::uniform(PublicState::from_env(&env));
        random_ranges(&mut b);
        let mut s = Solver::new(&b, MIX, None);
        let mut want = vec![0.0f64; s.reach.len()];
        let n = 20;
        for i in 1..=n {
            s.load_strategy(false);
            s.down(); // the play of iteration i, which `run` repeats
            want.iter_mut().zip(&s.reach).for_each(|(w, &r)| *w += i as f64 * r as f64);
            s.run(1);
        }
        let z = (n * (n + 1) / 2) as f64;
        for (w, &got) in want.iter().zip(&s.reach) {
            assert!((w / z - got as f64).abs() < 1e-4, "average reach {} vs {}", w / z, got);
        }
    }

    /// The same from trick 16, with a hidden draw inside the search. Millions of nodes, so
    /// run by hand: `cargo test --release -p briscola -- --ignored --nocapture trick_16`.
    #[test]
    #[ignore = "large: about 30 s and 2.5 GB"]
    fn exploitability_goes_to_zero_from_trick_16() {
        let (env, _) = position(80, 4);
        let mut b = Belief::uniform(PublicState::from_env(&env));
        random_ranges(&mut b);
        let mut s = Solver::new(&b, MIX, None);
        println!("{} nodes", s.n_nodes());
        let mut e = vec![];
        for n in [1, 9, 90] {
            s.run(n);
            e.push(s.exploitability(MIX));
            println!("{} iterations: exploitability {:.6}", s.iterations, e.last().unwrap());
        }
        assert!(e[2] < 5e-3, "{:?}", e);
    }

    /// The search goes to the end from trick 17 (deck 2) on, and never consults the network
    /// there; before, it stops after one trick.
    #[test]
    fn horizon_plays_to_the_end_once_the_tree_is_small() {
        struct Never;
        impl CutValue for Never {
            fn evaluate(&self, _: &[Cut<'_>], _: &mut [f32]) {
                panic!("no cut expected");
            }
        }
        for (deck, to_end) in [(6, false), (4, false), (2, true), (0, true)] {
            let (env, _) = position(90, deck);
            let s = PublicState::from_env(&env);
            assert_eq!(horizon(&s, Some(END_DECK), &Never).is_none(), to_end, "deck {deck}");
            assert!(horizon(&s, None, &Never).is_some());
        }
        let (env, _) = position(91, 2);
        let mut s = Solver::new(&Belief::uniform(PublicState::from_env(&env)), MIX, horizon(&PublicState::from_env(&env), Some(END_DECK), &Never));
        s.run(5);
    }

    /// An evaluator whose values are not zero-sum (as a network's never quite are) must not
    /// make the game pay both players.
    struct Biased;
    impl CutValue for Biased {
        fn evaluate(&self, _: &[Cut<'_>], out: &mut [f32]) {
            out.iter_mut().enumerate().for_each(|(i, o)| *o = 0.3 + (i % 7) as f32 / 10.0);
        }
    }

    #[test]
    fn cut_values_are_made_zero_sum() {
        let (env, _) = position(70, 8);
        let mut b = Belief::uniform(PublicState::from_env(&env));
        random_ranges(&mut b);
        let mut s = Solver::new(&b, MIX, Some((1, &Biased)));
        s.run(20);
        let v = s.value();
        assert!((v + s.root_mean(1)).abs() < 1e-5, "{} and {}", v, s.root_mean(1));
    }

    /// Exact values at the cut after trick 17: from there on nothing is hidden once the last
    /// cards are drawn, so each pair of hands is worth its minimax margin.
    struct Exact {
        env: BriscolaEnv,
        cards: Vec<BriscolaCard>,
        memo: std::sync::Mutex<std::collections::HashMap<(u64, [i32; 2], usize, [u64; 2]), f32>>,
    }
    impl Exact {
        /// Player 0's final margin / 120 for canonical hands `hands` before the last draw.
        fn margin(&self, s: &PublicState, hands: [u64; 2]) -> f32 {
            *self.memo.lock().unwrap().entry((s.unplayed, s.points, s.leader, hands)).or_insert_with(|| {
                let face_up = 1u64 << s.face_up.unwrap();
                let hidden = s.unplayed & !(hands[0] | hands[1] | face_up);
                let mut e = self.env.clone();
                for p in 0..2 {
                    let m = hands[p] | if p == s.leader { hidden } else { face_up };
                    e.players[p].hand = bits(m).map(|c| self.cards[c]).collect();
                    e.players[p].points = s.points[p];
                }
                e.dealer.deck.clear();
                e.turn_counter = 18;
                e.set_turn_order(s.leader);
                e.current_player_id = s.leader;
                let best = action_values(&e).iter().map(|a| a.1).max().unwrap() as f32 / 120.0;
                if s.leader == 0 { best } else { -best }
            })
        }
    }
    impl CutValue for Exact {
        fn evaluate(&self, cuts: &[Cut<'_>], out: &mut [f32]) {
            out.fill(0.0);
            let mut at = 0;
            for c in cuts {
                let t = HandTable::get(c.cards.len());
                let (k, len) = (c.hand_size, t.len(c.hand_size));
                let ids = |h: usize| bits(t.masks[k][h]).fold(0u64, |m, x| m | 1 << c.cards[x]);
                let ok = |h: usize| ids(h) & !c.state.pool() == 0;
                for p in 0..2 {
                    for h in (0..len).filter(|&h| ok(h)) {
                        let (mut v, mut z) = (0.0, 0.0);
                        for g in (0..len).filter(|&g| ok(g) && t.masks[k][g] & t.masks[k][h] == 0) {
                            let w = c.ranges[1 - p][g];
                            let hands = if p == 0 { [ids(h), ids(g)] } else { [ids(g), ids(h)] };
                            v += w * self.margin(&c.state, hands) * [1.0, -1.0][p];
                            z += w;
                        }
                        out[at + (2 * p + 1) * len + h] = if z > 0.0 { v / z } else { 0.0 };
                    }
                }
                at += 4 * len;
            }
        }
    }

    /// A one-trick search with exact values at the cut finds the same game value as the
    /// search to the end: stopping before the draw loses nothing.
    #[test]
    fn one_trick_search_with_exact_cut_values_matches_the_full_solution() {
        for seed in 0..3 {
            let (env, cards) = position(60 + seed, 2);
            let mut b = Belief::uniform(PublicState::from_env(&env));
            random_ranges(&mut b);
            let exact = Exact { env, cards, memo: Default::default() };
            let mut cut = Solver::new(&b, MARGIN, Some((1, &exact)));
            let mut full = Solver::new(&b, MARGIN, None);
            cut.run(1000);
            full.run(1000);
            let (a, f) = (cut.value() * 120.0, full.value() * 120.0);
            assert!((a - f).abs() < 0.2, "cut {} vs full {} points", a, f);
        }
    }
}
