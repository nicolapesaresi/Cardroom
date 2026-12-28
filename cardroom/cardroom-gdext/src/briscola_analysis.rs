use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use briscola::agents::analysis::{Analyzer, Decision, SeatView, TrickView, Value};
use briscola::env::record::{DECK_SIZE, PlayRecord, card_code};
use briscola::nn::pbs::PbsNet;
use godot::prelude::*;

use crate::briscola_game::BriscolaEnvNode;

struct Job {
    id: i64,
    record: PlayRecord,
    rebel_seat: Option<usize>,
}

type Found = Result<Vec<(usize, Decision)>, String>;

/// ReBeL's analysis of a game (`briscola::agents::analysis`), searched trick by trick on a
/// background thread: `request` a game, then collect finished decisions with `poll`. Searches
/// are kept, so asking again after one more play, or for another line, only adds what is new.
#[derive(GodotClass)]
#[class(base=Node)]
pub struct AnalyzerNode {
    jobs: Option<Sender<Job>>,
    results: Option<Receiver<(i64, Found)>>,
    last: i64,
    base: Base<Node>,
}

#[godot_api]
impl INode for AnalyzerNode {
    fn init(base: Base<Node>) -> Self {
        Self { jobs: None, results: None, last: 0, base }
    }
}

#[godot_api]
impl AnalyzerNode {
    /// Loads the value network; returns "" or the error.
    #[func]
    fn configure(&mut self, model: GString, iterations: i64, margin_weight: f64, threads: i64) -> GString {
        let net = match PbsNet::load(&model.to_string(), threads.max(1) as usize) {
            Ok(net) => net,
            Err(e) => return GString::from(e.as_str()),
        };
        let mut analyzer = Analyzer::new(Arc::new(net), iterations.max(1) as usize, margin_weight as f32);
        let (jobs, inbox) = channel();
        let (outbox, results) = channel();
        std::thread::spawn(move || work(&mut analyzer, &inbox, &outbox));
        self.jobs = Some(jobs);
        self.results = Some(results);
        GString::new()
    }

    #[func]
    fn is_ready(&self) -> bool {
        self.jobs.is_some()
    }

    /// Analyses the game of `env` up to its current position, replacing any earlier request.
    /// `rebel_seat`: the seat ReBeL itself played, with this network and iterations, else -1.
    #[func]
    fn request(&mut self, env: Gd<BriscolaEnvNode>, rebel_seat: i64) {
        self.last += 1;
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send(Job { id: self.last, record: env.bind().record.clone(), rebel_seat: usize::try_from(rebel_seat).ok() });
        }
    }

    /// Decisions finished since the last call, in order, for the last request only:
    /// `{ply, actor, cards: [{code, result, margin, frequency}], seats: [{result, margin,
    /// holds: {code: p}, hands: [{cards, p}]}], replies: {code: [[code, p]]}}`. `result` is a
    /// score in 0–100 (win 100, draw 50), from the seat's view. `{error}` if it failed.
    #[func]
    fn poll(&mut self) -> VarArray {
        let mut out = VarArray::new();
        let Some(results) = &self.results else { return out };
        for (_, found) in results.try_iter().filter(|(id, _)| *id == self.last) {
            match found {
                Ok(list) => list.iter().for_each(|(ply, d)| out.push(&decision_dict(*ply, d).to_variant())),
                Err(e) => {
                    let mut d = VarDictionary::new();
                    d.set("error", &GString::from(e.as_str()).to_variant());
                    out.push(&d.to_variant());
                }
            }
        }
        out
    }
}

/// Serves jobs until the node, and with it the sending end of `inbox`, is gone. A newer job
/// stops the one being worked on after its current trick.
fn work(analyzer: &mut Analyzer, inbox: &Receiver<Job>, outbox: &Sender<(i64, Found)>) {
    let mut next = inbox.recv().ok();
    while let Some(job) = next.take() {
        analyzer.set_rebel_seat(job.rebel_seat);
        for t in 0..=job.record.plays.len() / 2 {
            next = inbox.try_iter().last();
            if next.is_some() || 2 * t >= DECK_SIZE {
                break;
            }
            let found = analyzer.trick(&job.record, t).map(|v| decisions(&v, t, &job.record));
            let failed = found.is_err();
            if outbox.send((job.id, found)).is_err() {
                return;
            }
            if failed {
                break;
            }
        }
        if next.is_none() {
            next = inbox.recv().ok();
        }
    }
}

/// The decisions of trick `t` met in the game: the lead, and the reply once a card was led.
fn decisions(view: &TrickView, t: usize, record: &PlayRecord) -> Vec<(usize, Decision)> {
    let mut out = vec![(2 * t, view.lead.clone())];
    if let Some(lead) = record.plays.get(2 * t) {
        out.extend(view.replies.iter().find(|r| r.0 == *lead).map(|r| (2 * t + 1, r.1.clone())));
    }
    out
}

fn code(id: u8) -> Variant {
    GString::from(card_code(id).as_str()).to_variant()
}

fn set_value(d: &mut VarDictionary, v: Value) {
    d.set("result", &(50.0 + 50.0 * v.result as f64).to_variant());
    d.set("margin", &(v.margin as f64).to_variant());
}

fn decision_dict(ply: usize, d: &Decision) -> VarDictionary {
    let mut cards = VarArray::new();
    for c in &d.cards {
        let mut e = VarDictionary::new();
        e.set("code", &code(c.card));
        set_value(&mut e, c.value);
        e.set("frequency", &(c.frequency as f64).to_variant());
        cards.push(&e.to_variant());
    }
    let mut seats = VarArray::new();
    for s in &d.seats {
        seats.push(&seat_dict(s).to_variant());
    }
    let mut replies = VarDictionary::new();
    for (lead, list) in &d.replies {
        let mut expected = VarArray::new();
        for (c, p) in list {
            let mut pair = VarArray::new();
            pair.push(&code(*c));
            pair.push(&(*p as f64).to_variant());
            expected.push(&pair.to_variant());
        }
        replies.set(&code(*lead), &expected.to_variant());
    }
    let mut out = VarDictionary::new();
    out.set("ply", &(ply as i64).to_variant());
    out.set("actor", &(d.actor as i64).to_variant());
    out.set("cards", &cards.to_variant());
    out.set("seats", &seats.to_variant());
    out.set("replies", &replies.to_variant());
    out
}

fn seat_dict(s: &SeatView) -> VarDictionary {
    let mut out = VarDictionary::new();
    set_value(&mut out, s.value);
    let mut holds = VarDictionary::new();
    for (c, p) in &s.holds {
        holds.set(&code(*c), &(*p as f64).to_variant());
    }
    out.set("holds", &holds.to_variant());
    let mut hands = VarArray::new();
    for (cards, p) in &s.hands {
        let mut e = VarDictionary::new();
        let mut list = VarArray::new();
        cards.iter().for_each(|c| list.push(&code(*c)));
        e.set("cards", &list.to_variant());
        e.set("p", &(*p as f64).to_variant());
        hands.push(&e.to_variant());
    }
    out.set("hands", &hands.to_variant());
    out
}
