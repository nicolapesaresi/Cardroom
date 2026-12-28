use godot::prelude::*;
use briscola::env::env::{BriscolaEnv, BriscolaResult};
use briscola::env::player::{BriscolaAction, BriscolaPlayer};
use briscola::env::cards::BriscolaCard;
use briscola::env::encoding::canonical_id;
use briscola::utils::az_games::paired_deck;
use briscola::env::record::{DrawRule, PlayRecord, card_code, card_id};

/// Runs a game and keeps its record, so it can be saved and any earlier state looked up.
#[derive(GodotClass)]
#[class(base=Node)]
pub struct BriscolaEnvNode {
    pub inner: BriscolaEnv,
    pub record: PlayRecord,
    base: Base<Node>,
}

#[godot_api]
impl INode for BriscolaEnvNode {
    fn init(base: Base<Node>) -> Self {
        let (record, inner) = new_game();
        Self { inner, record, base }
    }
}

fn new_game() -> (PlayRecord, BriscolaEnv) {
    let record = PlayRecord::shuffled();
    let env = record.env_at(0).expect("a shuffled deck is a legal game");
    (record, env)
}

#[godot_api]
impl BriscolaEnvNode {
    /// Starts a new game: shuffled deck, random first player.
    #[func]
    fn reset(&mut self) {
        (self.record, self.inner) = new_game();
    }

    /// Plays the card in hand slot `action_idx`; false (and nothing happens) if it can't.
    #[func]
    fn step(&mut self, action_idx: i32) -> bool {
        let hand = &self.inner.players[self.inner.current_player_id].hand;
        let Some(card) = usize::try_from(action_idx).ok().and_then(|i| hand.get(i)) else { return false };
        if self.inner.done {
            return false;
        }
        self.record.plays.push(card.id());
        let action = BriscolaAction::from_idx(action_idx as usize);
        match self.record.draws {
            DrawRule::Winner => self.inner.step(action),
            DrawRule::Seat => self.inner.step_with_seat_draws(action),
        }
        true
    }

    #[func]
    fn done(&self) -> bool {
        self.inner.done
    }

    /// The game so far as plain data: `starter`, `draws` ("winner" or "seat"), `deck` (as
    /// shuffled: dealt from the end, face-up trump first) and `plays`, cards as `ori_1`.
    #[func]
    fn get_record(&self) -> VarDictionary {
        let codes = |ids: &[u8]| ids.iter().map(|&id| card_code(id).to_variant()).collect::<VarArray>();
        let mut d = VarDictionary::new();
        d.set("starter", &(self.record.starter as i64).to_variant());
        d.set("draws", &GString::from(if self.record.draws == DrawRule::Seat { "seat" } else { "winner" }).to_variant());
        d.set("deck", &codes(&self.record.deck).to_variant());
        d.set("plays", &codes(&self.record.plays).to_variant());
        d
    }

    /// Loads a game from `get_record` data (also after a trip through JSON) and moves to its
    /// last play. Returns "" or what is wrong with it; on error the current game is kept.
    #[func]
    fn load_record(&mut self, data: VarDictionary) -> GString {
        let loaded = parse_record(&data).and_then(|r| r.env_at(r.plays.len()).map(|env| (r, env)));
        match loaded {
            Ok((record, env)) => {
                (self.record, self.inner) = (record, env);
                GString::new()
            }
            Err(e) => GString::from(e.as_str()),
        }
    }

    /// Loads a game recorded by a ladder match (cardroom-python `eval/ladder.py`): card ids
    /// with trump as the first suit, seat 0 leading. Matches played before decks were kept
    /// (`deck` empty) have it rebuilt from the match's seed and the number of the deal.
    /// Returns "" or what is wrong with it; on error the current game is kept.
    #[func]
    fn load_ladder(&mut self, seed: i64, deal: i64, deck: PackedByteArray, plays: PackedByteArray) -> GString {
        let mut deck = deck.to_vec();
        if deck.is_empty() {
            let cards = paired_deck(seed as u64, deal as u32);
            deck = cards.iter().map(|c| canonical_id(c, cards[0].suit)).collect();
        }
        let record = PlayRecord { deck, starter: 0, plays: plays.to_vec(), draws: DrawRule::Seat };
        match record.env_at(record.plays.len()) {
            Ok(env) => {
                (self.record, self.inner) = (record, env);
                GString::new()
            }
            Err(e) => GString::from(e.as_str()),
        }
    }

    /// Cards played so far.
    #[func]
    fn plies(&self) -> i64 {
        self.record.plays.len() as i64
    }

    /// `get_state` as it was after the first `ply` plays (empty if there is no such play).
    #[func]
    fn state_at(&self, ply: i64) -> VarDictionary {
        let env = usize::try_from(ply).ok().and_then(|p| self.record.env_at(p).ok());
        env.map_or_else(VarDictionary::new, |env| state_dict(&env))
    }

    /// Full env state as a Dictionary — everything the UI needs to render the table.
    #[func]
    fn get_state(&self) -> VarDictionary {
        state_dict(&self.inner)
    }
}

fn parse_record(data: &VarDictionary) -> Result<PlayRecord, String> {
    let get = |key: &str| data.get(key).ok_or(format!("'{key}' is missing"));
    let cards = |key: &str| -> Result<Vec<u8>, String> {
        let list = get(key)?.try_to::<VarArray>().map_err(|_| format!("'{key}' is not a list"))?;
        list.iter_shared()
            .map(|v| {
                let code = v.try_to::<GString>().map_err(|_| format!("'{key}' has something that is not a card"))?;
                card_id(&code.to_string()).ok_or(format!("unknown card '{code}'"))
            })
            .collect()
    };
    // JSON numbers come back as floats
    let starter = get("starter")?;
    let starter = starter.try_to::<i64>().or_else(|_| starter.try_to::<f64>().map(|x| x as i64)).map_err(|_| "bad 'starter'")?;
    let draws = match get("draws")?.stringify().to_string().as_str() {
        "winner" => DrawRule::Winner,
        "seat" => DrawRule::Seat,
        other => return Err(format!("unknown draw rule '{other}'")),
    };
    Ok(PlayRecord {
        deck: cards("deck")?,
        starter: usize::try_from(starter).map_err(|_| "bad 'starter'")?,
        plays: cards("plays")?,
        draws,
    })
}

fn state_dict(env: &BriscolaEnv) -> VarDictionary {
    let mut d = VarDictionary::new();

    let v = (env.current_player_id as i64).to_variant();
    d.set("current_player_idx", &v);

    let v = (env.turn_counter as i64).to_variant();
    d.set("turn_counter", &v);

    // the face-up trump, known for the whole game (under the deck while `deck_size` > 0)
    let v = card_to_dict(&env.dealer.briscola_spy).to_variant();
    d.set("trump_card", &v);

    let v = (env.dealer.deck.len() as i64).to_variant();
    d.set("deck_size", &v);

    let mut deck = VarArray::new();
    for card in &env.dealer.deck {
        let cv = card_to_dict(card).to_variant();
        deck.push(&cv);
    }
    d.set("deck", &deck);

    let mut turn_order = PackedInt32Array::new();
    for &id in &env.turn_order {
        turn_order.push(id as i32);
    }
    let v = turn_order.to_variant();
    d.set("turn_order", &v);

    let mut legal_actions = PackedInt32Array::new();
    for action in env.get_legal_actions() {
        legal_actions.push(action.idx() as i32);
    }
    let v = legal_actions.to_variant();
    d.set("legal_actions", &v);

    let mut cards_on_table = VarArray::new();
    for (i, card) in env.cards_on_table.iter().enumerate() {
        let mut entry = VarDictionary::new();
        let sv = (env.turn_order[i] as i64).to_variant();
        entry.set("seat", &sv);
        let cv = card_to_dict(card).to_variant();
        entry.set("card", &cv);
        let ev = entry.to_variant();
        cards_on_table.push(&ev);
    }
    let v = cards_on_table.to_variant();
    d.set("cards_on_table", &v);

    let mut turn_history = PackedInt32Array::new();
    for &id in &env.turn_history {
        turn_history.push(id as i32);
    }
    let v = turn_history.to_variant();
    d.set("turn_history", &v);

    let mut played_cards_history = VarArray::new();
    for card in &env.played_cards_history {
        let cv = card_to_dict(card).to_variant();
        played_cards_history.push(&cv);
    }
    let v = played_cards_history.to_variant();
    d.set("played_cards_history", &v);

    let mut players = VarArray::new();
    for player in &env.players {
        let pv = player_to_dict(player).to_variant();
        players.push(&pv);
    }
    let v = players.to_variant();
    d.set("players", &v);

    let v = env.done.to_variant();
    d.set("done", &v);

    let v = GString::from(result_to_str(env.result)).to_variant();
    d.set("result", &v);

    d
}

fn card_to_dict(card: &BriscolaCard) -> VarDictionary {
    let suit_lower = card.suit.name().to_lowercase();
    let mut d = VarDictionary::new();

    let v = GString::from(&suit_lower).to_variant();
    d.set("suit", &v);

    let v = GString::from(card_code(card.id()).as_str()).to_variant();
    d.set("code", &v);

    let v = GString::from(card.face.name()).to_variant();
    d.set("face", &v);

    let v = (card.face.number() as i64).to_variant();
    d.set("number", &v);

    let v = (card.points as i64).to_variant();
    d.set("points", &v);

    let v = (card.rank as i64).to_variant();
    d.set("rank", &v);

    let v = card.is_briscola.to_variant();
    d.set("is_briscola", &v);

    d
}

fn player_to_dict(player: &BriscolaPlayer) -> VarDictionary {
    let mut d = VarDictionary::new();

    let v = GString::from(player.name.as_str()).to_variant();
    d.set("name", &v);

    let v = (player.points as i64).to_variant();
    d.set("points", &v);

    let v = (player.taken_cards.len() as i64).to_variant();
    d.set("taken_count", &v);

    let mut hand = VarArray::new();
    for card in &player.hand {
        let cv = card_to_dict(card).to_variant();
        hand.push(&cv);
    }
    let v = hand.to_variant();
    d.set("hand", &v);

    d
}

fn result_to_str(result: BriscolaResult) -> &'static str {
    match result {
        BriscolaResult::P0Win => "p0_win",
        BriscolaResult::P1Win => "p1_win",
        BriscolaResult::Draw => "draw",
        BriscolaResult::InProgress => "in_progress",
    }
}
