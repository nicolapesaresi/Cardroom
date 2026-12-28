extends Control
## Play mode: you (seat 0) against one agent (seat 1), with the lab beside the table; or two
## agents to watch, played on by itself or card by card. Runs the turns and saves the game; the
## table does the drawing.
##
## The lab can show an earlier position or a saved game meanwhile. The current game then waits
## (an agent finishes thinking, but its card is not played) until you are back.
##
## Clicking a card at an earlier position starts a what-if: a copy of the game, with the same
## deck, that goes on from there with the players chosen in the lab. There is one at a time
## and it is not saved.

const MIN_THINK := 0.6  # an agent's move takes at least this long, so you can follow it
const LAB_WIDTH := 400.0
const BAR_WIDTH := 16.0
const ANALYSIS_THREADS := 4

signal finished(saved_path: String)
signal _go_on  # an agent's card that was held back may be played now
signal _card_chosen(slot: int)  # by you, in the current game

var env := BriscolaEnvNode.new()

var _agents: Array[SpecAgentNode] = [SpecAgentNode.new(), SpecAgentNode.new()]  # by seat
var _agent_specs := ["", ""]  # what they were built from: rebuilt only when it changes
var _paused := false  # a match being watched
var _steps := 0  # cards it may still play while paused
var _game := 0  # number of the current game; a loop of an older one stops
var _your_turn := false
var _thinking := false
var _ended := false  # the end panel belongs on the table
## The current game: {title, names, players ([{agent, settings}] as saved), flags, path ("" until
## saved)}.
var _current := {}

var _saved_env := BriscolaEnvNode.new()
## The saved or ladder game in the lab ({} if none): as above, `id`, and `data`: its file's
## (to be written if a ladder game, which has no `path`, is flagged).
var _saved := {}
var _live_reveal := [false, false]  # hand and deck shown in the current game, while in another
var _ply := -1  # position shown in the lab; -1 follows the game's last one

var _what_if_env := BriscolaEnvNode.new()
## The what-if ({} if none): title, names, players, flags as for a game; `id`; `from`: its first
## play of its own; `seats`: agent of each ("": by hand); `before`: scores by view of the
## game it left, `real` its points if it is over; `back`: the position to return to, with
## `reveal`: whether the opponent's hand was shown; `note`: what to tell in the lab.
var _what_if := {}
var _what_ifs := 0  # changes of line so far: a number for each
var _run := 0  # the what-if's loop stops when this changes
var _moving := false  # a card of the what-if is on its way
var _searching := false  # an agent is choosing the what-if's next card
var _what_if_agents := {}  # spec -> SpecAgentNode

var _analyzer := AnalyzerNode.new()
var _asked := []  # the game and number of plays being analysed
var _analysis_failed := false
var _decisions := {}  # ply -> its analysis, for the game in the lab
var _seat := 0  # whose view the eval shows

@onready var table: BriscolaTable = $Table
@onready var lab: LabPanel = $Lab
@onready var settings: PanelContainer = $Table/Settings
@onready var cards_panel: PanelContainer = $Table/CardsPanel
@onready var end_panel: PanelContainer = $Table/EndPanel


func _ready() -> void:
	add_child(env)
	add_child(_saved_env)
	add_child(_what_if_env)
	table.card_clicked.connect(_on_card)
	_agents.map(add_child)
	add_child(_analyzer)
	%Cog.pressed.connect(func():
		cards_panel.hide()
		settings.visible = not settings.visible)
	%CardsButton.pressed.connect(func():
		settings.hide()
		cards_panel.visible = not cards_panel.visible)
	cards_panel.changed.connect(_apply_settings)
	%LabButton.pressed.connect(func(): open_lab(not lab.visible))
	settings.changed.connect(_apply_settings)
	settings.new_game_requested.connect(new_game)
	%Rematch.pressed.connect(new_game)
	%Review.pressed.connect(func():
		lab.show_opponent = true  # nothing left to hide
		open_lab(true)
		show_ply(0))
	lab.step_asked.connect(show_ply)
	lab.live_asked.connect(func(): go_live() if _what_if.is_empty() else end_what_if())
	lab.player_changed.connect(set_player)
	lab.reveal_changed.connect(_show_position)
	lab.analysis_toggled.connect(_toggle_analysis)
	%Graph.step_asked.connect(func(ply): show_ply(mini(ply, _shown_env().plies())))
	%ViewYou.pressed.connect(_view_from.bind(0))
	%ViewThem.pressed.connect(_view_from.bind(1))
	lab.ladder_asked.connect(open_ladder)
	lab.next_asked.connect(step_match)
	%Pause.pressed.connect(func(): pause(not _paused))
	%Step.pressed.connect(step_match)
	lab.flag_changed.connect(_flag)
	lab.open_asked.connect(open_saved)
	lab.deleted.connect(_on_deleted)
	new_game()


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST and lab:
		lab.commit_note()


func new_game() -> void:
	lab.commit_note()
	_game += 1
	_your_turn = false
	_thinking = false
	_ended = false
	_drop_what_if()
	_saved = {}
	_ply = -1
	_paused = false
	_steps = 0
	var players := []
	for agent in [GameConfig.bottom, GameConfig.opponent]:
		players.append({"agent": agent, "settings": GameConfig.agent_settings(agent)} if agent else {"agent": GameStore.HUMAN})
	_current = {"title": "Current game", "names": GameStore.names(players), "players": players, "flags": [], "path": ""}
	lab.show_opponent = _watching(_current)  # never start your game with the cards on show
	lab.show_deck = false
	_seat = 0
	lab.show_position_page()
	env.reset()
	_apply_settings()
	_go_on.emit()
	_show_position(false)
	for seat in 2:
		var error := _load_agent(seat)
		if error != "":
			table.show_state(env.get_state())
			_show_end("%s can't play" % players[seat]["agent"], "%s\n\nPick another agent with the cog." % error)
			return
	_run_game(_game)


## Readies the agent of a seat of the current game; "" or what is wrong.
func _load_agent(seat: int) -> String:
	var agent: String = _current["players"][seat]["agent"]
	if agent == GameStore.HUMAN or GameConfig.agent_spec(agent) == _agent_specs[seat]:
		return ""
	var error: String = _agents[seat].configure(GameConfig.agent_spec(agent))
	_agent_specs[seat] = GameConfig.agent_spec(agent) if error == "" else ""
	return error


## Whether a game has no human player: nothing is hidden then.
func _watching(game: Dictionary) -> bool:
	return game["names"][0] != Words.YOU


func _apply_settings() -> void:
	table.speed = GameConfig.SPEEDS[GameConfig.speed]
	table.show_points = GameConfig.show_points
	table.show_remaining = GameConfig.show_remaining
	table.show_last_trick = GameConfig.show_last_trick
	var other_cards := CardStyle.current != GameConfig.cards
	CardStyle.current = GameConfig.cards
	table.refresh()
	if other_cards and lab.visible:
		_refresh_lab()


# --- the current game ---

func _run_game(game: int) -> void:
	await table.deal(env.get_state())
	while game == _game and not env.done():
		var slot: int
		var seat: int = env.get_state()["current_player_idx"]
		if _current["players"][seat]["agent"] == GameStore.HUMAN:
			_your_turn = true
			_update_table()
			slot = await _card_chosen
			if game == _game:
				_your_turn = false
		else:
			slot = await _agent_move(game, seat)
			while game == _game and not (is_live() and (not _paused or _steps > 0)):
				await _go_on
		if game != _game:
			return
		if slot < 0 or not env.step(slot):
			_show_end("%s stopped playing" % _current["names"][seat], "The agent crashed; the log has the details. This game is not saved.")
			return
		_steps = maxi(_steps - 1, 0)
		await table.animate_play(env.get_state())
		if game == _game:
			_show_position(false)
	if game != _game:
		return
	lab.commit_note()
	_current["path"] = GameStore.save_game(env, _current["players"], _current["flags"])
	var state := env.get_state()
	var winner: int = {"p0_win": 0, "p1_win": 1, "draw": -1}[state["result"]]
	var title := "Draw" if winner < 0 else Words.start(Words.does(_current["names"][winner], "win"))
	var text := "%d – %d" % [state["players"][0]["points"], state["players"][1]["points"]]
	_show_end(title, text if _current["path"] != "" else text + "\n\nThis game could not be saved.")
	finished.emit(_current["path"])


## The agent's move, searched on a background thread so the window keeps responding.
func _agent_move(game: int, seat: int) -> int:
	_agents[seat].start_action(env)
	_thinking = true
	_update_table()
	var slot := await _wait_for_move(_agents[seat].poll_action, func(): return game == _game)
	if game == _game:
		_thinking = false
		_update_table()
	return slot


## Holds a match being watched, or lets it go on.
func pause(on: bool) -> void:
	_paused = on
	_steps = 0
	_show_position(false)
	_go_on.emit()


## Plays one more card of the match being watched, which is held from then on.
func step_match() -> void:
	if not _can_step():
		return
	_paused = true
	_steps = 1
	_show_position(false)
	_go_on.emit()


func _can_step() -> bool:
	return is_live() and _watching(_current) and not env.done() and not _ended


func _unhandled_key_input(event: InputEvent) -> void:
	if not (event.is_pressed() and _can_step()):
		return
	if event.keycode == KEY_SPACE and not event.is_echo():
		pause(not _paused)
	elif event.keycode == KEY_RIGHT:  # with the lab open it gets the key first
		step_match()
	else:
		return
	get_viewport().set_input_as_handled()


## Asks `poll` for a move until it is there (-1: not yet), at least MIN_THINK, or until it is no
## longer `wanted`.
func _wait_for_move(poll: Callable, wanted: Callable) -> int:
	var start := Time.get_ticks_msec()
	var slot := -1
	while slot == -1:
		await get_tree().process_frame
		if not wanted.call():
			return -1
		slot = poll.call()
	var left := MIN_THINK / table.speed - (Time.get_ticks_msec() - start) / 1000.0
	if left > 0.0:
		await get_tree().create_timer(left).timeout
	return slot


func _show_end(title: String, text: String) -> void:
	%EndTitle.text = title
	%EndText.text = text
	%Review.visible = env.done()
	_ended = true
	_update_table()
	end_panel.reset_size()


# --- what is on the table: the current game, an earlier position or a saved game ---

func is_live() -> bool:
	return _ply < 0 and _what_if.is_empty()


func open_lab(open: bool) -> void:
	lab.commit_note()
	lab.visible = open
	table.offset_right = -LAB_WIDTH - BAR_WIDTH if open else 0.0
	if not open and not is_live():
		go_live()
	else:
		_show_position()


## Shows the position before play `ply` of the game in the lab.
func show_ply(ply: int) -> void:
	if _what_if:
		_stop_what_if()
		_ply = -1 if ply == _what_if_env.plies() else ply
		_show_position()
		if _ply < 0:
			_run_what_if()  # looking back made it wait
		return
	if _saved.is_empty() and ply == env.plies():
		go_live()
		return
	_ply = ply
	_show_position()


func go_live() -> void:
	_drop_what_if()
	_leave_saved()
	_ply = -1
	lab.show_position_page()
	_show_position()
	_go_on.emit()


## Back to the current game's own cards on show, not those of the game looked at meanwhile.
func _leave_saved() -> void:
	if _saved:
		lab.show_opponent = _live_reveal[0]
		lab.show_deck = _live_reveal[1]
	_saved = {}


func open_saved(path: String) -> void:
	if path == _current["path"]:  # the game just played: no second copy of its flags
		_drop_what_if()
		_leave_saved()
		lab.show_opponent = true
		lab.show_position_page()
		show_ply(0)
	else:
		_open(GameStore.load_game(path), path, path)


## Opens game `i` of a ladder match, or your copy of it if you flagged it before.
func open_ladder(m: Dictionary, i: int) -> void:
	var path := LadderStore.copy_path(m, i)
	if FileAccess.file_exists(path):
		open_saved(path)
	else:
		_open(LadderStore.open(m, i), "%s %d" % [m["file"], i], "", path)


func _open(data: Dictionary, id: String, path: String, copy := "") -> void:
	var error: String = "can't be read" if data.is_empty() else _saved_env.load_record(data)
	if error != "":
		push_error("%s: %s" % [id, error])
		return
	_drop_what_if()
	if _saved.is_empty():
		_live_reveal = [lab.show_opponent, lab.show_deck]
	var names := GameStore.names(data["players"])
	_saved = {"id": id, "path": path, "copy": copy, "data": data, "names": names, "players": data["players"], "flags": data["flags"],
		"title": LabPanel.game_title(data) if names[0] == Words.YOU else "%s – %s" % names}
	lab.show_opponent = true
	lab.show_position_page()
	show_ply(0)


## Brings table and lab in line with what should be shown. `move_table` false: only the lab
## and the labels (the table is about to be animated).
func _show_position(move_table := true) -> void:
	var shown := _shown()
	var from := _shown_env()
	var end := from.state_at(from.plies())
	var ply := _shown_ply()
	var state := end if _ply < 0 else from.state_at(ply)
	table.names = shown["names"]
	table.reveal = [true, lab.visible and lab.show_opponent or _watching(shown)]
	if move_table:
		var next: Array = end["played_cards_history"]
		table.glide_to(state, next[ply]["code"] if ply < next.size() else "")
	if not lab.show_opponent:
		_seat = 0
	_analyse(from)
	if lab.visible:
		var game := {"title": shown["title"], "names": shown["names"], "flags": shown["flags"], "live": is_live(),
			"watching": _watching(shown), "can_step": _can_step(), "ladder": _saved.get("copy", "") != "",
			"decisions": _shown_decisions(), "seat": _seat, "what_if": _what_if}
		lab.show_position(game, end, state, ply)
	_show_eval(end, ply)
	_update_table()


## The game in the lab: the what-if, a saved game or the current one.
func _shown() -> Dictionary:
	if _what_if:
		return _what_if
	return _current if _saved.is_empty() else _saved


func _shown_env() -> BriscolaEnvNode:
	if _what_if:
		return _what_if_env
	return env if _saved.is_empty() else _saved_env


func _shown_ply() -> int:
	return _shown_env().plies() if _ply < 0 else _ply


# --- what-if ---

func _on_card(slot: int) -> void:
	if is_live():
		_card_chosen.emit(slot)
	else:
		_play_what_if(slot)


## Plays a card at the position shown: the next one of the what-if, or the start of another
## line. What followed there before is dropped.
func _play_what_if(slot: int) -> void:
	_stop_what_if()
	var ply := _shown_ply()
	var from := _shown_env()
	var record := from.get_record()
	var next: bool = not _what_if.is_empty() and ply == from.plies()
	if not next:
		if _what_if.is_empty():
			lab.commit_note()
			var shown := _shown()
			var end := from.state_at(from.plies())
			_what_if = {"names": shown["names"], "players": shown["players"], "reveal": lab.show_opponent, "flags": [], "path": "", "note": "",
				"real": end["players"].map(func(p): return p["points"]) if end["done"] else [],
				"seats": shown["players"].map(GameConfig.agent_like), "back": ply, "from": ply,
				"before": [_scores(_decisions, end, 0), _scores(_decisions, end, 1)] if GameConfig.analysis else [{}, {}]}
		_what_if["from"] = mini(_what_if["from"], ply)
		_what_if["title"] = "What if, from trick %d" % (_what_if["from"] / 2 + 1)
		_what_ifs += 1
		_what_if["id"] = _what_ifs
		record["plays"] = record["plays"].slice(0, ply)
		var error: String = _what_if_env.load_record(record)
		assert(error == "", error)
		for k in _decisions.keys():
			if k > ply:
				_decisions.erase(k)  # the rest still holds
		_asked = [_game_id(), -1] if _asked else []
	_ply = -1
	_run_what_if(slot)


## Lets the what-if go on, first with the card `slot` if given, until a card is needed by hand.
func _run_what_if(slot := -1) -> void:
	_stop_what_if()
	var run := _run
	while true:
		if slot >= 0:
			if not _what_if_env.step(slot):
				push_error("What-if: card %d can't be played" % slot)
				return
			_moving = true
			_show_position(false)
			await table.animate_play(_what_if_env.get_state())
			if run != _run:
				return
			_moving = false
			_update_table()
		var state := _what_if_env.get_state()
		var seat: int = state["current_player_idx"]
		var agent: String = _what_if["seats"][seat]
		if state["done"] or agent == "":
			_update_table()
			return
		_searching = true
		_update_table()
		slot = await _what_if_move(agent, run)
		if run != _run:
			return
		_searching = false
		if slot < 0:
			_what_if["seats"][seat] = ""  # its cards are played by hand instead
			if _what_if["note"] == "":
				_what_if["note"] = "%s stopped playing; the log has the details." % agent
			_show_position(false)
			return


## The card `agent` plays next in the what-if; -2 if it can't.
func _what_if_move(agent: String, run: int) -> int:
	var wanted := func(): return run == _run
	if agent == GameConfig.DONATELLO:
		return await _wait_for_move(_donatello_move, wanted)
	var spec := GameConfig.agent_spec(agent)
	if not _what_if_agents.has(spec):
		var node := SpecAgentNode.new()
		var error: String = node.configure(spec)
		if error != "":
			node.free()
			_what_if["note"] = "%s can't play: %s" % [agent, error]
			return -2
		add_child(node)
		_what_if_agents[spec] = node
	_what_if_agents[spec].start_action(_what_if_env)
	return await _wait_for_move(_what_if_agents[spec].poll_action, wanted)


## Donatello's card, drawn from the analysis: the same search as its own, which it could not
## do as fast here, having to go through the game from the first trick.
func _donatello_move() -> int:
	if _analysis_failed:
		_what_if["note"] = "Donatello can't play; the log has the details."
		return -2
	var ply := _what_if_env.plies()
	if not _decisions.has(ply):
		return -1
	var cards: Array = _decisions[ply]["cards"]
	var code: String = cards[RandomNumberGenerator.new().rand_weighted(cards.map(func(c): return c["frequency"]))]["code"]
	var state := _what_if_env.get_state()
	return state["players"][state["current_player_idx"]]["hand"].map(func(c): return c["code"]).find(code)


## Who plays a seat of the what-if from now on ("": by hand).
func set_player(seat: int, agent: String) -> void:
	_stop_what_if()
	_what_if["seats"][seat] = agent
	_what_if["note"] = ""
	if seat == 1 and agent == "":
		lab.show_opponent = true  # to play its cards you must see them
	_show_position()
	if _ply < 0:
		_run_what_if()


## Back to the game the what-if started from.
func end_what_if() -> void:
	var ply: int = _what_if["back"]
	_drop_what_if()
	show_ply(ply)


func _stop_what_if() -> void:
	_run += 1
	_moving = false
	_searching = false


func _drop_what_if() -> void:
	_stop_what_if()
	if _what_if and _saved.is_empty():
		lab.show_opponent = _what_if["reveal"]
	_what_if = {}


# --- Donatello's analysis of the game in the lab ---

func _view_from(seat: int) -> void:
	_seat = seat
	_show_position(false)


func _toggle_analysis(on: bool) -> void:
	GameConfig.analysis = on
	GameConfig.save_settings()
	_show_position(false)


## Asks for what is missing of the analysis of `from`; the results come in `_process`.
func _analyse(from: BriscolaEnvNode) -> void:
	var needed: bool = GameConfig.analysis or not _what_if.is_empty() and GameConfig.DONATELLO in _what_if["seats"]
	if not (lab.visible and needed):
		_asked = []
		_decisions = {}
		return
	var game := _game_id()
	if _asked == [game, from.plies()]:
		return
	if not _analyzer.is_ready():
		var error: String = _analyzer.configure(GameConfig.analysis_model(), GameConfig.REBEL_ITERATIONS, 0.5, ANALYSIS_THREADS)
		if error != "":
			_asked = [game, from.plies()]  # don't try again at every step
			_analysis_failed = true
			push_error("Analysis: %s" % error)
			%EvalText.text = "Donatello can't analyse"
			%EvalMore.text = error
			return
	if _asked.is_empty() or _asked[0] != game:
		_decisions = {}
	_asked = [game, from.plies()]
	_analysis_failed = false
	# Donatello's own seat is followed exactly as it does itself; with two, the upper one is
	var players: Array = _shown()["players"]
	_analyzer.request(from, 1 if GameConfig.is_donatello(players[1]) else 0 if GameConfig.is_donatello(players[0]) else -1)


func _game_id() -> String:
	if _what_if:
		return "what-if %d" % _what_if["id"]
	return "current %d" % _game if _saved.is_empty() else _saved["id"]


## The analysis, if it is to be seen: a what-if may need it only for Donatello to play.
func _shown_decisions() -> Dictionary:
	return _decisions if GameConfig.analysis else {}


func _process(_delta: float) -> void:
	if _asked.is_empty() or not _analyzer.is_ready():
		return
	var news: Array = _analyzer.poll()
	if news.is_empty():
		return
	for d in news:
		if d.has("error"):
			_analysis_failed = true
			push_error("Analysis: %s" % d["error"])
		else:
			_decisions[d["ply"]] = d
	lab.show_analysis(_shown_decisions(), _seat)
	var from := _shown_env()
	_show_eval(from.state_at(from.plies()), _shown_ply())


## Eval bar, graph and card values for the position before play `ply`.
func _show_eval(end: Dictionary, ply: int) -> void:
	var on := lab.visible and GameConfig.analysis
	%Eval.visible = on
	%Bar.visible = lab.visible
	table.notes = {}
	if not on or not _analyzer.is_ready():
		return
	var plays: Array = end["played_cards_history"]
	var scores := _scores(_decisions, end, _seat)
	var errors := {}
	for k in _decisions:
		var d: Dictionary = _decisions[k]
		if k < plays.size() and (d["actor"] == 0 or lab.show_opponent):
			var lost := Judge.loss(d, plays[k]["code"])
			if Judge.label(lost):
				errors[k] = {"seat": d["actor"], "loss": lost}
	var names: Array = table.names
	var moves := []
	for i in plays.size():
		moves.append("%s %s" % [Words.does(names[end["turn_history"][i]], "play"), LabPanel.card_name(plays[i])])
	var before := {}
	if _what_if:
		for k in _what_if["before"][_seat]:
			if k >= _what_if["from"]:
				before[k] = _what_if["before"][_seat][k]
	%Graph.show_game(scores, errors, moves, ply, names, before)
	%Bar.show_score(scores.get(ply, 50.0))

	%View.visible = lab.show_opponent
	%ViewYou.set_pressed_no_signal(_seat == 0)
	%ViewThem.set_pressed_no_signal(_seat == 1)
	for seat in 2:
		var button: Button = [%ViewYou, %ViewThem][seat]
		button.text = names[seat]
		button.tooltip_text = names[seat]
		button.add_theme_font_size_override("font_size", 14 if names[seat].length() < 10 else 11)
	if end["done"] and ply == plays.size():
		%EvalText.text = {"p0_win": "%s won" % names[0], "draw": "A draw", "p1_win": "%s won" % names[1]}[end["result"]]
		%EvalMore.text = "Final points: %d – %d" % [end["players"][0]["points"], end["players"][1]["points"]]
	elif not _decisions.has(ply):
		%EvalText.text = "Analysing…"
		%EvalMore.text = "trick %d" % (_decisions.size() / 2 + 1)
	else:
		var d: Dictionary = _decisions[ply]
		var margin: float = d["seats"][_seat]["margin"] * (1.0 if _seat == 0 else -1.0)
		var points := roundi(60.0 + margin / 2.0)
		%EvalText.text = ("Your win chance: %d%%" if names[0] == Words.YOU else names[0] + ": %d%% to win") % roundi(scores[ply])
		%EvalMore.text = "Expected final points: %d – %d" % [points, 120 - points]
		if d["actor"] == 0 or lab.show_opponent:
			var notes := {}
			for card in d["cards"]:
				notes[card["code"]] = ["%.1f%% win" % card["result"], Judge.habit(card["frequency"])]
			table.notes = notes


## The bottom player's win chance before each analysed play, as `seat` sees it.
func _scores(decisions: Dictionary, end: Dictionary, seat: int) -> Dictionary:
	var out := {}
	for k in decisions:
		var score: float = decisions[k]["seats"][seat]["result"]
		out[k] = score if seat == 0 else 100.0 - score
	if end["done"]:
		out[end["played_cards_history"].size()] = {"p0_win": 100.0, "draw": 50.0, "p1_win": 0.0}[end["result"]]
	return out


func _update_table() -> void:
	if is_live():
		table.player = 0
		table.playable = _your_turn
	else:
		var state := _shown_env().state_at(_shown_ply())
		table.player = state["current_player_idx"]
		table.playable = not (state["done"] or _moving or _searching) and table.reveal[table.player]
	table.status = "thinking…" if (_thinking if is_live() else _searching) else ""
	end_panel.visible = _ended and is_live()
	%Match.visible = _can_step()
	%Pause.text = "Play" if _paused else "Pause"


func _flag(play: int, on: bool, note: String) -> void:
	var game := _current if _saved.is_empty() else _saved
	var flags: Array = game["flags"]
	var others := flags.filter(func(f): return f["play"] != play)
	if on:
		others.append({"play": play, "note": note})
		others.sort_custom(func(a, b): return a["play"] < b["play"])
	flags.assign(others)
	if on and game.get("copy", "") != "":  # a ladder game: keep a copy with the flag
		game["path"] = game["copy"]
		game["copy"] = ""
		GameStore.write(game["path"], game["data"])
	if game["path"] != "":  # else: written with the game when it ends
		var data := GameStore.load_game(game["path"])
		if not data.is_empty():
			data["flags"] = flags
			GameStore.write(game["path"], data)
	_refresh_lab.call_deferred()


func _refresh_lab() -> void:
	_show_position(false)


func _on_deleted(path: String) -> void:
	if path == _current["path"]:
		_current["path"] = ""
	if _saved and path == _saved["path"]:
		_drop_what_if()
		_leave_saved()
		_ply = -1
		_show_position()
		_go_on.emit()
