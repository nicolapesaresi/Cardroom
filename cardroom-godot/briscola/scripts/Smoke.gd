extends Node
## Headless check of play mode (`make smoke`): plays whole games through the real scene with
## random clicks, then reads the saved files back and compares every state. Settings and games
## go to a temporary folder. `-- play`, `lab`, `analysis`, `what_if` or `matches` runs only that part, so
## parts can run side by side.

const GameScene := preload("res://briscola/scenes/game.tscn")

const TIME_LIMIT := 120

var _failed := false
var _playing := 0


func _ready() -> void:
	var tmp := OS.get_user_data_dir().path_join("smoke" + "_".join(OS.get_cmdline_user_args()))
	GameStore.dir = tmp
	GameConfig.path = tmp.path_join("settings.cfg")
	GameConfig.show_points = true
	GameConfig.show_remaining = true
	GameConfig.show_last_trick = true
	GameConfig.analysis = false
	GameConfig.bottom = ""
	LadderStore.dir = tmp.path_join("runs")
	get_tree().create_timer(TIME_LIMIT).timeout.connect(func():
		printerr("SMOKE FAILED: still running after %d s" % TIME_LIMIT)
		get_tree().quit(1))
	var parts := {"play": _play_all, "lab": _lab, "analysis": _analysis, "what_if": _what_if, "matches": _matches}
	var asked := OS.get_cmdline_user_args()
	for part in parts:
		if asked.is_empty() or part in asked:
			await parts[part].call()
	print("SMOKE FAILED" if _failed else "smoke ok")
	get_tree().quit(1 if _failed else 0)


func _play_all() -> void:
	for agent in GameConfig.AGENTS:
		_play(agent)  # all at once
	while _playing > 0:
		await get_tree().process_frame
	await _restart_midway()
	await _card_overlays()
	await _card_styles()
	_check_bad_records()


func _check(ok: bool, what: String) -> void:
	if not ok:
		_failed = true
		printerr("FAILED: ", what)


func _open_game(agent: String) -> Node:
	GameConfig.opponent = agent
	GameConfig.ismcts.time_ms = 50
	var game := GameScene.instantiate()
	add_child(game)
	game.table.speed = 40.0
	return game


func _click(game: Node) -> void:
	if game.table.playable:
		var hand: Array = game.env.get_state()["players"][0]["hand"]
		game.table._on_card_clicked(hand.pick_random()["code"])


func _play(agent: String) -> void:
	_playing += 1
	var start := Time.get_ticks_msec()
	var game := _open_game(agent)
	var saved := [null]
	game.finished.connect(func(path): saved[0] = path)
	while saved[0] == null and not game.end_panel.visible:
		_click(game)
		await get_tree().process_frame
	_check(saved[0] != null, "%s: no finished game (%s)" % [agent, game.get_node("%EndText").text])
	if saved[0]:
		var data := GameStore.load_game(saved[0])
		var env := BriscolaEnvNode.new()
		_check(env.load_record(data) == "", "%s: saved game does not load" % agent)
		_check(env.plies() == 40 and env.done(), "%s: 40 plays" % agent)
		_check(env.get_state() == game.env.get_state(), "%s: same final state" % agent)
		for ply in 41:
			_check(env.state_at(ply) == game.env.state_at(ply), "%s: same state after play %d" % [agent, ply])
			game.table.show_state(env.state_at(ply))  # the table draws any state
		_check(env.state_at(41).is_empty(), "no play 41")
		_check(data["players"][1]["agent"] == agent, "opponent saved")
		env.free()
		DirAccess.remove_absolute(saved[0])
	print("%s: %d ms" % [agent, Time.get_ticks_msec() - start])
	game.queue_free()
	_playing -= 1


## A new game in the middle of another: the old one must not play on or be saved.
func _restart_midway() -> void:
	var game := _open_game(GameConfig.BOT)
	var count := [0]
	game.finished.connect(func(path): count[0] += 1; DirAccess.remove_absolute(path))
	for i in 5:
		while game.env.plies() < 4 + i:
			_click(game)
			await get_tree().process_frame
		game.new_game()
		game.table.speed = 40.0
	while count[0] == 0:
		_click(game)
		await get_tree().process_frame
	await get_tree().create_timer(0.3).timeout
	_check(count[0] == 1, "one game finished, not %d" % count[0])
	game.queue_free()


## Every style has all the cards, of one size, and choosing one changes those on the table.
func _card_styles() -> void:
	var game := _open_game(GameConfig.BOT)
	while not game.table.playable:
		await get_tree().process_frame
	game.settings.show()
	game.get_node("%CardsButton").pressed.emit()
	_check(game.cards_panel.visible and not game.settings.visible, "one panel at a time")
	await get_tree().process_frame
	await get_tree().process_frame
	for row in game.cards_panel._rows.values():
		_check(game.cards_panel.get_global_rect().encloses(row.get_child(0).get_global_rect()), "the previews fit in their panel")
	_check(game.table.get_global_rect().encloses(game.cards_panel.get_global_rect()), "the cards panel fits on the table")
	for style in CardStyle.STYLES:
		game.cards_panel._rows[style].pressed.emit()
		_check(CardStyle.current == style, "%s cards in use" % style)
		for suit in CardTracker.SUITS:
			for number in CardTracker.ORDER:
				var code := "%s_%d" % [suit, number]
				var picture := CardStyle.picture(code)
				_check(picture != null and picture.get_size() == CardStyle.back().get_size(), "%s: picture of %s" % [style, code])
		for card in game.table._cards.values():
			_check(card.picture.texture == (CardStyle.picture(card.code) if card.face_up else CardStyle.back()), "%s: %s on the table" % [style, card.code])
	GameConfig.cards = CardStyle.STYLES[0]
	game.queue_free()


## The mouse on the deck opens the overview of the cards, and on the pile of who took it the
## last trick, unless turned off.
func _card_overlays() -> void:
	var game := _open_game(GameConfig.BOT)
	while game.env.plies() < 6 or not game.table.playable:
		_click(game)
		await get_tree().process_frame
	var table: BriscolaTable = game.table
	var state: Dictionary = game.env.get_state()
	var last: int = state["played_cards_history"].size() / 2 * 2 - 2
	var where := CardTracker.where_is_everything(state, false)
	var taker: int = where[state["played_cards_history"][last]["code"]]["seat"]
	var piles := [Vector2(table._deck_center().x, table.size.y - 20.0), Vector2(table._deck_center().x, 20.0)]
	for on in [true, false]:
		game.settings._apply(func(v): GameConfig.show_remaining = v; GameConfig.show_last_trick = v, on)
		for spot in [table._deck_center(), table._trump_center(), table.size / 2.0] + piles:
			var move := InputEventMouseMotion.new()
			move.position = spot
			move.global_position = spot
			get_viewport().push_input(move, true)
			await get_tree().process_frame
			await get_tree().process_frame
			_check(table._overview.visible == (on and spot in [table._deck_center(), table._trump_center()]), "overview with the assist %s, mouse at %s" % [on, spot])
			_check(table._last_trick.visible == (on and spot == piles[taker]), "last trick with the assist %s, mouse at %s" % [on, spot])
	GameConfig.show_remaining = true
	GameConfig.show_last_trick = true
	var gone: Array = table._tracker._cards.values().filter(func(c): return c["where"] == "gone")
	_check(gone.size() == game.env.plies() / 2 * 2, "the overview dims the cards taken")
	game.queue_free()


func _check_bad_records() -> void:
	var env := BriscolaEnvNode.new()
	var good := env.get_record()
	_check(not env.step(3) and not env.step(-1), "bad slots are refused")
	for key in good:
		var bad := good.duplicate(true)
		bad.erase(key)
		_check(env.load_record(bad) != "", "record without %s" % key)
	var twice := good.duplicate(true)
	twice["deck"][0] = twice["deck"][1]
	_check(env.load_record(twice) != "", "repeated card")
	env.free()


## The lab on a running game (which must wait), then on the saved file.
func _lab() -> void:
	var game := _open_game(GameConfig.BOT)
	var lab: LabPanel = game.lab
	var saved := [""]
	game.finished.connect(func(path): saved[0] = path)
	game.open_lab(true)
	while game.env.plies() < 11 or not game.table.playable:
		_click(game)
		await get_tree().process_frame
	var plies: int = game.env.plies()
	game.show_ply(2)
	_check(game.table._state == game.env.state_at(2), "table shows play 2")
	for ply in [0, 1, 2, 3]:  # both players' turns, the opponent's hand hidden
		game.show_ply(ply)
		var mine: bool = game.env.state_at(ply)["current_player_idx"] == 0
		_check(game.table.playable == mine, "only your own cards can be tried while its hand is hidden")
		if mine:
			game.table._on_card_clicked(game.table._state["players"][0]["hand"][0]["code"])
			await get_tree().create_timer(0.1).timeout
			_check(game.env.plies() == plies and not game._what_if.is_empty(), "a what-if, not a move of the game")
			game.end_what_if()
	game.show_ply(2)
	lab._note.text = "odd lead"
	lab._step(3)  # leaving the position keeps the note
	await get_tree().create_timer(0.2).timeout
	_check(game.env.plies() == plies, "the game waits")
	game.go_live()
	_check(game.table.playable, "your turn again")

	lab._note.focus_entered.emit()
	_check(not game.is_live() and lab._note_play == plies, "writing a note holds the last move")
	game.go_live()

	# look back while the agent is thinking: its card must wait too
	game.table._on_card_clicked(game.env.get_state()["players"][0]["hand"][0]["code"])
	while not game._thinking and not game.table.playable:
		await get_tree().process_frame
	if game._thinking:
		plies = game.env.plies()
		game.show_ply(0)
		await get_tree().create_timer(0.3).timeout
		_check(game.env.plies() == plies, "the agent waits")
		game.go_live()
	while saved[0] == "":
		_click(game)
		await get_tree().process_frame

	_check(GameStore.load_game(saved[0])["flags"] == [{"play": 3, "note": "odd lead"}], "flag saved with the game")
	game.show_ply(5)
	_check(not game.end_panel.visible, "end panel out of the way")
	lab._flag.button_pressed = true
	_check(GameStore.load_game(saved[0])["flags"].size() == 2, "flag added to the file")
	lab._flag.button_pressed = false
	_check(GameStore.load_game(saved[0])["flags"].size() == 1, "flag removed from the file")
	_check(saved[0] in GameStore.list_games(), "game listed")

	game.new_game()  # the file is now an old game, opened while another one runs
	game.table.speed = 40.0
	game.open_saved(saved[0])
	var before := FileAccess.get_file_as_string(saved[0])
	lab._flag.button_pressed = true
	lab._flag.button_pressed = false
	_check(FileAccess.get_file_as_string(saved[0]) == before, "rewriting changes nothing else")
	for ply in 41:
		game.show_ply(ply)
		var state: Dictionary = game.table._state
		var where := CardTracker.where_is_everything(state, true)
		var count := {}
		for code in where:
			var key: String = "%s%d" % [where[code]["where"], where[code]["seat"]]
			count[key] = count.get(key, 0) + 1
		for seat in 2:
			_check(count.get("gone%d" % seat, 0) == state["players"][seat]["taken_count"], "play %d: cards taken by %d" % [ply, seat])
			_check(count.get("hand%d" % seat, 0) == state["players"][seat]["hand"].size(), "play %d: cards held by %d" % [ply, seat])
		_check(count.get("out-1", 0) == state["deck_size"], "play %d: cards out" % ply)
	_check(game.env.plies() == 0 or game.env.plies() == 1, "the new game waited")
	GameStore.delete_game(saved[0])
	game._on_deleted(saved[0])
	_check(game.is_live() and saved[0] not in GameStore.list_games(), "deleted, back to the current game")
	game.queue_free()


## ReBeL's analysis of a finished game reaches every position, and hides what it should.
func _analysis() -> void:
	var start := Time.get_ticks_msec()
	var game := _open_game(GameConfig.BOT)
	var saved := [""]
	game.finished.connect(func(path): saved[0] = path)
	while saved[0] == "":
		_click(game)
		await get_tree().process_frame
	GameConfig.analysis = true
	game.open_lab(true)
	_check(game._decisions.is_empty(), "nothing yet")
	while game._decisions.size() < 40:
		await get_tree().process_frame
	print("analysis: %d ms" % (Time.get_ticks_msec() - start))
	var plays: Array = game.env.get_state()["played_cards_history"]
	for tab in 2:
		game.lab._show_tab(tab)
		for ply in 40:
			game.lab.show_opponent = true
			game._view_from(ply % 2)
			game.show_ply(ply)
			await get_tree().process_frame
			_check(game.lab.size.x <= game.LAB_WIDTH, "lab panel too wide at %d: %d" % [ply, game.lab.size.x])
	for hidden in [true, false]:
		game.lab.show_opponent = not hidden
		for ply in 40:
			game.show_ply(ply)
			var d: Dictionary = game._decisions[ply]
			var state: Dictionary = game.env.state_at(ply)
			_check(d["actor"] == state["current_player_idx"], "analysis %d: player" % ply)
			var hand: Array = state["players"][d["actor"]]["hand"].map(func(c): return c["code"])
			_check(d["cards"].all(func(c): return c["code"] in hand) and d["cards"].size() == hand.size(), "analysis %d: cards" % ply)
			_check(Judge.loss(d, plays[ply]["code"]) < 100.1, "analysis %d: loss" % ply)
			var noted: Array = game.table.notes.keys()
			_check(noted.size() == (0 if hidden and d["actor"] == 1 else hand.size()), "analysis %d: values shown" % ply)
	game.new_game()
	game.open_saved(saved[0])  # from one analysed game to another, and back
	_check(game._decisions.is_empty(), "analysis of the other game dropped")
	while game._decisions.size() < 40:
		await get_tree().process_frame
	game.go_live()
	_check(game._decisions.is_empty(), "and dropped again")
	while game._decisions.is_empty():
		await get_tree().process_frame
	_check(game._decisions[0]["cards"].all(func(c): return c["code"] in game.table._cards), "the current game's cards")
	game.open_lab(false)
	_check(game.table.notes.is_empty() and not game.get_node("%Eval").visible, "nothing of the lab stays on the table")
	GameStore.delete_game(saved[0])
	game.queue_free()


## Playing on from an earlier position: same deck, any player in either seat, and neither the
## saved game nor the current one is touched.
func _what_if() -> void:
	var start := Time.get_ticks_msec()
	GameConfig.analysis = false
	var game := _open_game(GameConfig.BOT)
	var saved := [""]
	game.finished.connect(func(path): saved[0] = path)
	while saved[0] == "":
		_click(game)
		await get_tree().process_frame
	var file := FileAccess.get_file_as_string(saved[0])
	game.new_game()
	game.table.speed = 40.0
	await get_tree().create_timer(0.3).timeout
	var plies: int = game.env.plies()
	game.open_lab(true)
	game.open_saved(saved[0])
	var real: Dictionary = game._saved_env.get_record()

	# another card at every kind of position, both seats by hand to the end
	for ply in [0, 13, 38]:
		game.show_ply(ply)
		_check(game.table.playable, "what-if %d: cards can be clicked" % ply)
		var seat: int = game.table.player
		_check(seat == game._saved_env.state_at(ply)["current_player_idx"], "what-if %d: whose cards" % ply)
		game.table._on_card_clicked(game.table._state["players"][seat]["hand"].back()["code"])
		game.set_player(1, "")
		while not game._what_if_env.done():
			if game.table.playable:
				game.table._on_card_clicked(game.table._state["players"][game.table.player]["hand"].pick_random()["code"])
			await get_tree().process_frame
		await get_tree().create_timer(0.1).timeout
		var line: Dictionary = game._what_if_env.get_record()
		_check(line["deck"] == real["deck"] and line["plays"].slice(0, ply) == real["plays"].slice(0, ply), "what-if %d: same deal and start" % ply)
		_check("In the real game: %d – %d" % GameStore.load_game(saved[0])["points"] in game.lab._hint.text, "what-if %d: result" % ply)
		game.show_ply(20)  # a change within the what-if drops what followed
		if ply < 20:
			game.table._on_card_clicked(game.table._state["players"][game.table.player]["hand"][0]["code"])
			_check(game._what_if_env.plies() == 21 and game._what_if["from"] == ply, "what-if %d: new line at 20" % ply)
		game.end_what_if()
		_check(game._ply == ply and game._shown_env() == game._saved_env, "what-if %d: back where it started" % ply)

	# every agent in both seats, from the middle
	for agent in GameConfig.AGENTS:
		game.show_ply(24)
		game.table._on_card_clicked(game.table._state["players"][game.table.player]["hand"][0]["code"])
		game.set_player(0, agent)
		game.set_player(1, agent)
		_check(game.lab.size.x <= game.LAB_WIDTH, "lab panel too wide in a what-if")
		var waited := 0
		while not game._what_if_env.done() and game._what_if["note"] == "":
			waited += 1
			if waited == 20 and game._what_if_env.plies() < 38:  # looking back makes it wait
				game.show_ply(3)
				var before: int = game._what_if_env.plies()
				await get_tree().create_timer(0.2).timeout
				_check(game._what_if_env.plies() == before, "%s: the what-if waits" % agent)
				game.show_ply(before)
			await get_tree().process_frame
		_check(game._what_if["note"] == "", "%s in a what-if: %s" % [agent, game._what_if["note"]])
		game.end_what_if()

	_check(FileAccess.get_file_as_string(saved[0]) == file, "the saved game is as it was")
	_check(game.env.plies() == plies, "the current game waited")

	# with the analysis on: it follows the new line, and dropping the line midway is safe
	GameConfig.analysis = true
	game.show_ply(30)
	while game._decisions.size() < 40:
		await get_tree().process_frame
	var slot: int = 1 if game.table._state["players"][game.table.player]["hand"][0]["code"] == real["plays"][30] else 0
	game.table._on_card_clicked(game.table._state["players"][game.table.player]["hand"][slot]["code"])
	_check(game._decisions.size() == 31, "analysis up to the change is kept")
	game.set_player(0, GameConfig.DONATELLO)
	game.set_player(1, GameConfig.DONATELLO)
	while not game._what_if_env.done():
		await get_tree().process_frame
	while game._decisions.size() < 40:
		await get_tree().process_frame
	var plays: Array = game._what_if_env.get_state()["played_cards_history"]
	for ply in 40:
		_check(game._decisions[ply]["cards"].any(func(c): return c["code"] == plays[ply]["code"]), "what-if analysis %d is of this line" % ply)
	game.show_ply(30)
	game.table._on_card_clicked(game.table._state["players"][game.table.player]["hand"][0]["code"])
	game.go_live()
	await get_tree().create_timer(0.3).timeout
	_check(game.is_live() and game._what_if.is_empty(), "back to the current game")
	_check(game.table._state["played_cards_history"].size() == game.env.plies(), "table shows the current game")
	GameStore.delete_game(saved[0])
	game.queue_free()
	print("what-if: %d ms" % (Time.get_ticks_msec() - start))


## Two agents to watch (held, stepped, let go), then recorded ladder games.
func _matches() -> void:
	GameConfig.bottom = GameConfig.RANDOM
	var game := _open_game(GameConfig.BOT)
	var saved := [""]
	game.finished.connect(func(path): saved[0] = path)
	while game.env.plies() < 5:
		await get_tree().process_frame
	_check(not game.table.playable and game.table.reveal == [true, true], "a match: nothing to click, both hands open")
	game.pause(true)
	await get_tree().create_timer(0.3).timeout
	var plies: int = game.env.plies()
	await get_tree().create_timer(0.3).timeout
	_check(game.env.plies() == plies, "the match is held")
	for i in 3:
		game.step_match()
		await get_tree().create_timer(0.3).timeout
		_check(game.env.plies() == plies + i + 1, "one card per step")
	game.open_lab(true)
	game.lab._step(game.env.plies() + 1)  # forward from the last position
	await get_tree().create_timer(0.3).timeout
	_check(game.env.plies() == plies + 4, "the lab's arrow plays a card too")
	game.pause(false)
	while saved[0] == "":
		await get_tree().process_frame
	var data := GameStore.load_game(saved[0])
	_check(data["players"].map(func(p): return p["agent"]) == [GameConfig.RANDOM, GameConfig.BOT], "both agents saved")

	# your own game: the lab must not leave the opponent's hand open after another game
	GameConfig.bottom = ""
	game.new_game()
	_check(not game.lab.show_opponent, "a new game of yours hides the opponent's hand")
	game.open_saved(saved[0])
	_check(game.lab.show_opponent and game._shown()["names"] == [GameConfig.RANDOM, GameConfig.BOT], "the match in the lab")
	game.go_live()
	_check(not game.lab.show_opponent and not game.table.reveal[1], "back in your game its hand is hidden")
	game.show_ply(0)
	GameStore.delete_game(saved[0])

	# ladder games: a deal of the engine's own making, with and without the deck in the file
	var env := BriscolaEnvNode.new()
	_check(env.load_ladder(7, 1, PackedByteArray(), PackedByteArray()) == "", "deck from the seed")
	while not env.done():
		env.step(randi() % env.get_state()["legal_actions"].size())
	var record := env.get_record()
	var state := env.get_state()
	var ids := func(codes): return PackedByteArray(codes.map(_card_id))
	for with_deck in [false, true]:
		var run := LadderStore.dir.path_join("run%d" % int(with_deck))
		DirAccess.make_dir_recursive_absolute(run.path_join("games"))
		var points: Array = state["players"].map(func(p): return p["points"])
		var arrays := {"game": PackedInt64Array([2, 3]), "a_seat": PackedInt64Array([0, 1]), "points0": PackedInt64Array([points[0], points[0]]),
			"points1": PackedInt64Array([points[1], points[1]]), "plays": ids.call(record["plays"]) + ids.call(record["plays"])}
		if with_deck:
			arrays["deck"] = ids.call(record["deck"]) + ids.call(record["deck"])
		_write_npz(run.path_join("games/x__y.npz"), arrays)
		_write(run.path_join("run.json"), JSON.stringify({"started": "2026-12-2%dT10:00:00+00:00" % int(with_deck),
			"config": {"seed": 6 if not with_deck else 99}, "players": {"x": "random", "y": "bot"}}))
		_write(run.path_join("metrics.jsonl"), JSON.stringify({"kind": "match", "match": 0, "a": "x", "b": "w", "score": 0.5})
			+ "\n" + JSON.stringify({"kind": "match", "match": 1, "a": "x", "b": "y", "score": 0.5}) + "\n")
	game.lab._games_button.button_pressed = true
	game.lab._show_games_tab(1)
	_check(game.lab._runs.map(func(r): return r["name"]) == ["run1", "run0"], "both runs, newest first")
	for i in 2:
		game.lab._choose_run(i)
		_check(game.lab._ladder_games.item_count == 2, "both games listed")
		var m: Dictionary = game.lab._runs[i]["matches"][0]
		game.open_ladder(m, 1)
		_check(game._shown()["names"] == ["y", "x"], "seats swapped in the second game of a deal")
		_check(game._saved_env.get_record() == record, "the ladder game, card for card")
		_check(GameStore.list_games().is_empty(), "looking keeps nothing")
		game.lab._flag.button_pressed = true
		_check(GameStore.list_games().size() == 1, "a flagged ladder game is kept")
		game.go_live()
		game.open_ladder(m, 1)
		_check(game._shown()["flags"].size() == 1, "and found again with its flag")
		game.table._on_card_clicked(game.table._state["players"][game.table.player]["hand"][0]["code"])
		_check(game._what_if["seats"] == [GameConfig.BOT, GameConfig.RANDOM], "agents like the ladder's go on in a what-if")
		GameStore.delete_game(GameStore.list_games()[0])
		game.go_live()
	record["plays"].reverse()
	_check(env.load_ladder(7, 1, PackedByteArray(), ids.call(record["plays"])) != "", "plays that do not fit the deck")
	env.free()
	game.queue_free()


func _card_id(code: String) -> int:
	var parts := code.split("_")
	return 10 * _suits().find(parts[0]) + int(parts[1]) - 1


## Suits in the order of card ids.
func _suits() -> Array:
	var env := BriscolaEnvNode.new()
	var suits := []
	for id in [0, 10, 20, 30]:
		var deck := PackedByteArray(range(40).map(func(i): return (id + i) % 40))
		env.load_ladder(0, 0, deck, PackedByteArray())
		suits.append(env.get_state()["trump_card"]["suit"])
	env.free()
	return suits


func _write(path: String, text: String) -> void:
	var file := FileAccess.open(path, FileAccess.WRITE)
	file.store_string(text)


## As NumPy writes them.
func _write_npz(path: String, arrays: Dictionary) -> void:
	var zip := ZIPPacker.new()
	zip.open(path)
	for name in arrays:
		var bytes: bool = arrays[name] is PackedByteArray
		var header := "{'descr': '%s', 'fortran_order': False, 'shape': (%d,), }" % ["|u1" if bytes else "<i8", arrays[name].size()]
		header = header.rpad(117) + "\n"
		var out := PackedByteArray([0x93]) + "NUMPY".to_ascii_buffer() + PackedByteArray([1, 0, header.length(), 0]) + header.to_ascii_buffer()
		zip.start_file(name + ".npy")
		zip.write_file(out + (arrays[name] if bytes else arrays[name].to_byte_array()))
		zip.close_file()
	zip.close()
