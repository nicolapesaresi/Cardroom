class_name LabPanel
extends PanelContainer
## The lab, beside the table: move list, card tracker, reveal toggles, flags and saved games.
## It only shows what `show_position` gives it and reports what the user asks for.

signal step_asked(ply: int)  # show the position before that play (0-based); the last one: the end
signal live_asked  # back to the current game, or out of the what-if
signal player_changed(seat: int, agent: String)  # who plays a seat of the what-if ("": by hand)
signal reveal_changed
signal analysis_toggled(on: bool)
signal flag_changed(play: int, on: bool, note: String)  # play: 1 for the first
signal open_asked(path: String)
signal ladder_asked(m: Dictionary, i: int)  # game `i` of a `LadderStore` match
signal next_asked  # the next card of a match being watched
signal deleted(path: String)

var show_opponent: bool:
	get: return _opponent.button_pressed
	set(on): _opponent.set_pressed_no_signal(on)
var show_deck: bool:
	get: return _deck.button_pressed
	set(on): _deck.set_pressed_no_signal(on)

var _end := {}
var _decisions := {}  # ply -> ReBeL's analysis of it, as far as it may be shown
var _what_if := {}
var _can_step := false
var _seat := 0  # whose view it is
var _ply := 0
var _plays := 0
var _names := ["You", ""]
var _flags := []
var _note_play := 0  # the play the note on screen belongs to, 0 if none
var _note_saved := ""

var _title := Label.new()
var _pages: Array[Control] = [VBoxContainer.new(), VBoxContainer.new()]  # position, saved games
var _games_button := Button.new()
var _live_button := Button.new()
var _nav: Array[Button] = []
var _opponent := CheckBox.new()
var _deck := CheckBox.new()
var _analysis := CheckBox.new()
var _tracker := CardTracker.new()
var _tabs: Array[Button] = [Button.new(), Button.new()]
var _summary := Label.new()
var _thinking := VBoxContainer.new()
var _thinking_scroll := ScrollContainer.new()
var _out := Label.new()
var _legend := Label.new()  # what the percentages on the tracker are
var _scroll := ScrollContainer.new()
var _moves := GridContainer.new()
var _row_styles := {}
var _scrolled_to := []  # position the move list last scrolled to
var _flag := CheckBox.new()
var _note := LineEdit.new()
var _flag_row := HBoxContainer.new()
var _hint := Label.new()  # how to start a what-if
var _players := HBoxContainer.new()  # of the what-if
var _chooser_labels: Array[Label] = [Label.new(), Label.new()]
var _choosers: Array[OptionButton] = [OptionButton.new(), OptionButton.new()]
var _games := VBoxContainer.new()
var _game_tabs: Array[Button] = [Button.new(), Button.new()]
var _game_lists: Array[Control] = []  # games played here, ladder
var _runs := []
var _match_games := []  # of the match chosen
var _run_chooser := OptionButton.new()
var _match_chooser := OptionButton.new()
var _order := OptionButton.new()
var _ladder_note := Label.new()
var _ladder_games := ItemList.new()


func _ready() -> void:
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 10)
	add_child(box)

	var head := HBoxContainer.new()
	box.add_child(head)
	_title.size_flags_horizontal = SIZE_EXPAND_FILL
	_title.clip_text = true
	_title.add_theme_font_size_override("font_size", 20)
	head.add_child(_title)
	_games_button.toggle_mode = true
	_games_button.text = "Saved games"
	_games_button.focus_mode = FOCUS_NONE
	_games_button.toggled.connect(_show_games)
	head.add_child(_games_button)

	for page in _pages:
		page.add_theme_constant_override("separation", 6)
		page.size_flags_vertical = SIZE_EXPAND_FILL
		box.add_child(page)
	_pages[1].hide()
	_build_position(_pages[0])
	_build_games(_pages[1])


func _build_position(page: Control) -> void:
	var nav := HBoxContainer.new()
	page.add_child(nav)
	for item in [["|<", "First move (Home)", func(): _step(0)], ["<", "Back (left arrow)", func(): _step(_ply - 1)],
			[">", "Forward (right arrow)", func(): _step(_ply + 1)], [">|", "Last position (End)", func(): _step(_plays)]]:
		var button := Button.new()
		button.text = item[0]
		button.tooltip_text = item[1]
		button.focus_mode = FOCUS_NONE
		button.custom_minimum_size.x = 48
		button.pressed.connect(item[2])
		nav.add_child(button)
		_nav.append(button)
	_live_button.text = "Back to game"
	_live_button.focus_mode = FOCUS_NONE
	_live_button.size_flags_horizontal = SIZE_EXPAND_FILL
	_live_button.pressed.connect(func(): commit_note(); live_asked.emit())
	nav.add_child(_live_button)

	_hint.add_theme_font_size_override("font_size", 13)
	_hint.modulate.a = 0.75
	_hint.clip_text = true
	page.add_child(_hint)
	page.add_child(_players)
	for seat in 2:
		_players.add_child(_chooser_labels[seat])
		_chooser_labels[seat].add_theme_font_size_override("font_size", 14)
		var chooser := _choosers[seat]
		chooser.fit_to_longest_item = false
		chooser.clip_text = true
		chooser.focus_mode = FOCUS_NONE
		chooser.size_flags_horizontal = SIZE_EXPAND_FILL
		chooser.add_theme_font_size_override("font_size", 14)
		chooser.tooltip_text = "Who plays these cards from here on"
		chooser.add_item("by hand")
		for agent in GameConfig.AGENTS:
			chooser.add_item(agent)
		chooser.item_selected.connect(func(i): player_changed.emit(seat, "" if i == 0 else GameConfig.AGENTS[i - 1]))
		_players.add_child(chooser)

	var reveal := HBoxContainer.new()
	reveal.add_theme_constant_override("separation", 10)
	page.add_child(reveal)
	_opponent.text = "Their hand"
	_opponent.tooltip_text = "Turn the opponent's cards face up, and show what it could have played."
	_deck.text = "Deck order"
	_deck.tooltip_text = "Number the cards below by when they are drawn (1: next)."
	for check in [_opponent, _deck]:
		check.focus_mode = FOCUS_NONE
		check.toggled.connect(func(_on): reveal_changed.emit())
		reveal.add_child(check)
	_analysis.text = "Analysis"
	_analysis.tooltip_text = "Donatello judges the game: win chances, likely cards and errors."
	_analysis.focus_mode = FOCUS_NONE
	_analysis.button_pressed = GameConfig.analysis
	_analysis.toggled.connect(func(on): analysis_toggled.emit(on))
	reveal.add_child(_analysis)

	page.add_child(_tracker)
	_legend.add_theme_font_size_override("font_size", 13)
	_legend.clip_text = true
	page.add_child(_legend)
	_out.add_theme_font_size_override("font_size", 14)
	page.add_child(_out)

	var tabs := HBoxContainer.new()
	page.add_child(tabs)
	for i in 2:
		_tabs[i].text = ["Moves", "This move"][i]
		_tabs[i].toggle_mode = true
		_tabs[i].focus_mode = FOCUS_NONE
		_tabs[i].size_flags_horizontal = SIZE_EXPAND_FILL
		_tabs[i].pressed.connect(_show_tab.bind(i))
		tabs.add_child(_tabs[i])
	_summary.add_theme_font_size_override("font_size", 13)
	_summary.clip_text = true
	page.add_child(_summary)
	_thinking_scroll.size_flags_vertical = SIZE_EXPAND_FILL
	_thinking_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	page.add_child(_thinking_scroll)
	_thinking.size_flags_horizontal = SIZE_EXPAND_FILL
	_thinking.add_theme_constant_override("separation", 2)
	_thinking_scroll.add_child(_thinking)

	_scroll.size_flags_vertical = SIZE_EXPAND_FILL
	_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	page.add_child(_scroll)
	for style in ["normal", "hover", "pressed"]:  # the usual boxes, only lower
		var thin: StyleBox = get_theme_stylebox(style, "Button").duplicate()
		thin.content_margin_top = 0
		thin.content_margin_bottom = 0
		_row_styles[style] = thin
		for tab in _tabs:
			tab.add_theme_stylebox_override(style, thin)
		for chooser in _choosers:
			chooser.add_theme_stylebox_override(style, thin)
	_moves.columns = 4
	_moves.size_flags_horizontal = SIZE_EXPAND_FILL
	_moves.add_theme_constant_override("h_separation", 6)
	_moves.add_theme_constant_override("v_separation", 1)
	_scroll.add_child(_moves)

	_flag.focus_mode = FOCUS_NONE
	_flag.toggled.connect(func(on): _set_flag(on))
	page.add_child(_flag_row)
	_flag_row.add_child(_flag)
	_note.size_flags_horizontal = SIZE_EXPAND_FILL
	_note.text_submitted.connect(func(_text): _note.release_focus())
	_note.focus_entered.connect(_hold_position)
	_note.focus_exited.connect(commit_note)
	_flag_row.add_child(_note)
	_show_tab(0)


func _build_games(page: Control) -> void:
	var tabs := HBoxContainer.new()
	page.add_child(tabs)
	for i in 2:
		var tab := _game_tabs[i]
		tab.text = ["Played here", "Ladder"][i]
		tab.toggle_mode = true
		tab.focus_mode = FOCUS_NONE
		tab.size_flags_horizontal = SIZE_EXPAND_FILL
		tab.pressed.connect(_show_games_tab.bind(i))
		tabs.add_child(tab)
	var lists: Array[Control] = [ScrollContainer.new(), VBoxContainer.new()]
	for list in lists:
		list.size_flags_vertical = SIZE_EXPAND_FILL
		page.add_child(list)
	_game_lists = lists
	lists[0].horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_games.size_flags_horizontal = SIZE_EXPAND_FILL
	_games.add_theme_constant_override("separation", 6)
	lists[0].add_child(_games)

	for chooser in [_run_chooser, _match_chooser, _order]:
		chooser.fit_to_longest_item = false
		chooser.clip_text = true
		chooser.focus_mode = FOCUS_NONE
		chooser.add_theme_font_size_override("font_size", 14)
		lists[1].add_child(chooser)
	_run_chooser.tooltip_text = "Ladder run, newest first"
	_match_chooser.tooltip_text = "Match, with the first player's score"
	_order.tooltip_text = "Order of the games"
	_run_chooser.item_selected.connect(_choose_run)
	_match_chooser.item_selected.connect(_choose_match)
	_order.item_selected.connect(func(_i): _list_ladder_games())
	_ladder_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_ladder_note.add_theme_font_size_override("font_size", 13)
	_ladder_note.modulate.a = 0.7
	lists[1].add_child(_ladder_note)
	_ladder_games.size_flags_vertical = SIZE_EXPAND_FILL
	_ladder_games.focus_mode = FOCUS_NONE
	_ladder_games.add_theme_font_size_override("font_size", 14)
	_ladder_games.item_clicked.connect(func(i, _at, button):
		if button == MOUSE_BUTTON_LEFT:
			ladder_asked.emit(_runs[_run_chooser.selected]["matches"][_match_chooser.selected], _ladder_games.get_item_metadata(i)))
	lists[1].add_child(_ladder_games)
	_show_games_tab(0)


func _show_games_tab(tab: int) -> void:
	for i in 2:
		_game_tabs[i].set_pressed_no_signal(i == tab)
		_game_lists[i].visible = i == tab
	if tab == 1:
		_list_runs()


# --- ladder games ---

## Finds the runs once; opening the page again keeps the list where it was.
func _list_runs() -> void:
	if _runs:
		return
	_runs = LadderStore.runs()
	for control in [_run_chooser, _match_chooser, _order, _ladder_games]:
		control.visible = not _runs.is_empty()
	if _runs.is_empty():
		_ladder_note.text = "No recorded ladder games in %s." % LadderStore.folder()
		return
	for run in _runs:
		_run_chooser.add_item("%s  (%s)" % [run["name"], run["date"].left(10)])
	_choose_run(0)


func _choose_run(i: int) -> void:
	_run_chooser.select(i)
	_match_chooser.clear()
	for m in _runs[i]["matches"]:
		_match_chooser.add_item("%s – %s  (%.1f%%)" % [m["a"], m["b"], 100.0 * m["score"]])
	_choose_match(0)


func _choose_match(i: int) -> void:
	_match_chooser.select(i)
	var m: Dictionary = _runs[_run_chooser.selected]["matches"][i]
	_match_games = LadderStore.games(m)
	_order.clear()
	for text in ["In the order played", "%s won by most first" % m["a"], "%s won by most first" % m["b"]]:
		_order.add_item(text)
	_ladder_note.text = "%d games: %s – %s. Every deal is played twice, with the seats swapped (a, b)." % [_match_games.size(), m["a"], m["b"]]
	_list_ladder_games()


func _list_ladder_games() -> void:
	_ladder_games.clear()
	var order := range(_match_games.size())
	if _order.selected > 0:
		var winner := _order.selected - 1
		var lead := func(i): return _match_games[i]["points"][winner]
		order.sort_custom(func(a, b): return lead.call(a) > lead.call(b) or lead.call(a) == lead.call(b) and a < b)
	for i in order:
		var game: Dictionary = _match_games[i]
		var item := _ladder_games.add_item("Deal %d%s:   %d – %d" % [game["game"] / 2 + 1, "ab"[game["game"] % 2], game["points"][0], game["points"][1]])
		_ladder_games.set_item_metadata(item, i)
	if order:
		_ladder_games.ensure_current_is_visible()


## Shows a position. `game`: {title, names, live (is this the current game's last position),
## watching (two agents), can_step (a match to be stepped on), flags, what_if ({} or {from: first play that may differ, seats, note, real:
## the points of the real game if it is over})}; `end`: the state after the last play; `state`: the one to show, after `ply` plays.
func show_position(game: Dictionary, end: Dictionary, state: Dictionary, ply: int) -> void:
	commit_note()
	_ply = ply
	_plays = end["played_cards_history"].size()
	_names = game["names"]
	_flags = game["flags"]
	_title.text = game["title"]
	_title.tooltip_text = game["title"]
	_title.mouse_filter = MOUSE_FILTER_PASS
	_title.add_theme_font_size_override("font_size", 20 if game["title"].length() < 22 else 15)
	_end = end
	_live_button.disabled = game["live"]
	_what_if = game["what_if"]
	_live_button.text = "Back to game" if _what_if.is_empty() else "End what-if"
	_hint.text = _hint_text(state, game["live"])
	_hint.visible = _hint.text != ""
	_hint.tooltip_text = _hint.text
	_players.visible = not _what_if.is_empty()
	if _what_if:
		for seat in 2:
			_chooser_labels[seat].text = _names[seat].left(10) + ":" if game["watching"] else ["You:", "Them:"][seat]
			_choosers[seat].select(GameConfig.AGENTS.find(_what_if["seats"][seat]) + 1)
	_decisions = game["decisions"]
	_seat = game["seat"]
	for i in 4:
		_nav[i].disabled = ply == 0 if i < 2 else ply == _plays
	_can_step = game["can_step"]
	_nav[2].disabled = _nav[2].disabled and not _can_step
	_opponent.disabled = game["watching"]  # nothing to hide
	_flag.tooltip_text = "Keeps a copy of this ladder game among your saved games" if game["ladder"] else ""
	_tracker.show_opponent = show_opponent
	_tracker.show_deck = show_deck
	_show_beliefs()
	_tracker.show_state(state)
	_out.text = _still_out(state)
	_show_judgement()
	_flag_row.visible = _what_if.is_empty()  # a what-if is not kept, so neither are flags
	if _what_if:
		_note_play = 0
	else:
		_show_flag(end)


func _hint_text(state: Dictionary, live: bool) -> String:
	if _what_if:
		if not _end["done"]:
			return _what_if["note"]
		var text := "Ended %d – %d." % _end["players"].map(func(p): return p["points"])
		return text + (" In the real game: %d – %d." % _what_if["real"] if _what_if["real"] else "")
	if live or state["done"]:
		return "What if? Go back to a move and click another card."
	if state["current_player_idx"] == 1 and not show_opponent:
		return "What if? Tick \"Their hand\" to play another card here."
	return "What if? Click a card to play it here instead."


## New analysis for the position already shown.
func show_analysis(decisions: Dictionary, seat: int) -> void:
	_decisions = decisions
	_seat = seat
	_show_beliefs()
	_show_judgement()


func _show_beliefs() -> void:
	_tracker.beliefs = _decisions[_ply]["seats"][_seat]["holds"] if _decisions.has(_ply) else {}
	_tracker.holder = 1 - _seat
	_tracker.queue_redraw()
	_legend.visible = _analysis.button_pressed and not show_deck and _ply < 40
	_legend.add_theme_color_override("font_color", CardTracker.COLORS[1 - _seat])
	var has := Words.does(_names[1 - _seat], "have")
	var viewer: String = _names[_seat]
	_legend.text = "%% = chance that %s the card" % has if viewer == Words.YOU else "%% = chance that you have it, as far as %s knows" % viewer if _names[0] == Words.YOU else "%% = %s hand, guessed by %s" % [Words.owner(_names[1 - _seat]), viewer]
	_legend.tooltip_text = _legend.text


func _show_judgement() -> void:
	_list_moves(_end)
	_explain()
	var lines := []
	for seat in 2:
		if seat == 0 or show_opponent:
			var text := Judge.summary(_decisions, _end["played_cards_history"], seat)
			if text != "":
				lines.append("%s: %s" % [_names[seat], text])
	_summary.text = "\n".join(lines)
	_summary.visible = lines.size() > 0 and _scroll.visible


func _show_tab(tab: int) -> void:
	for i in 2:
		_tabs[i].set_pressed_no_signal(i == tab)
	_scroll.visible = tab == 0
	_thinking_scroll.visible = tab == 1
	_summary.visible = tab == 0 and _summary.text != ""


## Whether Donatello's thoughts on this decision may be shown: always yours, the opponent's only
## with its hand.
func _open(decision: Dictionary) -> bool:
	return decision["actor"] == 0 or show_opponent


# --- "This move": the choice at the position shown ---

func _explain() -> void:
	for child in _thinking.get_children():
		_thinking.remove_child(child)
		child.queue_free()
	if not _analysis.button_pressed:
		_thinking.add_child(_wrapped("Turn on Analysis and Donatello will judge each move."))
		return
	if not _decisions.has(_ply):
		_thinking.add_child(_wrapped("The game is over." if _ply >= 40 else "Donatello is still analysing this move…"))
		return
	var d: Dictionary = _decisions[_ply]
	var who: String = _names[d["actor"]]
	var other: String = _names[1 - d["actor"]]
	if not _open(d):
		_thinking.add_child(_wrapped("%s is to play. Tick \"Their hand\" to see its options." % who))
		return
	_heading("What %s can play" % Words.subject(who))
	_options(d)
	if d["replies"]:
		_heading("What %s would probably answer" % Words.subject(other))
		for lead in d["replies"]:
			var list: Array = d["replies"][lead].slice(0, 4).map(func(r): return "%s (%d%%)" % [code_name(r[0]), roundi(100.0 * r[1])])
			_thinking.add_child(_wrapped("to %s:  %s" % [code_name(lead), ", ".join(list)]))
	var hands: Array = d["seats"][d["actor"]]["hands"]
	if hands:
		_heading("%s most likely hands" % Words.start(Words.owner(other)))
		for hand in hands:
			_thinking.add_child(_small("%s  (%.1f%%)" % [", ".join(hand["cards"].map(code_name)), 100.0 * hand["p"]], 1.0))
		_thinking.add_child(_small("as far as %s could know" % Words.subject(who), 0.6))


func _options(d: Dictionary) -> void:
	var plays: Array = _end["played_cards_history"]
	var played: String = plays[_ply]["code"] if _ply < plays.size() else ""
	var grid := GridContainer.new()
	grid.columns = 4
	grid.add_theme_constant_override("h_separation", 18)
	grid.add_theme_constant_override("v_separation", 1)
	_thinking.add_child(grid)
	for text in ["", "Win chance", "Final points", "Its pick"]:
		grid.add_child(_small(text, 0.6))
	var cards: Array = d["cards"].duplicate()
	cards.sort_custom(func(a, b): return a["result"] > b["result"])
	for card in cards:
		var lost := Judge.loss(d, card["code"])
		var points := roundi(60.0 + card["margin"] / 2.0)
		var chance := "%.1f%%" % card["result"] + ("  (−%.1f)" % lost if lost >= 0.05 else "")
		var row := [code_name(card["code"]), chance, "%d – %d" % [points, 120 - points], "%d%%" % roundi(100.0 * card["frequency"])]
		for text in row:
			var cell := _small(text, 1.0)
			if card["code"] == played:
				cell.add_theme_color_override("font_color", BriscolaTable.GOLD)
			grid.add_child(cell)
	_thinking.add_child(_wrapped("Its pick: how often Donatello would play the card." + (" Yellow: the card played." if played != "" else ""), 0.6))


func _heading(text: String) -> void:
	if _thinking.get_child_count() > 0:
		var gap := Control.new()
		gap.custom_minimum_size.y = 6
		_thinking.add_child(gap)
	var label := _small(text, 1.0)
	label.add_theme_font_size_override("font_size", 16)
	_thinking.add_child(label)


func _wrapped(text: String, alpha := 1.0) -> Label:
	var label := _small(text, alpha)
	label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	return label


## "A ori" for "ori_1".
static func code_name(code: String) -> String:
	var parts := code.split("_")
	return "%s %s" % ["A" if parts[1] == "1" else parts[1], parts[0]]


func _still_out(state: Dictionary) -> String:
	var where := CardTracker.where_is_everything(state, false)
	var seen_points := 0
	var out := 0
	var trumps := 0
	for code in where:
		if where[code]["where"] == "out" or where[code]["seat"] == 1 and where[code]["where"] == "hand":
			out += 1
			trumps += int(code.begins_with(state["trump_card"]["suit"]))
	for card in state["played_cards_history"] + state["players"][0]["hand"]:
		seen_points += card["points"]
	return "Still out: %d cards, %d points, %d trumps" % [out, 120 - seen_points, trumps]


func _step(ply: int) -> void:
	if ply > _plays and _can_step:
		next_asked.emit()
	if ply >= 0 and ply <= _plays:
		commit_note()
		step_asked.emit(ply)


func _unhandled_key_input(event: InputEvent) -> void:
	if not is_visible_in_tree() or not event.is_pressed() or not _pages[0].visible:
		return
	match event.keycode:
		KEY_LEFT: _step(_ply - 1)
		KEY_RIGHT: _step(_ply + 1)
		KEY_HOME: _step(0)
		KEY_END: _step(_plays)
		_: return
	get_viewport().set_input_as_handled()


# --- move list ---

static func card_name(card: Dictionary) -> String:
	return code_name(card["code"])


func _list_moves(end: Dictionary) -> void:
	for child in _moves.get_children():
		_moves.remove_child(child)
		child.queue_free()
	var plays: Array = end["played_cards_history"]
	var seats: PackedInt32Array = end["turn_history"]
	for text in ["", _names[0], _names[1], ""]:
		_moves.add_child(_small(text, 0.6))
	var selected: Button = null
	for first in range(0, plays.size(), 2):
		_moves.add_child(_small("%d" % (first / 2 + 1), 0.6))
		var cells := [null, null]
		for i in range(first, mini(first + 2, plays.size())):
			var button := Button.new()
			var verdict := ""
			var error := {}
			if _decisions.has(i) and _open(_decisions[i]):
				var lost := Judge.loss(_decisions[i], plays[i]["code"])
				error = Judge.label(lost)
				if lost >= 0.05:
					verdict = " %s−%.1f" % [error["mark"] + " " if error else "", lost]
			button.text = ("› " if i == first else "") + card_name(plays[i]) + ("  ⚑" if _flag_of(i + 1) else "") + verdict
			button.tooltip_text = "› led the trick, ⚑ flagged, − win chance given away\n?! inaccuracy, ? mistake, ?? blunder"
			button.clip_text = true
			button.alignment = HORIZONTAL_ALIGNMENT_LEFT
			button.focus_mode = FOCUS_NONE
			button.flat = i != _ply  # flat: no box until the mouse is on it
			button.size_flags_horizontal = SIZE_EXPAND_FILL
			button.add_theme_font_size_override("font_size", 14)
			for style in ["normal", "hover", "pressed"]:
				button.add_theme_stylebox_override(style, _row_styles[style])
			if error:
				button.add_theme_color_override("font_color", error["color"])
			elif i == _ply:
				button.add_theme_color_override("font_color", BriscolaTable.GOLD)
			if _what_if and i < _what_if["from"]:
				button.modulate.a = 0.55  # the real game, before the what-if
			button.pressed.connect(_step.bind(i))
			cells[seats[i]] = button
			if i == _ply:
				selected = button
		for seat in 2:
			_moves.add_child(cells[seat] if cells[seat] else Control.new())
		var won := ""
		var color := Color.WHITE
		if first + 1 < plays.size():
			var winner: int = seats[first + 2] if first + 2 < seats.size() else end["current_player_idx"]
			won = "+%d" % (plays[first]["points"] + plays[first + 1]["points"])
			color = CardTracker.COLORS[winner]
		var points := _small(won, 1.0)
		points.add_theme_color_override("font_color", color)
		points.tooltip_text = "Points of the trick, in the colour of who took it"
		points.mouse_filter = MOUSE_FILTER_PASS
		_moves.add_child(points)
	if _scrolled_to == [_ply, _plays]:
		return  # only new analysis: leave the list where the user has it
	await get_tree().process_frame
	_scrolled_to = [_ply, _plays]
	if is_instance_valid(selected) and _moves.is_ancestor_of(selected):
		_scroll.ensure_control_visible(selected)
	elif _ply == _plays:
		_scroll.scroll_vertical = int(_scroll.get_v_scroll_bar().max_value)


func _small(text: String, alpha: float) -> Label:
	var label := Label.new()
	label.text = text
	label.modulate.a = alpha
	label.add_theme_font_size_override("font_size", 14)
	return label


# --- flags ---

func _flag_of(play: int) -> Dictionary:
	for flag in _flags:
		if flag["play"] == play:
			return flag
	return {}


## The flag is for the move about to be played; at the end, for the last one.
func _show_flag(end: Dictionary) -> void:
	_note_play = mini(_ply + 1, _plays)
	_flag.disabled = _note_play == 0
	_note.editable = _note_play > 0
	if _note_play == 0:
		_flag.text = "Flag"
		_note.placeholder_text = ""
		_flag.set_pressed_no_signal(false)
		_note.text = ""
		_note_saved = ""
		return
	var card: Dictionary = end["played_cards_history"][_note_play - 1]
	var seat: int = end["turn_history"][_note_play - 1]
	_flag.text = "Flag %s" % card_name(card)
	_note.placeholder_text = "%s: what looks wrong?" % _names[seat]
	var flag := _flag_of(_note_play)
	_flag.set_pressed_no_signal(not flag.is_empty())
	_note.text = flag.get("note", "")
	_note_saved = _note.text


func _set_flag(on: bool) -> void:
	_note_saved = _note.text
	flag_changed.emit(_note_play, on, _note.text)


## While you write about a move of a running game, stay on it (the game waits).
func _hold_position() -> void:
	if _live_button.disabled:
		step_asked.emit(_note_play - 1)


## Keeps a note being typed; writing one flags the move.
func commit_note() -> void:
	if _note_play > 0 and _note.text != _note_saved:
		_set_flag(true)


# --- saved games ---

func _show_games(on: bool) -> void:
	commit_note()
	_pages[0].visible = not on
	_pages[1].visible = on
	_games_button.text = "Back" if on else "Saved games"
	if on:
		_list_games()


func show_position_page() -> void:
	_games_button.button_pressed = false


func _list_games() -> void:
	for child in _games.get_children():
		child.queue_free()
	var games := []
	var record := {}  # who against whom -> games won, drawn, lost
	for path in GameStore.list_games():
		var game := GameStore.load_game(path)
		if game.is_empty():
			games.append([path, {}])
			continue
		games.append([path, game])
		if game.has("ladder"):
			continue  # a flagged copy
		var who: String = "%s against %s" % GameStore.names(game["players"])
		if not record.has(who):
			record[who] = [0, 0, 0]
		record[who][["p0_win", "draw", "p1_win"].find(game["result"])] += 1
	if games.is_empty():
		_games.add_child(_small("Finished games appear here.", 0.7))
		return
	for who in record:
		var r: Array = record[who]
		_games.add_child(_wrapped("%s: %d won, %d drawn, %d lost" % [who, r[0], r[1], r[2]], 0.9))
	for entry in games:
		_games.add_child(_game_row(entry[0], entry[1]))


func _game_row(path: String, game: Dictionary) -> Control:
	var row := HBoxContainer.new()
	var open := Button.new()
	open.size_flags_horizontal = SIZE_EXPAND_FILL
	open.alignment = HORIZONTAL_ALIGNMENT_LEFT
	open.focus_mode = FOCUS_NONE
	open.clip_text = true
	open.add_theme_font_size_override("font_size", 15)
	if game.is_empty():
		open.text = "%s: can't be read" % path.get_file()
		open.disabled = true
	else:
		open.tooltip_text = game.get("ladder", "")
		open.text = game_title(game) + ("  ⚑%d" % game["flags"].size() if game["flags"] else "")
		open.pressed.connect(func(): open_asked.emit(path))
	row.add_child(open)
	var delete := Button.new()
	delete.text = "Delete"
	delete.focus_mode = FOCUS_NONE
	delete.add_theme_font_size_override("font_size", 15)
	delete.pressed.connect(func():
		if delete.text == "Delete":
			delete.text = "Sure?"
			return
		if GameStore.delete_game(path):
			deleted.emit(path)
			_list_games())
	delete.mouse_exited.connect(func(): delete.text = "Delete")
	row.add_child(delete)
	return row


static func game_title(game: Dictionary) -> String:
	var date: String = game["date"]
	var names := GameStore.names(game["players"])
	var who: String = names[1] if names[0] == Words.YOU else "%s – %s" % names
	return "%s %s  %s  %d–%d" % [date.substr(5, 5), date.substr(11, 5), who, game["points"][0], game["points"][1]]
