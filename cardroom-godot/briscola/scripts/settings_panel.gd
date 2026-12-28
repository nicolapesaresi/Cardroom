extends PanelContainer
## What the cog opens. Every change is saved at once; the opponent and its settings count from
## the next game.

signal changed
signal new_game_requested

var _advanced: CheckButton
var _agent_grids := {}  # agent -> its settings
var _note: Label


func _ready() -> void:
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 12)
	add_child(box)
	var title := Label.new()
	title.text = "Settings"
	title.add_theme_font_size_override("font_size", 22)
	box.add_child(title)

	var grid := _grid(box)
	_row(grid, "Your seat", _options(["You play"] + GameConfig.AGENTS.map(func(a): return a + " plays"), GameConfig.bottom + " plays" if GameConfig.bottom else "You play", func(v):
		GameConfig.bottom = "" if v == "You play" else v.trim_suffix(" plays")
		_update_visible()), "Play yourself, or let an agent take your seat and watch the match.")
	_row(grid, "Opponent", _options(GameConfig.AGENTS, GameConfig.opponent, func(v):
		GameConfig.opponent = v
		_update_visible()), "Who plays the other seat. Donatello is the strongest.")
	_row(grid, "Animations", _options(GameConfig.SPEEDS.keys(), GameConfig.speed, func(v): GameConfig.speed = v), "How fast cards move.")

	var assists := Label.new()
	assists.text = "Assists"
	assists.add_theme_font_size_override("font_size", 18)
	box.add_child(assists)
	grid = _grid(box)
	_row(grid, "Points", _check(GameConfig.show_points, func(v): GameConfig.show_points = v), "Off: count the points yourself, as at a real table.")
	_row(grid, "Cards remaining", _check(GameConfig.show_remaining, func(v): GameConfig.show_remaining = v, "Hover on the deck to view"), "All the cards, with those already played dimmed.")
	_row(grid, "View last trick", _check(GameConfig.show_last_trick, func(v): GameConfig.show_last_trick = v, "Hover on the pile of who took it"), "The two cards of the last trick.")

	_advanced = CheckButton.new()
	_advanced.text = "Advanced"
	_advanced.toggled.connect(func(_on): _update_visible())
	box.add_child(_advanced)
	_build_ismcts(box)
	_build_az(box)

	_note = Label.new()
	_note.text = "New players or their settings count from the next game."
	_note.add_theme_font_size_override("font_size", 13)
	_note.modulate.a = 0.7
	box.add_child(_note)

	var buttons := HBoxContainer.new()
	buttons.alignment = BoxContainer.ALIGNMENT_END
	buttons.add_theme_constant_override("separation", 12)
	box.add_child(buttons)
	var restart := Button.new()
	restart.text = "New game now"
	restart.tooltip_text = "Drops the current game without saving it."
	restart.pressed.connect(func(): hide(); new_game_requested.emit())
	buttons.add_child(restart)
	var close := Button.new()
	close.text = "Close"
	close.pressed.connect(hide)
	buttons.add_child(close)
	_update_visible()
	resized.connect(_stay_in_corner)
	get_parent_control().resized.connect(_stay_in_corner)


## Keeps the right edge under the cog as the content changes.
func _stay_in_corner() -> void:
	position.x = get_parent_area_size().x - size.x - 16.0


func _update_visible() -> void:
	var playing := [GameConfig.bottom, GameConfig.opponent]
	_advanced.visible = _agent_grids.keys().any(func(a): return a in playing)
	for agent in _agent_grids:
		_agent_grids[agent].visible = _advanced.button_pressed and agent in playing
	reset_size.call_deferred()


func _build_ismcts(box: Control) -> void:
	var s: Dictionary = GameConfig.ismcts
	var grid := _grid(box)
	_agent_grids[GameConfig.ISMCTS] = grid
	var time_row := []
	var iter_row := []
	var show_budget := func():
		for node in time_row:
			node.visible = s.use_time
		for node in iter_row:
			node.visible = not s.use_time
	_row(grid, "Budget", _options(["Time per move", "Iterations per move"], "Time per move" if s.use_time else "Iterations per move", func(v):
		s.use_time = v == "Time per move"
		show_budget.call()), "Search budget for each move.")
	time_row.append_array(_row(grid, "Time", _spin(10, 60000, 10, s.time_ms, " ms", func(v): s.time_ms = int(v)), "Thinking time per move."))
	iter_row.append_array(_row(grid, "Iterations", _spin(1, 1000000, 100, s.iterations, "", func(v): s.iterations = int(v)), "Search iterations per move (each samples a new deal of the hidden cards)."))
	_row(grid, "Playouts", _options(["Random", "Bot rules"], "Bot rules" if s.bot_rollout else "Random", func(v): s.bot_rollout = v == "Bot rules"), "How simulated games are finished.")
	_row(grid, "Exploration", _spin(0.0, 5.0, 0.05, s.exploration, "", func(v): s.exploration = v), "UCB exploration constant: higher tries more alternatives.")
	_row(grid, "Threads", _spin(1, OS.get_processor_count(), 1, s.threads, "", func(v): s.threads = int(v)), "Independent search trees run in parallel and merged.")
	show_budget.call()


func _build_az(box: Control) -> void:
	var s: Dictionary = GameConfig.az
	var grid := _grid(box)
	_agent_grids[GameConfig.AZ] = grid
	_row(grid, "Simulations", _spin(1, 20000, 100, s.simulations, "", func(v): s.simulations = int(v)), "Network-guided search simulations per move (800: the evaluated strength; more is not stronger).")
	_row(grid, "Beliefs", _check(s.belief, func(v): s.belief = v), "Guess the opponent's hand from the play with a belief network, instead of uniformly.")
	_row(grid, "Keyed", _check(s.keyed, func(v): s.keyed = v), "Model the opponent's choices separately for each hand it may hold.")


func _apply(apply: Callable, value) -> void:
	apply.call(value)
	GameConfig.save_settings()
	changed.emit()


func _grid(box: Control) -> GridContainer:
	var grid := GridContainer.new()
	grid.columns = 2
	grid.add_theme_constant_override("h_separation", 24)
	grid.add_theme_constant_override("v_separation", 8)
	box.add_child(grid)
	return grid


func _options(items: Array, selected: String, apply: Callable) -> OptionButton:
	var button := OptionButton.new()
	for item in items:
		button.add_item(item)
	button.select(items.find(selected))
	button.item_selected.connect(func(i): _apply(apply, items[i]))
	return button


## `hint`: small text next to the box.
func _check(on: bool, apply: Callable, hint := "") -> CheckBox:
	var check := CheckBox.new()
	check.text = hint
	check.add_theme_font_size_override("font_size", 13)
	check.button_pressed = on
	check.toggled.connect(func(v): _apply(apply, v))
	return check


func _spin(min_v: float, max_v: float, step: float, value: float, suffix: String, apply: Callable) -> SpinBox:
	var spin := SpinBox.new()
	spin.min_value = min_v
	spin.max_value = max_v
	spin.step = step
	spin.value = value
	spin.suffix = suffix
	spin.value_changed.connect(func(v): _apply(apply, v))
	return spin


## Adds a label + control row; returns both so the row can be hidden.
func _row(grid: GridContainer, text: String, control: Control, tooltip: String) -> Array:
	var label := Label.new()
	label.text = text
	label.tooltip_text = tooltip
	label.mouse_filter = Control.MOUSE_FILTER_PASS
	label.custom_minimum_size.x = 110
	control.tooltip_text = tooltip
	control.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	control.custom_minimum_size.x = 220
	grid.add_child(label)
	grid.add_child(control)
	return [label, control]
