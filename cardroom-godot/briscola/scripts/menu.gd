extends Control

@onready var vbox: VBoxContainer = $CenterContainer/VBoxContainer
@onready var p0_hbox: HBoxContainer = $CenterContainer/VBoxContainer/P0HBox
@onready var p1_hbox: HBoxContainer = $CenterContainer/VBoxContainer/P1HBox
@onready var p0_option: OptionButton = $CenterContainer/VBoxContainer/P0HBox/P0Option
@onready var p1_option: OptionButton = $CenterContainer/VBoxContainer/P1HBox/P1Option
@onready var start_button: Button = $CenterContainer/VBoxContainer/StartButton

# Per player: the ISMCTS / AlphaZero settings panels and their input controls.
var ismcts_panels: Array = [null, null]
var ismcts_controls: Array = [{}, {}]
var az_panels: Array = [null, null]
var az_controls: Array = [{}, {}]
# Why the game could not start (e.g. a network agent failed to load).
var error_label: Label


func _ready() -> void:
	for agent in GameConfig.AGENTS:
		p0_option.add_item(agent)
		p1_option.add_item(agent)
	p0_option.select(GameConfig.AGENTS.find(GameConfig.p0_agent))
	p1_option.select(GameConfig.AGENTS.find(GameConfig.p1_agent))

	for p in 2:
		var panel := _build_ismcts_panel(p)
		vbox.add_child(panel)
		vbox.move_child(panel, [p0_hbox, p1_hbox][p].get_index() + 1)
		ismcts_panels[p] = panel
		var az_panel := _build_az_panel(p)
		vbox.add_child(az_panel)
		vbox.move_child(az_panel, panel.get_index() + 1)
		az_panels[p] = az_panel
	error_label = Label.new()
	error_label.modulate = Color(1, 0.45, 0.45)
	error_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	error_label.custom_minimum_size.x = 480
	error_label.visible = false
	vbox.add_child(error_label)
	p0_option.item_selected.connect(func(_i): _update_panels())
	p1_option.item_selected.connect(func(_i): _update_panels())
	_update_panels()

	start_button.pressed.connect(_on_start_pressed)


func _on_start_pressed() -> void:
	GameConfig.p0_agent = GameConfig.AGENTS[p0_option.selected]
	GameConfig.p1_agent = GameConfig.AGENTS[p1_option.selected]
	for p in 2:
		var c: Dictionary = ismcts_controls[p]
		GameConfig.ismcts_settings[p] = {
			"use_time": c.budget.selected == 0,
			"time_ms": int(c.time_ms.value),
			"iterations": int(c.iterations.value),
			"bot_rollout": c.rollout.selected == 0,
			"exploration": c.exploration.value,
			"threads": int(c.threads.value),
		}
		var a: Dictionary = az_controls[p]
		GameConfig.az_settings[p] = {
			"simulations": int(a.simulations.value),
			"belief": a.belief.button_pressed,
			"keyed": a.keyed.button_pressed,
		}
	# network agents: load the models now, so a missing model or ONNX Runtime shows here
	for p in 2:
		var spec := GameConfig.network_spec(p)
		if spec == "":
			continue
		var node := SpecAgentNode.new()
		var err: String = node.configure(spec)
		node.free()
		if err != "":
			error_label.text = "Player %d (%s) can't start: %s" % [p + 1, GameConfig.AGENTS[[p0_option.selected, p1_option.selected][p]], err]
			error_label.visible = true
			return
	get_tree().change_scene_to_file("res://briscola/scenes/game.tscn")


func _update_panels() -> void:
	var selected := [p0_option.selected, p1_option.selected]
	for p in 2:
		ismcts_panels[p].visible = GameConfig.AGENTS[selected[p]] == GameConfig.ISMCTS
		az_panels[p].visible = GameConfig.AGENTS[selected[p]] == GameConfig.AZ
	error_label.visible = false


## Settings grid shown under a player's agent selector when ISMCTS is chosen.
func _build_ismcts_panel(player: int) -> Control:
	var s: Dictionary = GameConfig.ismcts_settings[player]
	var margin := MarginContainer.new()
	margin.add_theme_constant_override("margin_left", 120)  # align under the option button
	var grid := GridContainer.new()
	grid.columns = 2
	grid.add_theme_constant_override("h_separation", 12)
	margin.add_child(grid)

	var budget := OptionButton.new()
	budget.add_item("Time per move")
	budget.add_item("Iterations per move")
	budget.select(0 if s.use_time else 1)
	var time_ms := _spin(10, 60000, 10, s.time_ms, " ms")
	var iterations := _spin(1, 1000000, 100, s.iterations, "")
	var rollout := OptionButton.new()
	rollout.add_item("Bot rules")
	rollout.add_item("Random")
	rollout.select(0 if s.bot_rollout else 1)
	var exploration := _spin(0.0, 5.0, 0.05, s.exploration, "")
	var threads := _spin(1, OS.get_processor_count(), 1, s.threads, "")

	_row(grid, "Budget", budget, "Search budget for each move. The game waits while the AI thinks.")
	var time_row := _row(grid, "Time", time_ms, "Thinking time per move.")
	var iter_row := _row(grid, "Iterations", iterations, "Search iterations per move (each samples a new deal of the hidden cards).")
	_row(grid, "Playouts", rollout, "How simulated games are finished: Bot rules (stronger) or random cards.")
	_row(grid, "Exploration", exploration, "UCB exploration constant: higher tries more alternatives.")
	_row(grid, "Threads", threads, "Independent search trees run in parallel and merged.")

	var show_budget := func(idx: int) -> void:
		for node in time_row:
			node.visible = idx == 0
		for node in iter_row:
			node.visible = idx == 1
	budget.item_selected.connect(show_budget)
	show_budget.call(budget.selected)

	ismcts_controls[player] = {
		"budget": budget, "time_ms": time_ms, "iterations": iterations,
		"rollout": rollout, "exploration": exploration, "threads": threads,
	}
	return margin


## Settings grid shown under a player's agent selector when AlphaZero is chosen.
func _build_az_panel(player: int) -> Control:
	var s: Dictionary = GameConfig.az_settings[player]
	var margin := MarginContainer.new()
	margin.add_theme_constant_override("margin_left", 120)  # align under the option button
	var grid := GridContainer.new()
	grid.columns = 2
	grid.add_theme_constant_override("h_separation", 12)
	margin.add_child(grid)

	var simulations := _spin(1, 20000, 100, s.simulations, "")
	var belief := CheckBox.new()
	belief.button_pressed = s.belief
	var keyed := CheckBox.new()
	keyed.button_pressed = s.keyed

	_row(grid, "Simulations", simulations, "Network-guided search simulations per move (800: the evaluated strength; more is not stronger).")
	_row(grid, "Beliefs", belief, "Guess the opponent's hand from the play with a belief network, instead of uniformly.")
	_row(grid, "Keyed", keyed, "Model the opponent's choices separately for each hand it may hold.")

	az_controls[player] = {"simulations": simulations, "belief": belief, "keyed": keyed}
	return margin


func _spin(min_v: float, max_v: float, step: float, value: float, suffix: String) -> SpinBox:
	var spin := SpinBox.new()
	spin.min_value = min_v
	spin.max_value = max_v
	spin.step = step
	spin.value = value
	spin.suffix = suffix
	spin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	return spin


## Adds a label + control row; returns both so the row can be hidden.
func _row(grid: GridContainer, text: String, control: Control, tooltip: String) -> Array:
	var label := Label.new()
	label.text = text
	label.tooltip_text = tooltip
	label.mouse_filter = Control.MOUSE_FILTER_PASS
	control.tooltip_text = tooltip
	control.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	grid.add_child(label)
	grid.add_child(control)
	return [label, control]
