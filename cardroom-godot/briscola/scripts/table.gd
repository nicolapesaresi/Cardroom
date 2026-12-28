class_name BriscolaTable
extends Control
## Draws a game state (`BriscolaEnvNode.get_state` / `state_at`) and animates from one state to
## the next. Knows nothing about agents, turns or saving: `show_state` accepts any state, so
## the same table serves a live game and stepping through an old one. Player 0 sits below.

const CardScene := preload("res://briscola/scenes/card.tscn")
const PLAY_TIME := 0.35
const SHOW_TIME := 0.7  # a finished trick stays on the table this long
const TAKE_TIME := 0.45
const DEAL_TIME := 0.35
const DEAL_GAP := 0.08  # between two cards of the same deal
const MARGIN := 24.0
const STEP_TIME := 0.2  # moving between positions in the lab
const GOLD := Color(0.96, 0.8, 0.35)

## The slot in hand (an action index) of the card clicked, from the hand of `player`.
signal card_clicked(slot: int)

var names := ["You", ""]
var reveal := [true, false]  # whose hand is face up
var show_points := false
var show_remaining := false  # all the cards, the gone ones dimmed, with the mouse on the deck
var show_last_trick := true  # with the mouse on the pile of who took it
var speed := 1.0
var player := 0  # whose cards can be clicked while `playable`
var status := "":  # shown next to the name of whose turn it is
	set(value):
		status = value
		_update_labels()
## Notes on cards (code -> two lines): the lab's values.
var notes := {}:
	set(value):
		notes = value
		for code in _cards:
			_cards[code].note = notes.get(code, [])
## Whether `player`'s cards may be clicked now.
var playable := false:
	set(value):
		playable = value
		_update_playable()

var _state := {}
var _marked := ""  # outlined card (code): the one about to be played, in the lab
var _cards := {}  # code -> BriscolaCard, for the hands, the trick and the face-up trump
var _labels: Array[Label] = [Label.new(), Label.new()]  # names, next to the hands
var _points: Array[Label] = [Label.new(), Label.new()]  # next to the piles of taken cards
var _deck_area := Control.new()  # where the mouse opens the overview
var _overview := PanelContainer.new()
var _tracker := CardTracker.new()
var _pile_area := Control.new()  # where the mouse opens the last trick: the pile of who took it
var _last_trick := PanelContainer.new()
var _last_pictures: Array[TextureRect] = [TextureRect.new(), TextureRect.new()]  # as played
var _last_names: Array[Label] = [Label.new(), Label.new()]  # who played them
var _mouse := Vector2.ZERO  # from the events: without a window (smoke) there is no other
var _run := 0  # animations of an older run stop when this changes


func _ready() -> void:
	texture_filter = TEXTURE_FILTER_LINEAR_WITH_MIPMAPS  # the backs of the deck and the piles
	for label in _labels:
		label.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
		label.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
		label.mouse_filter = MOUSE_FILTER_IGNORE
		add_child(label)
	for label in _points:
		label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		label.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
		label.mouse_filter = MOUSE_FILTER_IGNORE
		add_child(label)
	for area in [_deck_area, _pile_area]:
		add_child(area)
		move_child(area, 0)  # the panels and cards over it get the mouse first
	for panel in [_overview, _last_trick]:
		panel.visible = false
		panel.z_index = 45  # over the cards and the end panel, under the settings
		panel.mouse_filter = MOUSE_FILTER_IGNORE
		add_child(panel)
	_tracker.mouse_filter = MOUSE_FILTER_IGNORE
	_overview.add_child(_tracker)
	var row := HBoxContainer.new()
	row.mouse_filter = MOUSE_FILTER_IGNORE
	row.add_theme_constant_override("separation", 12)
	_last_trick.add_child(row)
	for i in 2:
		var box := VBoxContainer.new()
		box.mouse_filter = MOUSE_FILTER_IGNORE
		row.add_child(box)
		_last_pictures[i].mouse_filter = MOUSE_FILTER_IGNORE
		_last_pictures[i].texture_filter = TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
		_last_pictures[i].expand_mode = TextureRect.EXPAND_IGNORE_SIZE
		box.add_child(_last_pictures[i])
		_last_names[i].horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		_last_names[i].clip_text = true
		_last_names[i].add_theme_font_size_override("font_size", 14)
		box.add_child(_last_names[i])
	resized.connect(func(): _place(0.0))


func _input(event: InputEvent) -> void:
	if event is InputEventMouse:
		_mouse = make_input_local(event).position


func _process(_delta: float) -> void:
	_overview.visible = show_remaining and not _state.is_empty() and _mouse_on(_deck_area)
	_last_trick.visible = show_last_trick and _pile_area.visible and _mouse_on(_pile_area)


## Whether the mouse is on `area`, or on a card lying there or flying past.
func _mouse_on(area: Control) -> bool:
	var under := get_viewport().gui_get_hovered_control()
	return (under == area or under is BriscolaCard) and area.get_rect().has_point(_mouse)


## Shows `state` at once, whatever was there before.
func show_state(state: Dictionary) -> void:
	_start_run()
	_state = state
	_place(0.0)


## Slides to `state`, any position of any game, outlining the card `marked` (always face up).
func glide_to(state: Dictionary, marked := "") -> void:
	_run += 1
	_marked = marked
	_state = state
	_place(STEP_TIME, 0.0)


## Shows the start of a game: the cards fly out of the deck.
func deal(state: Dictionary) -> void:
	_start_run()
	_state = state
	_place(DEAL_TIME)
	await _wait(DEAL_TIME + DEAL_GAP * 6)


## Animates the one play that leads from the state shown to `next`: the card, then (if it ends
## the trick) the winner taking it and the draw. Cut short if another state is shown meanwhile.
func animate_play(next: Dictionary) -> void:
	var run := _run
	_marked = ""
	var trick: Array = _state["cards_on_table"].duplicate()
	var seat: int = _state["current_player_idx"]
	var played: Dictionary = next["played_cards_history"].back()
	trick.append({"seat": seat, "card": played})

	var on_table := _state.duplicate(true)
	on_table["cards_on_table"] = trick
	var hand: Array = on_table["players"][seat]["hand"]
	on_table["players"][seat]["hand"] = hand.filter(func(c): return c["code"] != played["code"])
	_state = on_table
	_place(PLAY_TIME)
	# the overview knows of the card at once, and of who takes the trick
	_tracker.show_state(on_table.merged({"played_cards_history": next["played_cards_history"],
		"turn_history": next["turn_history"], "current_player_idx": next["current_player_idx"]}, true))
	await _wait(PLAY_TIME)
	if run != _run:
		return

	if trick.size() == 2:
		await _wait(SHOW_TIME)
		if run != _run:
			return
		var winner: int = next["current_player_idx"]  # the winner leads the next trick
		var taken: int = _state["players"][winner]["taken_count"]
		for i in 2:
			var card: BriscolaCard = _cards[trick[i]["card"]["code"]]
			card.move_to(_pile_spot(winner, taken + i), rad_to_deg(_pile_angle(winner, taken + i)), TAKE_TIME / speed, 0.0, true)
			card.turn(false, TAKE_TIME / speed)
		await _wait(TAKE_TIME)
		if run != _run:
			return
	_state = next
	_place(DEAL_TIME)
	if trick.size() == 2 and next["deck_size"] < on_table["deck_size"]:
		await _wait(DEAL_TIME + DEAL_GAP)


## Redraws after `reveal`, `names`, `show_points` or another `show_` changed.
func refresh() -> void:
	for card in _cards.values():
		card.show_side()
	_place(DEAL_TIME)


func _start_run() -> void:
	_run += 1
	_marked = ""
	for card in _cards.values():
		card.queue_free()
	_cards.clear()


func _wait(seconds: float) -> void:
	await get_tree().create_timer(seconds / speed).timeout


## Puts every card where `_state` says; new cards come out of the deck.
func _place(duration: float, gap := DEAL_GAP) -> void:
	if _state.is_empty():
		return
	duration /= speed
	var wanted := _targets()
	for code in _cards.keys():
		if not wanted.has(code):
			_cards[code].queue_free()
			_cards.erase(code)
	var delay := 0.0
	for code in wanted:
		var t: Dictionary = wanted[code]
		var wait := 0.0
		if not _cards.has(code):
			var card: BriscolaCard = CardScene.instantiate()
			add_child(card)
			card.setup(code, false, _card_height())
			card.move_to(_deck_center(), 90.0, 0.0)
			card.clicked.connect(_on_card_clicked)
			_cards[code] = card
			if t.dealt:
				wait = delay
				delay += gap / speed
		var c: BriscolaCard = _cards[code]
		c.note_above = t.center.y > size.y / 2.0
		c.resize_to(_card_height())
		c.note = notes.get(code, [])
		c.z_index = t.z
		# the face-up trump is simply there, it is not dealt
		var time := duration if t.dealt or c.face_up else 0.0
		c.move_to(t.center, t.degrees, time, wait, t.z > 1)  # only a card being played is raised
		c.turn(t.up, time, wait)
		c.marked = code == _marked
	_update_playable()
	_update_labels()
	_update_overview()
	_update_last_trick()
	queue_redraw()


## Where each visible card belongs: code -> {center, degrees, up, z, dealt}.
func _targets() -> Dictionary:
	var out := {}
	if _state["deck_size"] > 0:
		out[_state["trump_card"]["code"]] = {
			"center": _trump_center(), "degrees": 0.0, "up": true, "z": -1, "dealt": false}
	for seat in _state["turn_order"]:
		var hand: Array = _state["players"][seat]["hand"]
		for i in hand.size():
			out[hand[i]["code"]] = {
				"center": _hand_center(seat, i, hand.size()), "degrees": 0.0, "up": reveal[seat] or hand[i]["code"] == _marked, "z": 1, "dealt": true}
	for entry in _state["cards_on_table"]:
		out[entry["card"]["code"]] = {
			"center": _trick_center(entry["seat"]), "degrees": 0.0, "up": true, "z": 2 + out.size(), "dealt": true}
	return out


func _update_playable() -> void:
	if _state.is_empty():
		return
	var mine: Array = _state["players"][player]["hand"].map(func(c): return c["code"])
	for code in _cards:
		_cards[code].playable = playable and code in mine


func _on_card_clicked(code: String) -> void:
	var hand: Array = _state["players"][player]["hand"]
	for i in hand.size():
		if hand[i]["code"] == code:
			playable = false
			card_clicked.emit(i)
			return


# --- layout ---

func _card_height() -> float:
	return clampf(minf(size.y * 0.23, size.x * 0.2), 80.0, 320.0)


func _card_width() -> float:
	return _card_height() * CardStyle.ratio()


func _row_y(seat: int) -> float:
	var edge := MARGIN + _card_height() / 2.0
	return size.y - edge if seat == 0 else edge


func _hand_center(seat: int, slot: int, n: int) -> Vector2:
	var step := _card_width() * 1.15
	return Vector2(size.x / 2.0 + (slot - (n - 1) / 2.0) * step, _row_y(seat))


func _trick_center(seat: int) -> Vector2:
	var side := 1.0 if seat == 0 else -1.0
	return size / 2.0 + side * Vector2(_card_width() * 0.4, _card_height() * 0.08)


## The deck lies sideways, with the face-up trump upright under it.
func _deck_center() -> Vector2:
	return Vector2(maxf(size.x * 0.1, MARGIN + _card_height() / 2.0), size.y * 0.4)


func _trump_center() -> Vector2:
	return _deck_center() + Vector2(0, _card_height() * 0.35)


## Taken cards lie in a messy pile in line with the deck, half off the player's edge of the
## table: where the `i`-th card of the pile lies, always the same for the same card.
func _pile_spot(seat: int, i: int) -> Vector2:
	var jitter := Vector2(_scatter(seat, i, 1), _scatter(seat, i, 2)) * _card_height() * 0.03
	return Vector2(_deck_center().x, size.y if seat == 0 else 0.0) + jitter


func _pile_angle(seat: int, i: int) -> float:
	return deg_to_rad(20.0) * _scatter(seat, i, 3)


## A fixed "random" number in -1..1.
func _scatter(seat: int, i: int, what: int) -> float:
	return 2.0 * fposmod(sin(i * 12.9898 + seat * 78.233 + what * 37.719) * 43758.5453, 1.0) - 1.0


## The overview opens beside the deck, between the two hands. Its place under the mouse stays
## when the deck is used up.
func _update_overview() -> void:
	var top := _deck_center().y - _card_width() * 0.75
	var bottom := _trump_center().y + _card_height() / 2.0 + 54.0  # with the lines under it
	_deck_area.position = Vector2(_deck_center().x - _card_height() / 2.0, top)
	_deck_area.size = Vector2(_card_height(), bottom - top)
	var margins := _overview.get_theme_stylebox("panel").get_minimum_size()
	var left := _deck_area.get_rect().end.x + 16.0
	var gaps := Vector2(9, 3) * CardTracker.GAP
	var room := Vector2(size.x - left - MARGIN, size.y - 2.0 * (MARGIN + _card_height()) - 16.0) - margins - gaps
	var height := minf(room.y / 4.0, room.x / 10.0 / CardStyle.ratio())
	_tracker.custom_minimum_size = Vector2(height * CardStyle.ratio() * 10.0, height * 4.0) + gaps
	_overview.reset_size()
	_overview.position = Vector2(left, (size.y - _overview.size.y) / 2.0)
	_tracker.show_opponent = reveal[1]
	_tracker.show_state(_state)


## The last trick opens level with the overview, towards the hand of who took it.
func _update_last_trick() -> void:
	var played: Array = _state["played_cards_history"]
	var seats: PackedInt32Array = _state["turn_history"]
	var first := played.size() - played.size() % 2 - 2
	_pile_area.visible = first >= 0
	if first < 0:
		return
	# the winner of a trick leads the next one
	var winner: int = seats[first + 2] if first + 2 < seats.size() else _state["current_player_idx"]
	var pile := Vector2(_card_height() * 0.9, _card_height() * 0.6)
	_pile_area.position = Vector2(_deck_center().x - pile.x / 2.0, size.y - pile.y if winner == 0 else 0.0)
	_pile_area.size = pile
	for i in 2:
		_last_pictures[i].texture = CardStyle.picture(played[first + i]["code"])
		_last_pictures[i].custom_minimum_size = Vector2(_card_width(), _card_height())
		_last_names[i].text = names[seats[first + i]]
	_last_trick.reset_size()
	var edge := MARGIN + _card_height() + 8.0
	_last_trick.position = Vector2(_overview.position.x, size.y - edge - _last_trick.size.y if winner == 0 else edge)


# --- names, points, deck and taken cards ---

func _update_labels() -> void:
	if _state.is_empty():
		return
	for seat in 2:
		var lines: Array = [names[seat]]
		var turn: bool = not _state["done"] and _state["current_player_idx"] == seat
		if turn and status != "":
			lines.append(status)
		var label := _labels[seat]
		label.text = "\n".join(lines)
		label.modulate = GOLD if turn else Color.WHITE
		label.size = Vector2(size.x * 0.22, _card_height())
		var points := _points[seat]
		points.visible = show_points and _state["players"][seat]["taken_count"] > 0
		points.text = "%d points" % _state["players"][seat]["points"]
		points.size = Vector2(_card_height(), 28)
		var clear := _card_height() * 0.6 + 18.0  # past the pile's most crooked card
		points.position = Vector2(_deck_center().x, size.y - clear if seat == 0 else clear) - points.size / 2.0
		label.position = Vector2(_hand_center(seat, 0, 3).x - _card_width() * 0.75 - label.size.x, _row_y(seat) - label.size.y / 2.0)


func _draw() -> void:
	if _state.is_empty():
		return
	var font := get_theme_default_font()
	var width := _card_height() * 1.5
	var under := _trump_center() + Vector2(-width / 2.0, _card_height() / 2.0 + 24.0)
	draw_string(font, under, "Briscola: %s" % CardStyle.suit_name(_state["trump_card"]["suit"]).capitalize(), HORIZONTAL_ALIGNMENT_CENTER, width, 16)
	var deck: int = _state["deck_size"]
	for i in maxi(deck - 1, 0):  # the last card is the face-up trump
		_draw_back(_deck_center() - Vector2(0, i * _card_height() * 0.0046), PI / 2.0, 0.35 if i == 0 else 0.0)
	if deck > 0:
		draw_string(font, under + Vector2(0, 22), "%d cards left" % deck, HORIZONTAL_ALIGNMENT_CENTER, width, 14, Color(1, 1, 1, 0.7))
	for seat in 2:
		for i in _state["players"][seat]["taken_count"]:
			_draw_back(_pile_spot(seat, i), _pile_angle(seat, i), 0.35 if i == 0 else 0.12)


## `shadow`: how dark; faint within a pile, where shadows add up.
func _draw_back(center: Vector2, angle: float, shadow: float) -> void:
	var card := Vector2(_card_width(), _card_height())
	draw_set_transform(center, angle)
	if shadow > 0.0:
		BriscolaCard.draw_shadow(self, Rect2(-card / 2.0, card), angle, 0.0, shadow)
	draw_texture_rect(CardStyle.back(), Rect2(-card / 2.0, card), false)
	draw_set_transform(Vector2.ZERO)
