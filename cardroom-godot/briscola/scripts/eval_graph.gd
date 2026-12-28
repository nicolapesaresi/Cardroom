class_name EvalGraph
extends Control
## The bottom player's win chance over the game (a draw counts as half a win): their colour
## under the line, the other player's above it. Hover for what happened, click to go there.
## Dots are errors, in the colour of who made them.

signal step_asked(ply: int)

const PLIES := 40

var _scores := {}  # ply -> bottom player's win chance, 0-100
var _errors := {}  # ply -> {seat, loss}
var _moves := []  # what each play was, e.g. "Donatello plays 8 ori"
var _ply := 0
var _name := ""  # the bottom player's
var _other := ""
var _before := {}  # in a what-if: the scores of the real game, as a faint line


func show_game(scores: Dictionary, errors: Dictionary, moves: Array, ply: int, names: Array, before := {}) -> void:
	_scores = scores
	_errors = errors
	_moves = moves
	_ply = ply
	_before = before
	_name = names[0]
	_other = names[1]
	queue_redraw()


func _at(ply: int, score: float) -> Vector2:
	return Vector2(size.x * ply / PLIES, size.y * (1.0 - score / 100.0))


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color(0.05, 0.08, 0.07))
	for ply in range(1, PLIES + 1):
		if _scores.has(ply) and _scores.has(ply - 1):
			var a := _at(ply - 1, _scores[ply - 1])
			var b := _at(ply, _scores[ply])
			_fill(a, b, size.y, CardTracker.COLORS[0])
			_fill(a, b, 0.0, CardTracker.COLORS[1])
	draw_line(_at(0, 50), _at(PLIES, 50), Color(1, 1, 1, 0.3))
	for ply in range(1, PLIES + 1):
		if _before.has(ply) and _before.has(ply - 1):
			draw_dashed_line(_at(ply - 1, _before[ply - 1]), _at(ply, _before[ply]), Color(1, 1, 1, 0.6), 1.0, 3.0)
	for ply in range(1, PLIES + 1):
		if _scores.has(ply) and _scores.has(ply - 1):
			draw_line(_at(ply - 1, _scores[ply - 1]), _at(ply, _scores[ply]), Color.WHITE, 2.0, true)
	var font := get_theme_default_font()
	for mark in [[100, 12.0], [50, 4.0], [0, -3.0]]:
		draw_string(font, Vector2(size.x - 43, _at(0, mark[0]).y + mark[1]), "%d%%" % mark[0], HORIZONTAL_ALIGNMENT_RIGHT, 40, 11, Color(1, 1, 1, 0.75))
	draw_line(_at(_ply, 0), _at(_ply, 100), Color(BriscolaTable.GOLD, 0.9), 1.5)
	for ply in _errors:
		if _scores.has(ply):
			draw_circle(_at(ply, _scores[ply]), 5.0, Color.WHITE)
			draw_circle(_at(ply, _scores[ply]), 4.0, CardTracker.COLORS[_errors[ply]["seat"]])


## The area between the line from `a` to `b` and the edge at height `y`.
func _fill(a: Vector2, b: Vector2, y: float, color: Color) -> void:
	if absf(a.y - y) + absf(b.y - y) < 0.5:
		return  # nothing there, and a flat polygon can't be drawn
	var c := Color(color, 0.45)
	draw_primitive(PackedVector2Array([a, b, Vector2(b.x, y)]), PackedColorArray([c, c, c]), PackedVector2Array())
	draw_primitive(PackedVector2Array([a, Vector2(b.x, y), Vector2(a.x, y)]), PackedColorArray([c, c, c]), PackedVector2Array())


func _ply_at(x: float) -> int:
	return clampi(roundi(x / size.x * PLIES), 0, PLIES)


func _get_tooltip(at: Vector2) -> String:
	var ply := _ply_at(at.x)
	if not _scores.has(ply):
		return "%s win chance through the game. This part is not analysed yet." % Words.start(Words.owner(_name))
	if ply >= PLIES:
		return "The end of the game."
	var lines := ["Trick %d%s" % [ply / 2 + 1, ": " + _moves[ply] if ply < _moves.size() else ""], "%s win chance at this point: %d%%" % [Words.start(Words.owner(_name)), roundi(_scores[ply])]]
	if _before.has(ply):
		lines.append("In the real game: %d%%" % roundi(_before[ply]))
	if _errors.has(ply):
		var e: Dictionary = _errors[ply]
		lines.append("%s: a better card was worth %.1f%% more to %s" % [
			Judge.label(e["loss"])["name"].capitalize(), e["loss"], Words.subject([_name, _other][e["seat"]])])
	return "\n".join(lines)


func _gui_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT and event.pressed:
		accept_event()
		step_asked.emit(_ply_at(event.position.x))
