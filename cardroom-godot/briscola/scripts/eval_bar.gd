class_name EvalBar
extends Control
## The bottom player's expected score as a bar filling from below.

var _score := 50.0
var _shown := 50.0
var _tween: Tween


func show_score(score: float) -> void:
	if score == _score:
		return
	_score = score
	if _tween:
		_tween.kill()
	_tween = create_tween()
	_tween.tween_method(func(v): _shown = v; queue_redraw(), _shown, score, 0.25)


func _draw() -> void:
	var y := size.y * (1.0 - _shown / 100.0)
	draw_rect(Rect2(0, 0, size.x, y), CardTracker.COLORS[1].darkened(0.25))
	draw_rect(Rect2(0, y, size.x, size.y - y), CardTracker.COLORS[0].darkened(0.1))
	draw_line(Vector2(0, size.y / 2.0), Vector2(size.x, size.y / 2.0), Color(0, 0, 0, 0.6), 2.0)
