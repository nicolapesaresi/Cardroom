class_name BriscolaCard
extends Control
## One card picture. The table owns its place; `position` is kept so that the card's centre
## is where the table asked for it.

signal clicked(code: String)

const PICTURES := "res://assets/cards/bergamasche/%s.png"
const BACK := preload("res://assets/cards/bergamasche/retro.png")
const RATIO := 608.0 / 1096.0  # width / height of the pictures
const LIFT := 0.12  # how far a playable card rises under the mouse (of its height)

var code: String  # e.g. "ori_1"
var face_up := false
var playable := false:
	set(value):
		playable = value
		mouse_default_cursor_shape = CURSOR_POINTING_HAND if value else CURSOR_ARROW
		_lift(value and _hovered)

var marked := false:  # outlined
	set(value):
		marked = value
		queue_redraw()

## Two lines beside the card, the first one larger ([] for none), above it or below.
var note := []:
	set(value):
		note = value
		_note.visible = not value.is_empty()
		if value:
			_note_big.text = value[0]
			_note_small.text = value[1]
var note_above := true

var _lifted := 0.0:  # 0..1, risen under the mouse
	set(value):
		_lifted = value
		picture.position.y = -LIFT * size.y * value
		queue_redraw()
var _flying := 0.0:  # 0..1, off the table on its way somewhere
	set(value):
		_flying = value
		queue_redraw()
var _note := VBoxContainer.new()
var _note_big := Label.new()
var _note_small := Label.new()
var _hovered := false
var _move: Tween
var _flip: Tween
var _hover: Tween
@onready var picture: TextureRect = $Picture


func setup(card_code: String, up: bool, height: float) -> void:
	code = card_code
	face_up = up
	resize_to(height)
	_show_side()


func _ready() -> void:
	_note.mouse_filter = MOUSE_FILTER_IGNORE
	_note.add_theme_constant_override("separation", -5)
	_note.visible = not note.is_empty()
	for label in [_note_big, _note_small]:
		label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		label.mouse_filter = MOUSE_FILTER_IGNORE
		_note.add_child(label)
	_note_big.add_theme_font_size_override("font_size", 16)
	_note_small.add_theme_font_size_override("font_size", 12)
	_note_small.modulate.a = 0.75
	add_child(_note)
	mouse_entered.connect(func(): _hovered = true; _lift(playable))
	mouse_exited.connect(func(): _hovered = false; _lift(false))
	_show_side()


func _draw() -> void:
	draw_shadow(self, Rect2(picture.position, size), rotation, maxf(_lifted, _flying))
	if marked:
		var box := StyleBoxFlat.new()
		box.bg_color = BriscolaTable.GOLD
		box.set_corner_radius_all(10)
		draw_style_box(box, Rect2(Vector2.ZERO, size).grow(5.0))


## Draws the shadow of a card at `rect` on `canvas`, itself turned by `angle`: the light always
## comes from above. `height` over the table: 0 (lying on it) to 1.
static func draw_shadow(canvas: CanvasItem, rect: Rect2, angle: float, height := 0.0, alpha := 0.35) -> void:
	var unit := minf(rect.size.x, rect.size.y) / 100.0
	var box := StyleBoxFlat.new()
	box.set_corner_radius_all(roundi(6.0 * unit))
	box.bg_color = Color.TRANSPARENT  # without a centre the shadow would be hollow too
	box.shadow_color = Color(0, 0, 0, alpha * lerpf(1.0, 0.8, height))
	box.shadow_size = roundi(lerpf(5.0, 14.0, height) * unit)
	rect.position += (Vector2(1.0, 3.0) * lerpf(1.0, 4.0, height) * unit).rotated(-angle)
	canvas.draw_style_box(box, rect)


func resize_to(height: float) -> void:
	size = Vector2(height * RATIO, height)
	pivot_offset = size / 2.0
	_note.size = Vector2(size.x + 20.0, 40.0)
	_note.position = Vector2(-10.0, -46.0 if note_above else size.y + 6.0)


## Moves the card's centre to `center`, at once if `duration` is 0. `raised`: off the table on
## the way, which its shadow shows; otherwise it just slides.
func move_to(center: Vector2, degrees: float, duration: float, delay := 0.0, raised := false) -> void:
	if _move:
		_move.kill()
	_flying = 0.0
	if duration <= 0.0:
		position = center - size / 2.0
		rotation_degrees = degrees
		return
	_move = create_tween().set_parallel(true).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_OUT)
	_move.tween_property(self, "position", center - size / 2.0, duration).set_delay(delay)
	_move.tween_property(self, "rotation_degrees", degrees, duration).set_delay(delay)
	if raised and not position.is_equal_approx(center - size / 2.0):
		_move.tween_method(func(t: float): _flying = sin(PI * t), 0.0, 1.0, duration).set_delay(delay)


func turn(up: bool, duration: float, delay := 0.0) -> void:
	if up == face_up:
		return
	face_up = up
	if _flip:
		_flip.kill()
		scale.x = 1.0
	if duration <= 0.0:
		_show_side()
		return
	_flip = create_tween()
	_flip.tween_property(self, "scale:x", 0.0, duration / 2.0).set_delay(delay)
	_flip.tween_callback(_show_side)
	_flip.tween_property(self, "scale:x", 1.0, duration / 2.0)


func _show_side() -> void:
	if picture:
		picture.texture = load(PICTURES % code) if face_up else BACK


func _lift(up: bool) -> void:
	if not picture:
		return
	if _hover:
		_hover.kill()
	_hover = create_tween()
	_hover.tween_property(self, "_lifted", 1.0 if up else 0.0, 0.1)


func _gui_input(event: InputEvent) -> void:
	if playable and event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT and event.pressed:
		accept_event()
		clicked.emit(code)
