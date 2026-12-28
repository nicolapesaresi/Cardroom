extends PanelContainer
## What the button next to the cog opens: a few cards and the back of every style. A click on
## one puts it on the table at once.

signal changed

const SAMPLE := ["retro", "ori_1", "coppe_9", "spade_3", "bastoni_10"]
const HEIGHT := 132.0  # of a card
const PADDING := Vector2(14, 10)

var _rows := {}  # style -> its button


func _ready() -> void:
	visibility_changed.connect(_open)


## The pictures are only loaded when first wanted.
func _open() -> void:
	if not visible:
		return
	if _rows.is_empty():
		_build()
	_mark()


func _build() -> void:
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 12)
	add_child(box)
	var head := HBoxContainer.new()
	box.add_child(head)
	var title := Label.new()
	title.text = "Cards"
	title.size_flags_horizontal = SIZE_EXPAND_FILL
	title.add_theme_font_size_override("font_size", 22)
	head.add_child(title)
	var close := Button.new()
	close.text = "Close"
	close.pressed.connect(hide)
	head.add_child(close)
	for style in CardStyle.STYLES:
		_rows[style] = _row(style)
		box.add_child(_rows[style])
		# a button does not grow with what is in it, and sizes are only known in the tree
		_rows[style].custom_minimum_size = _rows[style].get_child(0).get_combined_minimum_size() + 2.0 * PADDING


func _row(style: String) -> Button:
	var button := Button.new()
	button.toggle_mode = true
	button.focus_mode = FOCUS_NONE
	button.add_theme_stylebox_override("hover_pressed", get_theme_stylebox("pressed", "Button"))
	button.pressed.connect(choose.bind(style))
	var row := HBoxContainer.new()
	row.mouse_filter = MOUSE_FILTER_IGNORE
	row.position = PADDING
	row.add_theme_constant_override("separation", 10)
	button.add_child(row)
	var label := Label.new()
	label.name = "Style"
	label.text = style
	label.custom_minimum_size.x = 130
	row.add_child(label)
	for code in SAMPLE:
		var picture := TextureRect.new()
		picture.texture = CardStyle.load_picture(style, code)
		picture.texture_filter = TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
		picture.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
		picture.custom_minimum_size = Vector2(HEIGHT * picture.texture.get_size().aspect(), HEIGHT)
		picture.mouse_filter = MOUSE_FILTER_IGNORE
		row.add_child(picture)
	return button


func choose(style: String) -> void:
	GameConfig.cards = style
	GameConfig.save_settings()
	_mark()
	changed.emit()


## Shows which style is in use.
func _mark() -> void:
	for style in _rows:
		var used: bool = style == GameConfig.cards
		_rows[style].set_pressed_no_signal(used)
		_rows[style].get_child(0).get_node("Style").modulate = BriscolaTable.GOLD if used else Color.WHITE
