class_name CardTracker
extends Control
## All 40 cards, trumps first and strongest first: which are gone (dimmed, with the colour of
## who took them), in a hand, on the table or still out.

const ORDER := [1, 3, 10, 9, 8, 7, 6, 5, 4, 2]  # card numbers by strength
const SUITS := ["ori", "coppe", "spade", "bastoni"]
const GAP := 4.0
const COLORS := [Color(0.4, 0.75, 1.0), Color(1.0, 0.42, 0.36)]  # you, the opponent
const TABLE := Color(0.96, 0.8, 0.35)

var show_opponent := false
var show_deck := false  # number the cards by when they are drawn

var beliefs := {}  # code -> probability that `holder` has it in hand, shown on the card
var holder := 1

var _cards := {}  # code -> {where: "hand" | "table" | "gone" | "out", seat, draw}
var _trump := "ori"
var _pictures := {}  # code -> Texture2D: kept here, or they are freed before being drawn


func _ready() -> void:
	texture_filter = TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
	tooltip_text = "Outlined: in the hand below (blue), in the one above (red) or on the table (yellow).\nDimmed: gone; the line shows who took it."
	for suit in SUITS:
		for number in ORDER:
			var code := "%s_%d" % [suit, number]
			_pictures[code] = load(BriscolaCard.PICTURES % code)


func show_state(state: Dictionary) -> void:
	_trump = state["trump_card"]["suit"]
	_cards = where_is_everything(state, show_opponent)
	queue_redraw()


## Where each card is, as seen from seat 0 (plus the opponent's hand with `opponent_too`).
static func where_is_everything(state: Dictionary, opponent_too: bool) -> Dictionary:
	var out := {}
	for suit in SUITS:
		for number in ORDER:
			out["%s_%d" % [suit, number]] = {"where": "out", "seat": -1, "draw": 0}
	var played: Array = state["played_cards_history"]
	var seats: PackedInt32Array = state["turn_history"]
	for i in played.size():
		var trick := i - i % 2
		if trick + 1 >= played.size():
			out[played[i]["code"]].merge({"where": "table", "seat": seats[i]}, true)
			continue
		# the winner of a trick leads the next one
		var winner: int = seats[trick + 2] if trick + 2 < seats.size() else state["current_player_idx"]
		out[played[i]["code"]].merge({"where": "gone", "seat": winner}, true)
	for card in state["players"][0]["hand"]:
		out[card["code"]].merge({"where": "hand", "seat": 0}, true)
	# with the deck empty, what you have not seen is in the opponent's hand
	if opponent_too or state["deck_size"] == 0:
		for card in state["players"][1]["hand"]:
			out[card["code"]].merge({"where": "hand", "seat": 1}, true)
	var deck: Array = state["deck"]
	for i in deck.size():
		out[deck[i]["code"]]["draw"] = deck.size() - i
	return out


func _get_minimum_size() -> Vector2:
	return Vector2(0, 236)


func _draw() -> void:
	if _cards.is_empty():
		return
	var h := (size.y - 3 * GAP) / 4.0
	var w := minf(h * BriscolaCard.RATIO, (size.x - 9 * GAP) / 10.0)
	var step := (size.x - w) / 9.0
	var suits := SUITS.duplicate()
	suits.erase(_trump)
	suits.push_front(_trump)
	var font := get_theme_default_font()
	for row in 4:
		for col in 10:
			var code := "%s_%d" % [suits[row], ORDER[col]]
			var card: Dictionary = _cards[code]
			var rect := Rect2(col * step, row * (h + GAP), w, h)
			var gone: bool = card["where"] == "gone"
			if card["where"] in ["hand", "table"]:
				draw_rect(rect.grow(2.5), TABLE if card["where"] == "table" else COLORS[card["seat"]])
			draw_texture_rect(_pictures[code], rect, false, Color(1, 1, 1, 0.22 if gone else 1.0))
			if gone:
				draw_rect(Rect2(rect.position + Vector2(0, h - 4), Vector2(w, 4)), COLORS[card["seat"]])
			var tag_text := ""
			var tag_color := Color(0, 0, 0, 0.75)
			if show_deck and card["draw"] > 0:
				tag_text = str(card["draw"])
			elif beliefs.get(code, 0.0) >= 0.005 and not gone:
				tag_text = "%d%%" % roundi(100.0 * beliefs[code])
				tag_color = Color(COLORS[holder].darkened(0.6), 0.9)
			if tag_text != "":
				var tag := Rect2(rect.position + Vector2(0, h - 17), Vector2(w, 17))
				draw_rect(tag, tag_color)
				draw_string(font, tag.position + Vector2(0, 13), tag_text, HORIZONTAL_ALIGNMENT_CENTER, w, 12)
