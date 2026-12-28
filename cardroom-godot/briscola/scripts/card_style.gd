class_name CardStyle
extends RefCounted
## The pictures cards are drawn with: a folder of `assets/cards` with the 40 cards and their
## back, all of one size. Game and agents only know codes such as "ori_1"; French pictures have
## French names ("diamonds_ace"), and which card stands for which is decided here.

const FOLDER := "res://assets/cards/%s/%s.png"
const STYLES := ["Bergamasche", "Napoletane", "French"]
const FRENCH_SUITS := {"ori": "diamonds", "coppe": "hearts", "spade": "spades", "bastoni": "clubs"}
const FRENCH_NUMBERS := {"1": "ace", "8": "jack", "9": "queen", "10": "king"}  # the others keep theirs

static var current: String = STYLES[0]:
	set(value):
		if value != current:
			current = value
			_pictures.clear()

static var _pictures := {}  # code -> Texture2D: kept here, or they are freed before being drawn


static func picture(code: String) -> Texture2D:
	if not _pictures.has(code):
		_pictures[code] = load_picture(current, code)
	return _pictures[code]


## A picture of any style, for a preview: whoever asks keeps it.
static func load_picture(style: String, code: String) -> Texture2D:
	return load(FOLDER % [style.to_lower(), _file(style, code)])


## The picture's name for a code, or for "retro".
static func _file(style: String, code: String) -> String:
	if style != "French":
		return code
	if code == "retro":
		return "back"
	var parts := code.split("_")
	return "%s_%s" % [FRENCH_SUITS[parts[0]], FRENCH_NUMBERS.get(parts[1], parts[1])]


static func back() -> Texture2D:
	return picture("retro")


## Width / height of a card.
static func ratio() -> float:
	return back().get_size().aspect()


## What a suit is called on these cards: "ori", or "diamonds".
static func suit_name(suit: String) -> String:
	return FRENCH_SUITS[suit] if current == "French" else suit


## "A ori" for "ori_1"; "K diamonds" for "ori_10" on French cards.
static func card_name(code: String) -> String:
	var parts := code.split("_")
	var number := "A" if parts[1] == "1" else parts[1]
	if current == "French" and FRENCH_NUMBERS.has(parts[1]):
		number = FRENCH_NUMBERS[parts[1]].left(1).to_upper()
	return "%s %s" % [number, suit_name(parts[0])]
