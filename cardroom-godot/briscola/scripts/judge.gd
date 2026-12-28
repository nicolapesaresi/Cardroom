class_name Judge
extends RefCounted
## Grades moves from Donatello's analysis (`AnalyzerNode`). A move is judged by the win chance it gives
## away against the best card in hand, as its player could know it then; not by whether Donatello
## would have picked it, since several cards are often equally good.

# Score points (0-100) lost from which a move gets each label, worst first.
const LABELS := [
	{"name": "blunder", "plural": "blunders", "mark": "??", "from": 10.0, "color": Color(1.0, 0.4, 0.4)},
	{"name": "mistake", "plural": "mistakes", "mark": "?", "from": 5.0, "color": Color(1.0, 0.65, 0.3)},
	{"name": "inaccuracy", "plural": "inaccuracies", "mark": "?!", "from": 2.0, "color": Color(1.0, 0.9, 0.45)},
]


## Score lost by playing `code` (0 for the best card or the only one).
static func loss(decision: Dictionary, code: String) -> float:
	var best := -INF
	var played := -INF
	for card in decision["cards"]:
		best = maxf(best, card["result"])
		if card["code"] == code:
			played = card["result"]
	return maxf(best - played, 0.0)


## The label for a loss, {} if the move is fine.
static func label(lost: float) -> Dictionary:
	for l in LABELS:
		if lost >= l["from"]:
			return l
	return {}


## "2 mistakes, 1 inaccuracy; −1.3% a move" over the real choices of `seat`.
static func summary(decisions: Dictionary, plays: Array, seat: int) -> String:
	var counts := {}
	var total := 0.0
	var n := 0
	for ply in decisions:
		var d: Dictionary = decisions[ply]
		if d["actor"] != seat or ply >= plays.size() or d["cards"].size() < 2:
			continue
		var lost := loss(d, plays[ply]["code"])
		total += lost
		n += 1
		var l := label(lost)
		if l:
			counts[l["name"]] = counts.get(l["name"], 0) + 1
	if n == 0:
		return ""
	var parts := []
	for l in LABELS:
		var c: int = counts.get(l["name"], 0)
		if c > 0:
			parts.append("%d %s" % [c, l["name"] if c == 1 else l["plural"]])
	return "%s; −%.1f%% a move" % ["no errors" if parts.is_empty() else ", ".join(parts), total / n]


## How often Donatello would play a card, in words.
static func habit(frequency: float) -> String:
	if frequency < 0.005:
		return "never plays it"
	if frequency > 0.995:
		return "always plays it"
	return "plays it %d%%" % roundi(100.0 * frequency)
