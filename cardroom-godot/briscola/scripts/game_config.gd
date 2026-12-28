extends Node
## Player settings, remembered between launches, and the agents to play against.

const DONATELLO := "Donatello"  # our best agent: ReBeL
const AZ := "AlphaZero"
const DMC := "DMC"
const ISMCTS := "ISMCTS"
const MCTS := "MCTS"
const BOT := "Bot"
const RANDOM := "Random"
const AGENTS := [DONATELLO, AZ, DMC, ISMCTS, MCTS, BOT, RANDOM]

# Network models (repo `models/briscola/`, see its README). Paths are outside the project:
# fine when playing from the editor / `make play`, not in an exported game yet.
const MODELS := "res://../models/briscola/"
const AZ_NET := "az_mlp_s_mw05.onnx"
const AZ_BELIEF := "belief_B_mw05_tf.onnx"  # belief net B trained on AZ_NET's games
const DMC_NET := "dmc_mlp_s_long_mw005.onnx"
const REBEL_NET := "rebel_mw05.onnx"  # ReBeL value net (strongest agent, see the README)

# ReBeL: CFR iterations per search (as evaluated) and network threads (one game at a time).
# About 0.4 s per move on average, up to ~1.7 s in the first tricks (M5 Pro).
const REBEL_ITERATIONS := 100
const REBEL_THREADS := 4

const SPEEDS := {"Slow": 0.6, "Normal": 1.0, "Fast": 2.0}

const ISMCTS_DEFAULTS := {
	"use_time": true,      # budget: time per move (true) or iterations per move
	"time_ms": 1000,
	"iterations": 5000,
	"bot_rollout": false,  # random playouts (unbiased); Bot-rule playouts for comparison only
	"exploration": 0.7,
	"threads": 1,
}
# The defaults are the best evaluated AlphaZero agent (models/briscola/README.md).
const AZ_DEFAULTS := {
	"simulations": 800,
	"belief": true,  # sample the opponent's hand from belief net B
	"keyed": true,   # opponent statistics per hand it holds
}

var path := "user://settings.cfg"

var opponent := DONATELLO
var bottom := ""  # who plays the bottom seat: "" for you, else an agent (a match to watch)
var speed := "Normal"
var cards: String = CardStyle.STYLES[0]
var show_points := false
var show_remaining := false  # all the cards, the gone ones dimmed, with the mouse on the deck
var show_last_trick := true  # with the mouse on the pile of who took it
var analysis := true  # in the lab
var ismcts := ISMCTS_DEFAULTS.duplicate()
var az := AZ_DEFAULTS.duplicate()


func _ready() -> void:
	load_settings()


func load_settings() -> void:
	var file := ConfigFile.new()
	if file.load(path) != OK:
		return  # first launch: keep the defaults
	opponent = file.get_value("play", "opponent", opponent)
	if opponent not in AGENTS:
		opponent = DONATELLO
	bottom = file.get_value("play", "bottom", bottom)
	if bottom not in AGENTS:
		bottom = ""
	speed = file.get_value("play", "speed", speed)
	if speed not in SPEEDS:
		speed = "Normal"
	cards = file.get_value("play", "cards", cards)
	if cards not in CardStyle.STYLES:
		cards = CardStyle.STYLES[0]
	show_points = file.get_value("play", "show_points", show_points)
	show_remaining = file.get_value("play", "show_remaining", show_remaining)
	show_last_trick = file.get_value("play", "show_last_trick", show_last_trick)
	analysis = file.get_value("lab", "analysis", analysis)
	for key in ismcts:
		ismcts[key] = file.get_value("ismcts", key, ismcts[key])
	for key in az:
		az[key] = file.get_value("az", key, az[key])


func save_settings() -> void:
	var file := ConfigFile.new()
	file.set_value("play", "opponent", opponent)
	file.set_value("play", "bottom", bottom)
	file.set_value("play", "speed", speed)
	file.set_value("play", "cards", cards)
	file.set_value("play", "show_points", show_points)
	file.set_value("play", "show_remaining", show_remaining)
	file.set_value("play", "show_last_trick", show_last_trick)
	file.set_value("lab", "analysis", analysis)
	for key in ismcts:
		file.set_value("ismcts", key, ismcts[key])
	for key in az:
		file.set_value("az", key, az[key])
	var err := file.save(path)
	if err != OK:
		push_error("Settings not saved: %s" % error_string(err))


## The settings of an agent worth keeping with a saved game ({} if it has none).
func agent_settings(agent: String) -> Dictionary:
	match agent:
		DONATELLO:
			return {"net": REBEL_NET, "iterations": REBEL_ITERATIONS}
		AZ:
			return az.duplicate()
		ISMCTS:
			return ismcts.duplicate()
	return {}


## Agent spec (`briscola::agents::spec`).
func agent_spec(agent: String) -> String:
	match agent:
		DONATELLO:
			return "rebel:%s:%d:mw=0.5:t=%d" % [_model(REBEL_NET), REBEL_ITERATIONS, REBEL_THREADS]
		AZ:
			var spec := "az:%s:%d:mw=0.5" % [_model(AZ_NET), az.simulations]
			if az.belief:
				spec += ":belief=" + _model(AZ_BELIEF)
			if az.keyed:
				spec += ":keyed"
			return spec
		DMC:
			return "net:" + _model(DMC_NET)
		ISMCTS:
			var budget := ("%dms" % ismcts.time_ms) if ismcts.use_time else str(ismcts.iterations)
			return "%s:%s:c=%s:t=%d" % ["ismcts-bot" if ismcts.bot_rollout else "ismcts", budget, ismcts.exploration, ismcts.threads]
	return agent.to_lower()


## Whether `player` ({agent, settings} of a game) is the agent that does the lab's analysis,
## under its own name or as a ladder player.
func is_donatello(player: Dictionary) -> bool:
	if player == {"agent": DONATELLO, "settings": agent_settings(DONATELLO)}:
		return true
	var spec: PackedStringArray = str(player["settings"].get("spec", "")).split(":") if player.has("settings") else PackedStringArray()
	if spec.size() != 4 or spec[0] != "rebel" or spec[2] != str(REBEL_ITERATIONS) or spec[3] != "mw=0.5":
		return false
	var file := spec[1] if spec[1].is_absolute_path() else LadderStore.repo().path_join(spec[1])
	return FileAccess.file_exists(file) and FileAccess.get_md5(file) == FileAccess.get_md5(analysis_model())


## The agent closest to a player of a game: itself or, for a ladder player, the same kind
## with this game's settings. "" for a human.
func agent_like(player: Dictionary) -> String:
	if player["agent"] in AGENTS:
		return player["agent"]
	var kind: String = str(player.get("settings", {}).get("spec", "")).get_slice(":", 0)
	return {"rebel": DONATELLO, "az": AZ, "net": DMC, "ismcts": ISMCTS, "ismcts-bot": ISMCTS, "mcts": MCTS, "bot": BOT, "random": RANDOM}.get(kind, "")


## The value network behind the lab's analysis: Donatello's own.
func analysis_model() -> String:
	return _model(REBEL_NET)


func _model(file: String) -> String:
	return ProjectSettings.globalize_path(MODELS + file).simplify_path()
