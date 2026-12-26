extends Node

const HUMAN := "Human"
const RANDOM := "Random"
const BOT := "Bot"
const MCTS := "MCTS"
const ISMCTS := "ISMCTS"
const AZ := "AlphaZero"
const DMC := "DMC"
const REBEL := "ReBeL"
const AGENTS := [HUMAN, RANDOM, BOT, MCTS, ISMCTS, AZ, DMC, REBEL]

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

var p0_agent: String = HUMAN
var p1_agent: String = RANDOM

# ISMCTS parameters, one set per player (set from the menu).
const ISMCTS_DEFAULTS := {
	"use_time": true,      # budget: time per move (true) or iterations per move
	"time_ms": 1000,
	"iterations": 5000,
	"bot_rollout": false,  # random playouts (unbiased); Bot-rule playouts for comparison only
	"exploration": 0.7,
	"threads": 1,
}
var ismcts_settings: Array = [ISMCTS_DEFAULTS.duplicate(), ISMCTS_DEFAULTS.duplicate()]

# AlphaZero parameters, one set per player. The defaults are the best evaluated agent
# (about 60 ms per move on an M5 Pro; models/briscola/README.md).
const AZ_DEFAULTS := {
	"simulations": 800,
	"belief": true,  # sample the opponent's hand from belief net B
	"keyed": true,   # opponent statistics per hand it holds
}
var az_settings: Array = [AZ_DEFAULTS.duplicate(), AZ_DEFAULTS.duplicate()]


## Agent spec (`briscola::agents::spec`) of a network agent, "" for the others.
func network_spec(player: int) -> String:
	var agent: String = [p0_agent, p1_agent][player]
	match agent:
		AZ:
			var s: Dictionary = az_settings[player]
			var spec := "az:%s:%d:mw=0.5" % [_model(AZ_NET), s.simulations]
			if s.belief:
				spec += ":belief=" + _model(AZ_BELIEF)
			if s.keyed:
				spec += ":keyed"
			return spec
		DMC:
			return "net:" + _model(DMC_NET)
		REBEL:
			return "rebel:%s:%d:mw=0.5:t=%d" % [_model(REBEL_NET), REBEL_ITERATIONS, REBEL_THREADS]
	return ""


func _model(file: String) -> String:
	return ProjectSettings.globalize_path(MODELS + file).simplify_path()


func agent_label(player: int) -> String:
	var agent: String = [p0_agent, p1_agent][player]
	if agent == AZ:
		var a: Dictionary = az_settings[player]
		var extras := []
		if a.belief:
			extras.append("beliefs")
		if a.keyed:
			extras.append("keyed")
		return "AlphaZero (%d sims%s)" % [a.simulations, "" if extras.is_empty() else ", " + ", ".join(extras)]
	if agent == REBEL:
		return "ReBeL (%d iterations)" % REBEL_ITERATIONS
	if agent != ISMCTS:
		return agent
	var s: Dictionary = ismcts_settings[player]
	var budget := ("%d ms" % s.time_ms) if s.use_time else ("%d it" % s.iterations)
	return "ISMCTS (%s, %s)" % [budget, "bot" if s.bot_rollout else "random"]
