extends Node

const HUMAN := "Human"
const RANDOM := "Random"
const BOT := "Bot"
const MCTS := "MCTS"
const ISMCTS := "ISMCTS"
const AGENTS := [HUMAN, RANDOM, BOT, MCTS, ISMCTS]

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


func agent_label(player: int) -> String:
	var agent: String = [p0_agent, p1_agent][player]
	if agent != ISMCTS:
		return agent
	var s: Dictionary = ismcts_settings[player]
	var budget := ("%d ms" % s.time_ms) if s.use_time else ("%d it" % s.iterations)
	return "ISMCTS (%s, %s)" % [budget, "bot" if s.bot_rollout else "random"]
