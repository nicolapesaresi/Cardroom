# Briscola models

The best network of each agent, copied out of `runs/` (which is not versioned). Paths in agent
specs are repo-relative. Every net reads the observation from `briscola::env::encoding`; a change
to the encoding makes them stale.

| file | agent | source run | sha256 (first 12) |
|---|---|---|---|
| `rebel_mw05.onnx` | ReBeL value net (public belief states), margin weight 0.5, gen 435 | `runs/rebel_pair_mw05/onnx/gen_0435.onnx` | `b040dbb0684c` |
| `az_mlp_s_mw05.onnx` | AlphaZero-ISMCTS net, margin weight 0.5 | `runs/az_mlp_s_mw05/best_r2.onnx` | `b70d32d3f8d7` |
| `az_mlp_s_mw005.onnx` | AlphaZero-ISMCTS net, margin weight 0.05 | `runs/az_mlp_s_mw005/best_r2.onnx` | `c791cb6af5dd` |
| `belief_B_mw05_tf.onnx` | belief net B (transformer_s), trained on games of `az_mlp_s_mw05` | `runs/belief_B_mw05_tf/best.onnx` | `900d52458682` |
| `belief_B_mw005_tf.onnx` | belief net B, trained on games of `az_mlp_s_mw005` | `runs/belief_B_mw005_tf/best.onnx` | `d19f95d2538c` |
| `dmc_mlp_s_long_mw005.onnx` | Deep Monte Carlo, best DMC (AZ training yardstick) | `runs/yardsticks/` | `61e01c9f52b8` |
| `dmc_transformer_s_mw05.onnx` | Deep Monte Carlo, transformer variant | `runs/yardsticks/` | `449092509b2a` |

`best_r2` is the best checkpoint of the second AZ training round. The B nets were trained offline
on 100k self-play games of the matching AZ net (`briscola.train.belief_data` + `briscola.train.belief`).

## Agent specs

| agent | spec |
|---|---|
| **ReBeL** (strongest agent) | `rebel:models/briscola/rebel_mw05.onnx:100:mw=0.5` (Godot adds `:t=4`: 4 network threads) |
| AZ + B + keyed (best AZ) | `az:models/briscola/az_mlp_s_mw05.onnx:800:mw=0.5:belief=models/briscola/belief_B_mw05_tf.onnx:keyed` |
| AZ + B | `az:models/briscola/az_mlp_s_mw05.onnx:800:mw=0.5:belief=models/briscola/belief_B_mw05_tf.onnx` |
| AZ | `az:models/briscola/az_mlp_s_mw05.onnx:800:mw=0.5` |
| DMC | `net:models/briscola/dmc_mlp_s_long_mw005.onnx` |
| ISMCTS (no model) | `ismcts:30000` |
| rule bot (no model) | `bot` |

Pair each AZ net with the B net of the same margin weight (`mw05` ↔ `mw05`).

## Ranking (2026-12-26)

`runs/ladder_final/`: 1000 paired deals per match, seed 31000; row player's score vs column
player (± about 0.008). Elo: Bradley–Terry, bot = 0. ReBeL searches to the end of the game
from trick 17 (exact endgame).

| | Elo | rebel | az_keyed_B | ismcts | bot | random |
|---|---|---|---|---|---|---|
| **rebel** | +151 |  | 0.543 | 0.547 | 0.694 | 0.944 |
| **az_keyed_B** | +128 | 0.457 |  | 0.528 | 0.711 | 0.923 |
| **ismcts** | +116 | 0.453 | 0.472 |  | 0.651 | 0.946 |
| **bot** | 0 | 0.306 | 0.289 | 0.349 |  | 0.879 |
| **random** | −337 | 0.056 | 0.077 | 0.054 | 0.121 |  |

ReBeL averages ~0.4 s per move (up to ~1.7 s in the first tricks) with 4 network threads.

## Ranking (2026-12-16)

`runs/ladder_recap/`: 400 paired deals per match, seed 16000; row player's score vs column player
(± about 0.013). Elo: Bradley–Terry, bot = 0. `cheat_hand` is ISMCTS that sees the opponent's
hand (a ceiling, not a real agent).

| | Elo | cheat_hand | az_keyed_B | ismcts | az_B | dmc | az | bot |
|---|---|---|---|---|---|---|---|---|
| **cheat_hand** | +325 |  | 0.737 | 0.744 | 0.774 | 0.750 | 0.766 | 0.880 |
| **az_keyed_B** | +149 | 0.263 |  | 0.496 | 0.559 | 0.536 | 0.553 | 0.714 |
| **ismcts** | +127 | 0.256 | 0.504 |  | 0.515 | 0.513 | 0.497 | 0.624 |
| **az_B** | +125 | 0.226 | 0.441 | 0.485 |  | 0.509 | 0.531 | 0.699 |
| **dmc** | +120 | 0.250 | 0.464 | 0.487 | 0.491 |  | 0.506 | 0.647 |
| **az** | +119 | 0.234 | 0.447 | 0.503 | 0.469 | 0.494 |  | 0.684 |
| **bot** | 0 | 0.120 | 0.286 | 0.376 | 0.301 | 0.353 | 0.316 |  |

AZ + B + keyed beats the AZ family and DMC but only ties ISMCTS; 16× the simulations doesn't
change that (`runs/ladder_budget/`).
