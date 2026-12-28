<div align="center">

<img src="cardroom-godot/icon.svg" alt="Cardroom icon" width="160">

# Cardroom

**Classic Italian card games, and AI agents to play against.**

[![Rust 1.94+](https://img.shields.io/badge/Rust-1.94%2B-B7410E?logo=rust&logoColor=white)](https://rustup.rs)
[![Godot 4.6+](https://img.shields.io/badge/Godot-4.6%2B-478CBF?logo=godotengine&logoColor=white)](https://godotengine.org/download)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](cardroom-python/pyproject.toml)


</div>

The game environment and agents are implemented in Rust, while the playing interface is made in Godot.

## Installation and setup

To run the game you will need:
- **Rust 1.94 or newer** (`rustc` and `cargo`), from [rustup.rs](https://rustup.rs); update an older install with `rustup update`.
- **Godot 4.6 or newer**, from [godotengine.org](https://godotengine.org/download).
- **[uv](https://docs.astral.sh/uv/)**, which manages the Python environment. The network agents (Donatello, AlphaZero, DMC) and the lab analysis use the ONNX Runtime library installed there.

To run the game with a `make` command, without opening the editor, you will need to expose Godot to the terminal in the following way:

- **macOS**
  - Make sure you moved the Godot app to `/Applications`.
  - Add the Godot binary to your PATH so the Makefile can find it, by adding this line to your `~/.zshrc`:
    ```bash
    export PATH="/Applications/Godot.app/Contents/MacOS:$PATH"
    ```
  - Reload the terminal:
    ```bash
    source ~/.zshrc
    ```
- **Linux**
  - Symlink the binary:
    ```bash
    sudo ln -s /path/to/Godot /usr/local/bin/godot
    ```

Clone the repository and enter the directory:
```bash
git clone https://github.com/nicolapesaresi/Cardroom.git
cd Cardroom
```
Set up the Python environment (needed once; it also builds the Rust bindings):
```bash
make python
```
To run the game, enter:
```bash
make play
```
Without `make python` the network agents can't play, including the default opponent, Donatello; the other agents can still be picked in the settings.

### Development

You can compile the rust codebase in development mode from the root folder with:
```bash
make build
```
Other useful targets:
```bash
make test          # Rust and Python test suites
make smoke         # play whole games headless through the Godot scene
make hooks         # install the git pre-commit hook (strips notebook outputs)
make tensorboard   # live training dashboards for the runs under runs/
make report        # compare training runs, e.g. make report RUNS="runs/dmc_*"
```
Alternatively, you can enter the game subfolder and run the main script to play via text in the terminal or run other scripts.
```bash
cd cardroom/briscola
cargo build                            # compile in debug mode
cargo run                              # compile and run main.rs
cargo run --example play_n_games -- bot random 100   # run N games between two agents
cargo run --release --example benchmark -- bot mcts 100         # paired-deal benchmark (summary)
cargo run --release --example benchmark -- bot mcts 100 --csv   # same, per-trick CSV on stdout
cargo run --release --example endgame_eval -- mcts 500          # grade endgame play vs exact minimax
```
Agents that need no model: `human`, `bot`, `random`, `mcts` (flat Monte Carlo) and `ismcts` (Information Set MCTS). Give the tree searches a budget with `mcts:<N>` / `ismcts:<N>` (N iterations per move) or `mcts:<N>ms` / `ismcts:<N>ms` (N milliseconds per move), e.g. `benchmark -- ismcts:100ms mcts:100ms 1000`. Benchmarks and endgame evaluation run in parallel on all cores; pass `--threads N` to limit them. Building with `--no-default-features` drops the `parallel` feature (rayon) and runs everything on one thread, e.g. for targets without threads. Search settings go in the spec too, e.g. `mcts:1000:c=0.5` for the exploration constant; for parameters without a spec option (e.g. MCTS tie tolerance), edit and run the `play_n_games_custom` / `benchmark_custom` examples.

The network agents `net:` (DMC), `az:` (AlphaZero) and `rebel:` (ReBeL, called Donatello in the game) also need the `onnx` feature, the ONNX Runtime library and a model. After `make python`, from the root folder:
```bash
export ORT_DYLIB_PATH=$(make -s ort-path)
cargo run --release --manifest-path cardroom/briscola/Cargo.toml --features onnx --example benchmark -- rebel:models/briscola/rebel_mw05.onnx:100:mw=0.5 bot 100
```
The available models, their full agent specs and their ranking are in [models/briscola/README.md](models/briscola/README.md).

### Analysis

Benchmark results can be analysed in the notebook under `cardroom-python/briscola/notebooks/`, which runs the Rust benchmark and loads its CSV output. Its dependencies are installed by `make python`.
