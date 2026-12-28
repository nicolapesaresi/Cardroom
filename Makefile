CARDROOM_RUST_ROOT := ./cardroom
CARDROOM_GODOT_ROOT := ./cardroom-godot

# compile the rust codebase
build:
	cd $(CARDROOM_RUST_ROOT) && cargo build

# release the rust codebase
release:
	cd $(CARDROOM_RUST_ROOT) && cargo build --release

# import godot assets (textures, scenes) into the .godot cache
import: build
	mkdir -p $(CARDROOM_GODOT_ROOT)/.godot
	echo "res://cardroom.gdextension" > $(CARDROOM_GODOT_ROOT)/.godot/extension_list.cfg
	godot --headless --path $(CARDROOM_GODOT_ROOT) --import

# run the godot game local without exporting; the network agents (AlphaZero, DMC, ReBeL) load
# ONNX Runtime from ORT_DYLIB_PATH (the onnxruntime Python package's library, see ort-path)
play: import
	ORT_DYLIB_PATH="$${ORT_DYLIB_PATH:-$$($(MAKE) -s ort-path)}" godot --path $(CARDROOM_GODOT_ROOT)

# play whole games headless through the real scene and check the saved files
smoke: import
	ORT_DYLIB_PATH="$${ORT_DYLIB_PATH:-$$($(MAKE) -s ort-path)}" godot --headless --path $(CARDROOM_GODOT_ROOT) res://briscola/scenes/smoke.tscn
CARDROOM_PYTHON_ROOT := ./cardroom-python

# build the Rust python bindings (module `cardroom`) and install the python env
python:
	cd $(CARDROOM_PYTHON_ROOT) && uv sync --all-groups

# install the git pre-commit hook (strips notebook outputs); the hook is shared by all worktrees,
# so branches without a .pre-commit-config.yaml are skipped instead of failing
hooks: python
	$(CARDROOM_PYTHON_ROOT)/.venv/bin/pre-commit install --allow-missing-config

# run the rust and python test suites
test: python
	cd $(CARDROOM_RUST_ROOT) && cargo test --release
	cd $(CARDROOM_PYTHON_ROOT) && uv run pytest -q

# live training dashboards for every run under runs/ (http://localhost:6006)
tensorboard:
	cd $(CARDROOM_PYTHON_ROOT) && uv run tensorboard --logdir ../runs --port 6006

# compare runs: make report RUNS="runs/dmc_*"
RUNS ?= runs/*
report:
	cd $(CARDROOM_PYTHON_ROOT) && uv run python -m briscola.eval.report $(addprefix ../,$(wildcard $(RUNS))) --plot ../runs/report.png

# path of the ONNX Runtime library for Rust tools using `net:`/`az:` agents:
#   export ORT_DYLIB_PATH=$(make -s ort-path)
ort-path:
	@cd $(CARDROOM_PYTHON_ROOT) && uv run --no-sync python -c "from briscola import ort_dylib_path; print(ort_dylib_path())"
