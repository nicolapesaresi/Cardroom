class_name LadderStore
extends RefCounted
## Games recorded by the Python ladder (`cardroom-python/briscola/eval/ladder.py`):
## `runs/<run>/games/<a>__<b>.npz`, with the matches in `metrics.jsonl`. Read only.

static var dir := ""  # the runs folder; "": the repo's


static func folder() -> String:
	return dir if dir != "" else repo().path_join("runs")


## The repo, or for a git worktree the main checkout: runs are not in git.
static func repo() -> String:
	var root := ProjectSettings.globalize_path("res://..").simplify_path()
	if FileAccess.file_exists(root.path_join(".git")):
		var link := FileAccess.get_file_as_string(root.path_join(".git")).trim_prefix("gitdir:").strip_edges()
		if link.contains("/.git/worktrees/"):
			return link.get_slice("/.git/worktrees/", 0)
	return root


## Runs with recorded games, newest first: [{name, date, matches}].
static func runs() -> Array:
	var out := []
	if not DirAccess.dir_exists_absolute(folder()):
		return out
	for name in DirAccess.get_directories_at(folder()):
		if not DirAccess.dir_exists_absolute(folder().path_join(name).path_join("games")):
			continue
		var meta = JSON.parse_string(FileAccess.get_file_as_string(folder().path_join(name).path_join("run.json")))
		if meta is not Dictionary or not meta.has_all(["started", "config", "players"]) or not meta["config"].has("seed"):
			continue
		var list := _matches(name, meta)
		if list:
			out.append({"name": name, "date": str(meta["started"]).left(19), "matches": list})
	out.sort_custom(func(a, b): return a["date"] > b["date"])
	return out


## [{a, b, score (of a, 0-1), seed, specs: [of a, of b], file, run, date}]
static func _matches(run: String, meta: Dictionary) -> Array:
	var out := []
	for line in FileAccess.get_file_as_string(folder().path_join(run).path_join("metrics.jsonl")).split("\n", false):
		var m = JSON.parse_string(line)
		if m is not Dictionary or m.get("kind") != "match":
			continue
		var file := folder().path_join(run).path_join("games/%s__%s.npz" % [m["a"], m["b"]])
		if FileAccess.file_exists(file):
			out.append({"a": m["a"], "b": m["b"], "score": m["score"], "seed": int(meta["config"]["seed"]) + int(m["match"]),
				"specs": [meta["players"].get(m["a"], ""), meta["players"].get(m["b"], "")], "file": file, "run": run, "date": str(meta["started"]).left(19)})
	return out


## The match's games: [{game (2k and 2k+1 are the same deal, seats swapped), a_seat, points
## (of a, of b)}], [] if the file can't be read.
static func games(m: Dictionary) -> Array:
	var data := _arrays(m["file"], ["game", "a_seat", "points0", "points1"])
	var out := []
	if data:
		for i in data["game"].size():
			var a: int = data["a_seat"][i]
			var points := [data["points0"][i], data["points1"][i]]
			out.append({"game": data["game"][i], "a_seat": a, "points": [points[a], points[1 - a]]})
	return out


## Game `i` of the match in the form of a saved game (`GameStore`), {} if it does not replay
## to the recorded result.
static func open(m: Dictionary, i: int) -> Dictionary:
	var data := _arrays(m["file"], ["game", "a_seat", "points0", "points1", "plays", "deck"])
	if data.is_empty():
		return {}
	var env := BriscolaEnvNode.new()
	var deck: PackedByteArray = data["deck"].slice(40 * i, 40 * i + 40) if data.has("deck") else PackedByteArray()
	var error: String = env.load_ladder(m["seed"], data["game"][i] / 2, deck, data["plays"].slice(40 * i, 40 * i + 40))
	var state := env.get_state()
	var record := env.get_record()
	env.free()
	var points := [data["points0"][i], data["points1"][i]]
	if error == "" and state["players"].map(func(p): return p["points"]) != points:
		error = "the points differ from the recorded ones"
	if error != "":
		push_error("%s, game %d: %s" % [m["file"], i, error])
		return {}
	var players := [{"agent": m["a"], "settings": {"spec": m["specs"][0]}}, {"agent": m["b"], "settings": {"spec": m["specs"][1]}}]
	if data["a_seat"][i] == 1:
		players.reverse()
	var game := {"version": GameStore.VERSION, "date": m["date"], "ladder": "%s, game %d" % [m["run"], data["game"][i]],
		"players": players, "points": points, "result": state["result"], "flags": []}
	game.merge(record)
	return game


## Where a copy of that game is kept once it is flagged.
static func copy_path(m: Dictionary, i: int) -> String:
	var stamp: String = m["date"].replace(":", "").replace("T", "_")
	return GameStore.folder().path_join("%s_%s_%s_vs_%s_%d.json" % [stamp, m["run"], m["a"], m["b"], i])


## The named arrays of an .npz file (a zip of .npy files), flat: bytes for uint8, ints for
## int64. Missing ones are left out; {} if the file can't be read.
static func _arrays(path: String, names: Array) -> Dictionary:
	var zip := ZIPReader.new()
	if zip.open(path) != OK:
		push_error("Can't read %s" % path)
		return {}
	var out := {}
	for name in names:
		if not zip.file_exists(name + ".npy"):
			continue
		var bytes := zip.read_file(name + ".npy")
		var start := 10 + bytes.decode_u16(8) if bytes[6] == 1 else 12 + bytes.decode_u32(8)
		var header := bytes.slice(10, start).get_string_from_ascii()
		if header.contains("'|u1'"):
			out[name] = bytes.slice(start)
		elif header.contains("'<i8'"):
			out[name] = bytes.slice(start).to_int64_array()
		else:
			push_error("%s: %s has an unknown type: %s" % [path, name, header])
	zip.close()
	return out
