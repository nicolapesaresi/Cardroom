class_name GameStore
extends RefCounted
## Finished games on disk, one JSON file each, in the repo's gitignored `games/briscola/`.

const VERSION := 1
const HUMAN := "Human"

static var dir := "res://../games/briscola/"


## Writes a finished game with its flags; returns the file's path, or "" if that failed.
static func save_game(env: BriscolaEnvNode, players: Array, flags: Array) -> String:
	var state := env.get_state()
	var game := {
		"version": VERSION,
		"date": Time.get_datetime_string_from_system(),
		"players": players,
		"points": state["players"].map(func(p): return p["points"]),
		"result": state["result"],
		"flags": flags,
	}
	game.merge(env.get_record())
	var stamp: String = game["date"].replace(":", "").replace("T", "_")
	var who: String = players[1]["agent"] if players[0]["agent"] == HUMAN else "%s_vs_%s" % [players[0]["agent"], players[1]["agent"]]
	var path := folder().path_join("%s_%s.json" % [stamp, who.to_lower()])
	return path if write(path, game) else ""


## Writes `game` to `path` in one go: an existing file stays whole if something goes wrong.
static func write(path: String, game: Dictionary) -> bool:
	var err := DirAccess.make_dir_recursive_absolute(path.get_base_dir())
	if err == OK:
		var file := FileAccess.open(path + ".tmp", FileAccess.WRITE)
		if file == null:
			err = FileAccess.get_open_error()
		else:
			file.store_string(JSON.stringify(game, "  ", false) + "\n")
			err = file.get_error()
			file.close()
			if err == OK:
				err = DirAccess.rename_absolute(path + ".tmp", path)
	if err != OK:
		push_error("Can't write %s: %s" % [path, error_string(err)])
	return err == OK


## The saved game at `path`, {} if it can't be read.
static func load_game(path: String) -> Dictionary:
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	if data is not Dictionary or not data.has_all(["date", "players", "points", "result", "plays"]):
		return {}
	data = _whole_numbers(data)
	if not data.has("flags"):
		data["flags"] = []
	return data


## Paths of the saved games, newest first.
static func list_games() -> Array:
	if not DirAccess.dir_exists_absolute(folder()):
		return []  # made by the first save
	var files := Array(DirAccess.get_files_at(folder())).filter(func(f): return f.ends_with(".json"))
	files.sort()
	files.reverse()
	return files.map(func(f): return folder().path_join(f))


## What to call the players of a game.
static func names(players: Array) -> Array:
	var out := players.map(func(p): return Words.YOU if p["agent"] == HUMAN else str(p["agent"]))
	return ["%s 1" % out[0], "%s 2" % out[1]] if out[0] == out[1] else out


static func delete_game(path: String) -> bool:
	return DirAccess.remove_absolute(path) == OK


static func folder() -> String:
	return ProjectSettings.globalize_path(dir).simplify_path()


## JSON reads every number as a float; whole ones become ints again.
static func _whole_numbers(value):
	if value is float and value == floorf(value):
		return int(value)
	if value is Array:
		return value.map(_whole_numbers)
	if value is Dictionary:
		for key in value:
			value[key] = _whole_numbers(value[key])
	return value
