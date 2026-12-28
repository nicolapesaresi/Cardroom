class_name Words
extends RefCounted
## Player names in sentences: "You" is addressed, agents are named.

const YOU := "You"


static func subject(name: String) -> String:
	return "you" if name == YOU else name


static func owner(name: String) -> String:
	return "your" if name == YOU else name + "'s"


## "you play", "Bot plays".
static func does(name: String, verb: String) -> String:
	return "%s %s" % [subject(name), verb if name == YOU else {"have": "has"}.get(verb, verb + "s")]


static func start(text: String) -> String:
	return text.left(1).to_upper() + text.substr(1)
