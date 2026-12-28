use godot::prelude::*;

mod briscola_game;
mod briscola_agents;
mod briscola_analysis;

struct CardroomExtension;

#[gdextension]
unsafe impl ExtensionLibrary for CardroomExtension {}
