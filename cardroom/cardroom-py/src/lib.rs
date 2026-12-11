//! Python bindings for the Cardroom games, module `cardroom`. Like `cardroom-gdext`
//! for Godot, this crate only adapts the game crates: one submodule per game.
//!
//! ```python
//! from cardroom import briscola
//! env = briscola.VecEnv(1024, opponent="bot", paired=True, max_games=2000, seed=0)
//! ```

mod briscola_module;

use pyo3::prelude::*;

/// Adds `child` as `parent.<name>`, importable as `cardroom.<name>`.
fn add_game(parent: &Bound<'_, PyModule>, name: &str, register: fn(&Bound<'_, PyModule>) -> PyResult<()>) -> PyResult<()> {
    let child = PyModule::new(parent.py(), name)?;
    register(&child)?;
    parent.add_submodule(&child)?;
    parent.py().import("sys")?.getattr("modules")?.set_item(format!("cardroom.{}", name), &child)?;
    Ok(())
}

#[pymodule]
fn cardroom(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_game(m, "briscola", briscola_module::register)
}
