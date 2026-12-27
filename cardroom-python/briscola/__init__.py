"""Briscola learning: networks, self-play training and evaluation.

The game, the observation encoding and the reference agents live in Rust
(`cardroom.briscola`); this package only learns and measures.
"""
import os


def ort_dylib_path() -> str:
    """The ONNX Runtime library shipped with the `onnxruntime` wheel, which the Rust
    inference loads dynamically (see `briscola::nn::onnx`)."""
    import glob
    import importlib.util

    # locate the package without importing it: importing would load a second copy of
    # the runtime (its Python bindings) next to the one Rust loads
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("onnxruntime is not installed")
    capi = os.path.join(list(spec.submodule_search_locations)[0], "capi")
    found = sorted(glob.glob(os.path.join(capi, "libonnxruntime*.dylib")) + glob.glob(os.path.join(capi, "libonnxruntime.so*"))
                   + glob.glob(os.path.join(capi, "onnxruntime.dll")))
    if not found:
        raise FileNotFoundError(f"no ONNX Runtime library in {capi}")
    return found[0]


# Rust reads this on first network use; set it before anything loads a model.
os.environ.setdefault("ORT_DYLIB_PATH", ort_dylib_path())
