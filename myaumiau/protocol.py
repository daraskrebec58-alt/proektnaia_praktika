"""Protocol resolution and deterministic artifact metadata."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import tempfile


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def json_hash(value):
    return digest(json_bytes(value))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json_bytes(value))
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def code_hash():
    sources = Path(__file__).parent
    names = ("__main__.py", "protocol.py", "data.py", "losses.py", "modeling.py", "training.py", "fixtures.py")
    return json_hash({name: digest((sources / name).read_bytes()) for name in names})


def load_protocol(path, profile):
    cfg = read_json(path)
    if cfg["temperatures"] != [1, 2, 4, 8] or cfg["hard_alpha"] != 0.5:
        raise ValueError("This protocol requires temperatures 1, 2, 4, 8 and hard_alpha=0.5.")
    if cfg["seeds"] not in ([17, 42, 123], [17, 42, 123, 202, 314]):
        raise ValueError("Main seeds must be [17,42,123], optionally extended by [202,314].")
    for source in cfg["sources"].values():
        if not re.fullmatch(r"[a-f0-9]{40}", source["revision"]):
            raise ValueError(f"Pin a full HF commit SHA for {source['repo']}.")
    if profile == "smoke":
        smoke = cfg["smoke"]
        for key in ("sizes", "max_length"):
            cfg["data"][key] = smoke[key]
        for key in ("microbatch", "accumulation", "eval_steps"):
            cfg["train"][key] = smoke[key]
        cfg["seeds"] = smoke["seeds"]
        cfg["optimizer"]["warmup"] = smoke["warmup"]
    sizes = cfg["data"]["sizes"]
    train = cfg["train"]
    if min(*sizes.values(), train["microbatch"], train["accumulation"], train["epochs"]) < 1:
        raise ValueError("Data and training sizes must be positive.")
    if cfg["data"]["max_length"] < 2 or cfg["data"]["shuffle_buffer"] < 1:
        raise ValueError("Invalid data limits.")
    width = train["microbatch"] * train["accumulation"]
    if sizes["train"] % width:
        raise ValueError("The training split must fill whole accumulation windows.")
    steps = train["epochs"] * sizes["train"] // width
    if train["eval_steps"] != sorted(set(train["eval_steps"])) or (
        train["eval_steps"][0], train["eval_steps"][-1]
    ) != (0, steps):
        raise ValueError("The validation grid must be increasing from 0 to the final update.")
    if not 0 <= cfg["optimizer"]["warmup"] < steps:
        raise ValueError("Warmup must be shorter than training.")
    if profile != "smoke" and (not 1 <= cfg["pilot"]["steps"] <= steps or cfg["pilot"]["val_examples"] < 1):
        raise ValueError("Invalid pilot length.")
    cfg["train"]["planned_steps"] = steps
    return cfg


def versions():
    names = ("torch", "transformers", "peft", "datasets", "accelerate",
             "huggingface-hub", "tokenizers", "numpy", "safetensors", "pyarrow")
    return {"python": platform.python_version(),
            **{name: importlib.metadata.version(name) for name in names}}


def condition_name(mode, temperature=None):
    if mode == "kd" and temperature in (1, 2, 4, 8):
        return f"kd_t{temperature}"
    if mode in ("hard_only", "base_student", "teacher") and temperature is None:
        return mode
    raise ValueError("Pass --temperature 1/2/4/8 with --mode kd; omit it for other modes.")


def adaptations(cfg):
    return ["hard_only", *(f"kd_t{t}" for t in cfg["temperatures"])]


def run_dir(root, profile, phase, condition, seed=None):
    prefix = Path(root) / profile / phase / condition
    return prefix / (f"seed-{seed}" if seed is not None else "once")
