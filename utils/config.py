from copy import deepcopy
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
GROUPS = {"algo": "mappo", "env": "spread"}


def restore_environment(cfg, source, checkpoint_path, args):
    """Use the saved task by default; explicit environment overrides take precedence."""
    saved = source.get("config", {})
    for sidecar in (checkpoint_path.parent / "config.yaml", checkpoint_path.parent.parent / "config.yaml"):
        if "env" not in saved and sidecar.is_file():
            saved = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
    if "env" not in saved or any(arg.partition("=")[0] == "env" for arg in args):
        return
    inherited = deepcopy(saved["env"])
    for arg in args:
        key = arg.partition("=")[0]
        if not key.startswith("env."):
            continue
        parts = key.split(".")[1:]
        original, target = cfg["env"], inherited
        for part in parts[:-1]:
            original, target = original[part], target[part]
        target[parts[-1]] = original[parts[-1]]
    cfg["env"] = inherited


def _parse(text: str):
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML reads "3e-4" as a string
        try:
            return float(value)
        except ValueError:
            pass
    return value


def load_config(args: list[str], *, extra_configs: tuple[str, ...] = ()) -> dict:
    groups = dict(GROUPS)
    overrides = []
    for arg in args:
        key, sep, value = arg.partition("=")
        if not sep:
            raise ValueError(f"expected key=value, got {arg!r}")
        if key in groups:
            groups[key] = value
        else:
            overrides.append((key, value))

    cfg = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    for group, name in groups.items():
        cfg[group] = yaml.safe_load((CONFIG_DIR / group / f"{name}.yaml").read_text())
        cfg[group]["name"] = name

    # Entrypoints choose additions before applying the same strict overrides.
    for name in extra_configs:
        cfg[name] = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())

    for key, text in overrides:
        *parents, leaf = key.split(".")
        node = cfg
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise KeyError(f"unknown config key {key!r}")
            node = node[part]
        if leaf not in node:
            raise KeyError(f"unknown config key {key!r}")
        value = _parse(text)
        if type(node[leaf]) is int and isinstance(value, float) and value.is_integer():
            value = int(value)
        node[leaf] = value
    return cfg
