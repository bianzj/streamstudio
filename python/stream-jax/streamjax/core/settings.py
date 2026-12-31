"""Engine default settings for FacetEB (fe), VoxelEB (ve) and STREAM (st)  (module ``core.settings``).

The defaults live in ``settings/defaults.toml`` at the StreamJAX project root.
Later layers take precedence:

    fe: common -> hs -> fe        ve: common -> hs -> ve        st: common -> st
    then user files (same layout as the defaults), then call-time overrides.

User files and overrides may only change keys that already exist for that engine, with the same type, so a typo cannot
silently create a new key. Keys are dotted: ``"tol.energy_residual"``, ``"param.aero.cd"``.

Standard library only (Python >= 3.11: ``tomllib``), so it runs on Windows next to the engines and in WSL next to JAX.
Importing it does not import JAX.

    from streamjax.core.settings import load, default_settings
    s = load("st", overrides={"control.max_iterations": 100})
    s["limit.temperature_max"]      # 380.0
    s.limit.temperature_max         # same, attribute access
    s.origin("limit.temperature_max")   # 'defaults:st'
    s.section("tol")                # {'energy_residual': 0.5, ...}
    default_settings("fe")          # cached load("fe")

Kernels can close over a settings object when tracing. Physics parameters that
need derivatives should be array inputs to the kernel. ``hs`` is a shared
stream-engine layer. Kernels that read settings for the ``hs`` variant supply a
concrete engine profile or expect it from the caller.

Command line (also through the thin shell ``settings/engine_settings.py``):

    python settings/engine_settings.py check
    python settings/engine_settings.py show st [--user my.toml] [--set control.max_iterations=100]
    python settings/engine_settings.py diff fe st [--category tol]
    python settings/engine_settings.py where const.cp_air
"""
from __future__ import annotations

import argparse
import functools
import math
import sys
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping

DEFAULTS = Path(__file__).resolve().parents[2] / "settings" / "defaults.toml"
ENGINES = ("fe", "ve", "st")
CHAIN = {"fe": ("common", "hs", "fe"), "ve": ("common", "hs", "ve"), "st": ("common", "st")}
LAYERS = ("common", "hs", "fe", "ve", "st")
VARIANTS = ("hs", "fe", "ve", "st")      # variant tags of docs/unified-modules.md section 4 ("*" = engine independent)
MISSING = object()
_DAMPING_KEYS = {"control.damping_leaf", "control.damping_other"}

__all__ = ["DEFAULTS", "ENGINES", "CHAIN", "LAYERS", "VARIANTS", "MISSING", "SettingsError", "Settings", "load", "load_all",
           "diff", "check", "main", "default_settings", "resolve", "check_variant"]


class SettingsError(ValueError):
    """Raised with every problem found, one per line."""


def _flatten(table: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten TOML tables into dotted keys and keep list values intact."""
    out: dict[str, Any] = {}
    for key, value in table.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, dotted))
        else:
            out[dotted] = value
    return out


def _kind(value: Any) -> str:
    """Group integers and floats as numeric while treating booleans separately."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    return type(value).__name__


# 以二进制方式加载 TOML 配置树。
def _read(path: Path) -> dict[str, Any]:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def _copy_value(value: Any) -> Any:
    """Give callers independent copies of TOML lists, including nested schedules."""
    return deepcopy(value) if isinstance(value, list) else value


class _View:
    """Attribute access into a dotted namespace: ``s.param.aero.cd``."""

    # 绑定所属引擎的设置和当前键前缀。
    def __init__(self, settings: "Settings", prefix: str):
        self._settings, self._prefix = settings, prefix

    # 拼接前缀访问嵌套配置，缺项时报告完整键名。
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        key = f"{self._prefix}.{name}"
        values = self._settings._values
        if key in values:
            return self._settings[key]
        if any(k.startswith(key + ".") for k in values):
            return _View(self._settings, key)
        raise AttributeError(f"{self._settings.engine}: no setting {key!r}")

    # 标明当前分组所属引擎和键前缀。
    def __repr__(self) -> str:
        return f"<settings {self._settings.engine}:{self._prefix}>"


class Settings:
    """Resolved, read-only settings of one engine."""

    # 保存引擎的键值与来源映射，供后续查询。
    def __init__(self, engine: str, values: dict[str, Any], origin: dict[str, str]):
        self.engine = engine
        self._values = {key: _copy_value(value) for key, value in values.items()}
        self._origin = dict(origin)

    # 返回配置值的防御性副本，避免修改缓存。
    def __getitem__(self, key: str) -> Any:
        try:
            return _copy_value(self._values[key])
        except KeyError:
            raise KeyError(f"{self.engine}: no setting {key!r}") from None

    # 检查完整键是否存在，不复制其值。
    def __contains__(self, key: str) -> bool:
        return key in self._values

    # 按属性访问顶层配置分组，不存在时抛出属性错误。
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if any(k.startswith(name + ".") for k in self._values):
            return _View(self, name)
        raise AttributeError(f"{self.engine}: no settings category {name!r}")

    def get(self, key: str, default: Any = None) -> Any:
        """Look up a dotted key and use ``default`` if it is absent."""
        return self[key] if key in self._values else default

    def origin(self, key: str) -> str:
        """Identify the layer that supplied a key. A missing key raises KeyError."""
        return self._origin[key]

    def flat(self) -> dict[str, Any]:
        """Return a copy of all values keyed by their dotted paths."""
        return {key: _copy_value(value) for key, value in self._values.items()}

    def section(self, prefix: str) -> dict[str, Any]:
        """Copy the descendants of a dotted prefix, with that prefix stripped."""
        cut = len(prefix) + 1
        return {k[cut:]: _copy_value(v) for k, v in self._values.items() if k.startswith(prefix + ".")}

    def schedule(self, key: str, iteration: int) -> float:
        """Use the first exclusive upper bound above the zero-based iteration.

        The final coefficient also applies after a finite final bound.
        """
        bounds = self[key]
        for upper, value in bounds:
            if iteration < upper:
                return value
        return bounds[-1][1]

    # 只展示引擎和键数，避免输出整张配置表。
    def __repr__(self) -> str:
        return f"<Settings {self.engine}: {len(self._values)} keys>"


def _schedule_error(value: Any, *, require_unbounded: bool = False) -> str | None:
    """Validate the structure, bounds and coefficients of a damping schedule."""
    if not isinstance(value, list) or not value:
        return "must be a nonempty [[upper, value], ...] schedule"
    previous = -math.inf
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            return "must contain [upper, value] pairs"
        upper, coefficient = pair
        if _kind(upper) != "number" or not upper > previous:
            return "must use strictly increasing numeric upper bounds"
        if _kind(coefficient) != "number" or not math.isfinite(coefficient):
            return "must use finite numeric coefficients"
        previous = upper
    if require_unbounded and previous != math.inf:
        return "must end with a positive infinity upper bound"
    return None


# 2026-12-09 方法选项（决定 #1、#8–#12、#14；用户规则 5）：改名前的 toml 键只作别名读取（用户文件与 overrides），
# 新键名与工程键名相同。取值经共用库 ue.parse_option 换成新取值名（0/1 → collatz/md12、moisture → johansen 等）。
KEY_ALIASES = {
    "method.stability_correction": "method.stabilityCorrection",
    "method.vegetation_temperature_method": "method.photosynthesisModel",
    "method.soil_resistance": "method.soilResistanceMethod",
    "method.soil_thermal": "method.soilThermalMethod",
    "method.soil_heat": "method.soilHeatMethod",
    "param.shortwave_split.mode": "method.diffuseSplit",
    "param.wall.indoor_coefficient_default": "param.unified.indoor_convection",
}


def _alias(key: str, value: Any, values: Mapping[str, Any]) -> tuple[str, Any]:
    """Map an old dotted key (and its old value) to the current key; other keys pass through."""
    new = KEY_ALIASES.get(key)
    if new is None or key in values:
        return key, value
    leaf = new.split(".")[-1]
    if new.startswith("method."):
        from streamjax.physics.unified_exchange import OPTIONS, parse_option   # lazy: keeps this module JAX-free

        if leaf in OPTIONS:
            name, bad, _ = parse_option(leaf, value)
            if not bad:
                value = (name == "true") if isinstance(values.get(new), bool) else name
    return new, value


def _apply(values: dict, origin: dict, layer: Mapping[str, Any], label: str, strict: bool, errors: list[str]) -> None:
    """Overlay one layer and collect invalid user overrides for a single error."""
    for key, value in _flatten(layer).items():
        if strict:
            key, value = _alias(key, value, values)
            if key not in values:
                errors.append(f"{label}: unknown key {key!r}")
                continue
            if _kind(values[key]) != _kind(value):
                errors.append(f"{label}: {key!r} is {_kind(value)}, default is {_kind(values[key])}")
                continue
        if key in _DAMPING_KEYS:
            problem = _schedule_error(value)
            if problem:
                errors.append(f"{label}: {key!r} {problem}")
                continue
        values[key] = value
        origin[key] = label


def load(engine: str, *user_files: str | Path, overrides: Mapping[str, Any] | None = None,
         defaults: str | Path = DEFAULTS) -> Settings:
    """Resolve defaults, user files in argument order, then dotted overrides."""
    if engine not in CHAIN:
        raise SettingsError(f"engine must be one of {ENGINES}, got {engine!r}")
    document = _read(Path(defaults))
    values: dict[str, Any] = {}
    origin: dict[str, str] = {}
    errors: list[str] = []
    for layer in CHAIN[engine]:
        _apply(values, origin, document.get(layer, {}), f"defaults:{layer}", False, errors)
    for path in user_files:
        user = _read(Path(path))
        unknown = sorted(set(user) - set(LAYERS))
        if unknown:
            errors.append(f"{path}: unknown top-level tables {unknown}; use {list(LAYERS)}")
        for layer in CHAIN[engine]:
            if layer in user:
                _apply(values, origin, user[layer], f"{path}:{layer}", True, errors)
    if overrides:
        _apply(values, origin, {k: v for k, v in overrides.items()}, "overrides", True, errors)
    if errors:
        raise SettingsError("\n".join(errors))
    return Settings(engine, values, origin)


def load_all(*user_files: str | Path, overrides: Mapping[str, Any] | None = None,
             defaults: str | Path = DEFAULTS) -> dict[str, Settings]:
    """Resolve the same inputs independently for each concrete engine."""
    return {e: load(e, *user_files, overrides=overrides, defaults=defaults) for e in ENGINES}


@functools.lru_cache(maxsize=None)
def default_settings(engine: str) -> Settings:
    """``load(engine)`` from the default file, cached (the object is shared: treat it as read-only)."""
    return load(engine)


def resolve(variant: str, settings: Settings | None, implemented: Iterable[str] = ("fe",), name: str = "") -> Settings:
    """Settings a JAX function uses for ``variant``: the given ``settings`` or ``default_settings(variant)``.

    ``implemented`` lists the variants the function has; any other known tag raises ``NotImplementedError``.
    """
    check_variant(variant, implemented, name)
    if settings is not None:
        return settings
    return default_settings(variant)


def check_variant(variant: str, implemented: Iterable[str] = VARIANTS, name: str = "") -> str:
    """Validate a variant tag for a function that reads no settings (raises like :func:`resolve`)."""
    implemented = tuple(implemented)
    if variant not in implemented:
        if variant in VARIANTS:
            raise NotImplementedError(f"{name or 'this function'}: variant {variant!r} is not implemented "
                                      f"(implemented: {', '.join(implemented)})")
        raise ValueError(f"{name or 'variant'}: unknown variant {variant!r}; use one of {VARIANTS}")
    return variant


def diff(a: Settings, b: Settings, category: str | None = None) -> list[tuple[str, Any, Any]]:
    """(key, value in a, value in b) for every key that differs or exists in only one; MISSING marks absence."""
    keys = sorted(set(a.flat()) | set(b.flat()))
    if category:
        keys = [k for k in keys if k == category or k.startswith(category + ".")]
    rows = []
    for key in keys:
        va, vb = a.get(key, MISSING), b.get(key, MISSING)
        if va is MISSING or vb is MISSING or va != vb:
            rows.append((key, va, vb))
    return rows


def check(defaults: str | Path = DEFAULTS) -> list[str]:
    """Problems in the defaults file itself (empty list = fine)."""
    document = _read(Path(defaults))
    problems: list[str] = []
    meta = document.get("meta", {})
    categories = set(meta.get("categories", []))
    shared = {layer: _flatten(document.get(layer, {})) for layer in LAYERS}
    for top in document:
        if top not in LAYERS and top != "meta":
            problems.append(f"unknown top-level table {top!r}")
    for layer in LAYERS:
        for key, value in shared[layer].items():
            head = key.split(".")[0]
            if head not in categories:
                problems.append(f"{layer}: {key!r} is not in a known category {sorted(categories)}")
            if head == "names" and not isinstance(value, str):
                problems.append(f"{layer}: {key!r} must be a string")
            if isinstance(value, str) and value.strip() in {"未读", "unknown", "TODO", "?"}:
                problems.append(f"{layer}: {key!r} is a placeholder; leave unread values out")
            if key in _DAMPING_KEYS:
                problem = _schedule_error(value, require_unbounded=True)
                if problem:
                    problems.append(f"{layer}: {key!r} {problem}")
    # An engine layer that overrides a shared key must keep its type.
    for engine, chain in CHAIN.items():
        seen: dict[str, tuple[str, str]] = {}
        for layer in chain:
            for key, value in shared[layer].items():
                if key in seen and seen[key][1] != _kind(value):
                    problems.append(f"{engine}: {key!r} is {_kind(value)} in {layer}, {seen[key][1]} in {seen[key][0]}")
                seen[key] = (layer, _kind(value))
    # The same key in two engines should mean the same kind of value.
    resolved = {engine: {key: value for layer in chain for key, value in shared[layer].items()}
                for engine, chain in CHAIN.items()}
    for key in sorted(set().union(*resolved.values())):
        kinds = {e: _kind(v[key]) for e, v in resolved.items() if key in v}
        if len(set(kinds.values())) > 1:
            problems.append(f"{key!r} has different types across engines: {kinds}")
    return problems


# 字符串原样展示，其他设置值采用可辨类型的表示。
def _format(value: Any) -> str:
    if value is MISSING:
        return "—"
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return repr(value) if not isinstance(value, str) else value


def _parse_assignment(text: str) -> tuple[str, Any]:
    """Parse one CLI key=value as a TOML literal or fall back to the raw text."""
    key, _, raw = text.partition("=")
    if not raw:
        raise SettingsError(f"--set expects key=value, got {text!r}")
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw
    return key.strip(), value


def main(argv: Iterable[str] | None = None) -> int:
    """Run the settings inspection CLI and return an exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="validate the defaults file and print per-engine counts")
    show = sub.add_parser("show", help="resolved settings of one engine")
    show.add_argument("engine", choices=ENGINES)
    show.add_argument("--category")
    show.add_argument("--user", action="append", default=[])
    show.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    compare = sub.add_parser("diff", help="keys that differ between two engines")
    compare.add_argument("a", choices=ENGINES)
    compare.add_argument("b", choices=ENGINES)
    compare.add_argument("--category")
    where = sub.add_parser("where", help="value and origin of one key in every engine")
    where.add_argument("key")
    args = parser.parse_args(list(argv) if argv is not None else None)
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        if args.command == "check":
            problems = check()
            for engine in ENGINES:
                s = load(engine)
                by_category: dict[str, int] = {}
                for key in s.flat():
                    by_category[key.split(".")[0]] = by_category.get(key.split(".")[0], 0) + 1
                print(f"{engine}: {len(s.flat())} keys  " + "  ".join(f"{c} {n}" for c, n in sorted(by_category.items())))
            pairs = [("fe", "ve"), ("fe", "st"), ("ve", "st")]
            for a, b in pairs:
                rows = diff(load(a), load(b))
                physics = [r for r in rows if not r[0].startswith("names.")]
                print(f"differ {a}/{b}: {len(physics)} keys (names excluded)")
            if problems:
                print(f"\n{len(problems)} problem(s):")
                for p in problems:
                    print("  " + p)
                return 1
            print("\nOK")
        elif args.command == "show":
            overrides = dict(_parse_assignment(t) for t in args.set)
            s = load(args.engine, *args.user, overrides=overrides)
            for key, value in s.flat().items():
                if args.category and not (key == args.category or key.startswith(args.category + ".")):
                    continue
                print(f"{key} = {_format(value)}    [{s.origin(key)}]")
        elif args.command == "diff":
            rows = diff(load(args.a), load(args.b), args.category)
            width = max((len(k) for k, _, _ in rows), default=10)
            print(f"{'key':<{width}}  {args.a:<24}  {args.b}")
            for key, va, vb in rows:
                print(f"{key:<{width}}  {_format(va):<24}  {_format(vb)}")
            print(f"\n{len(rows)} keys differ")
        elif args.command == "where":
            for engine in ENGINES:
                s = load(engine)
                if args.key in s:
                    print(f"{engine}: {_format(s[args.key])}    [{s.origin(args.key)}]")
                else:
                    print(f"{engine}: —")
    except SettingsError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
