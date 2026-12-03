"""Check registry/modules.md and print its statistics.

The registry is the single source of module status; documents quote the numbers printed here.
Exit code 1 when the table violates a rule.

Usage: python tools/check_registry.py [path/to/modules.md]
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = ["id", "v", "name", "kind", "diff", "route", "phase", "jax", "verify", "legacy", "source", "note"]
VARIANTS = {"hs", "fe", "ve", "st", "*"}
KINDS = {"phys", "inv", "sup"}
DIFFS = {"同", "参", "构", "独H", "独S", "新"}
ROUTES = {"J", "N", "D", "K", "X"}
PHASES = {"P0", "P1", "P2", "P3", "P4", "P5", "-"}
JAX = {"done", "part", "none"}
LEVELS = {f"V{i}" for i in range(1, 7)}
ID_RE = re.compile(r"^[a-z]+(\.[a-z_]+){1,2}$")
SOURCE_RE = re.compile(r"([DT]):([\w./-]+)(?:[#:].*)?$")
JAX_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = {"D": JAX_ROOT, "T": JAX_ROOT.parents[1]}

# Legacy numbering of histream-physics-modules.md and histream-stream-inventory.md.
LEGACY = set()
for prefix, count in [("E", 6), ("O", 10), ("R", 9), ("A", 9), ("P", 6), ("H", 7), ("G", 10), ("S", 8), ("HB", 9),
                      ("SO", 5), ("SC", 4), ("SR", 8), ("SE", 11), ("SG", 3), ("SB", 5), ("AP", 8), ("FO", 7),
                      ("SN", 3), ("EX", 4)]:
    LEGACY.update(f"{prefix}{i}" for i in range(1, count + 1))
UNPLACED = {"SB5", "EX4"}


def parse(path):
    """Read the first registry table and keep source line numbers for diagnostics."""
    rows, in_table = [], False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("| id | v |"):
            in_table = True
            continue
        if not in_table:
            continue
        if not line.startswith("|"):
            if rows:
                break
            continue
        if line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append((number, cells))
    return rows


def main():
    """Check registry consistency, report progress and return a CLI exit status."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else JAX_ROOT / "registry" / "modules.md"
    errors, records = [], []
    for number, cells in parse(path):
        if len(cells) != len(COLUMNS):
            errors.append(f"line {number}: {len(cells)} columns, expected {len(COLUMNS)}")
            continue
        r = dict(zip(COLUMNS, cells))
        r["line"] = number
        records.append(r)

    seen, per_id = set(), defaultdict(list)
    used_legacy = Counter()
    for r in records:
        where = f"line {r['line']} ({r['id']}@{r['v']})"
        if not ID_RE.match(r["id"]):
            errors.append(f"{where}: bad id")
        key = (r["id"], r["v"])
        if key in seen:
            errors.append(f"{where}: duplicate id/variant")
        seen.add(key)
        per_id[r["id"]].append(r)
        for field, allowed in [("v", VARIANTS), ("kind", KINDS), ("route", ROUTES), ("phase", PHASES), ("jax", JAX)]:
            if r[field] not in allowed:
                errors.append(f"{where}: {field}={r[field]!r}")
        if r["diff"].rstrip("?") not in DIFFS:
            errors.append(f"{where}: diff={r['diff']!r}")
        levels = [x.strip() for x in r["verify"].split(",")]
        if levels != ["V0"] and not all(x in LEVELS for x in levels):
            errors.append(f"{where}: verify={r['verify']!r}")
        if r["jax"] != "none" and r["route"] not in {"J", "N"}:
            errors.append(f"{where}: jax={r['jax']} but route={r['route']}")
        if r["jax"] == "done" and levels == ["V0"]:
            errors.append(f"{where}: done without any verification level")
        if r["route"] in {"K", "D", "X"} and r["phase"] not in {"-", "P4", "P5"}:
            errors.append(f"{where}: route {r['route']} scheduled in {r['phase']}")
        for token in (source.strip() for source in r["source"].split(";")):
            match = SOURCE_RE.fullmatch(token)
            if match is None:
                errors.append(f"{where}: invalid source reference {token!r}")
            elif not (SOURCE_ROOTS[match[1]] / match[2]).exists():
                errors.append(f"{where}: source path does not exist: {token}")
        if r["legacy"] != "-":
            for token in (t.strip() for t in r["legacy"].split(",")):
                if token not in LEGACY:
                    errors.append(f"{where}: unknown legacy id {token!r}")
                used_legacy[token] += 1

    for module_id, rows in per_id.items():
        for field in ("kind", "diff"):
            values = {r[field] for r in rows}
            if len(values) > 1:
                errors.append(f"{module_id}: inconsistent {field} {sorted(values)}")
        variants = {r["v"] for r in rows}
        if "*" in variants and len(variants) > 1:
            errors.append(f"{module_id}: '*' mixed with engine variants")

    missing = sorted(LEGACY - set(used_legacy) - UNPLACED, key=lambda s: (re.sub(r"\d", "", s), int(re.sub(r"\D", "", s))))
    if missing:
        errors.append("legacy ids not placed: " + ", ".join(missing))
    placed_unplaced = sorted(UNPLACED & set(used_legacy))
    if placed_unplaced:
        errors.append("ids declared unplaced but used: " + ", ".join(placed_unplaced))

    # ---------------- statistics
    modules = {mid: rows[0] for mid, rows in per_id.items()}
    domain = lambda mid: mid.split(".")[0]
    print(f"registry: {path}")
    print(f"rows (module x variant): {len(records)}; modules: {len(modules)}; legacy ids placed: {len(used_legacy)} "
          f"of {len(LEGACY)} (unplaced by design: {', '.join(sorted(UNPLACED))})")
    print("modules by kind: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(m['kind'] for m in modules.values()).items())))
    order = ["forcing", "optics", "geometry", "radiation", "obs", "aero", "leaf", "flux", "storage", "solve", "inv",
             "core", "scene", "io", "run"]
    by_domain = Counter(domain(mid) for mid in modules)
    print("modules by domain: " + ", ".join(f"{d} {by_domain[d]}" for d in order if by_domain[d]))
    print("modules by diff: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(m['diff'] for m in modules.values()).items())))
    phys = [r for r in records if r["kind"] != "sup"]
    print("physics+inv rows by route: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r['route'] for r in phys).items())))
    print("physics+inv rows, JAX status by variant:")
    for v in ["hs", "fe", "ve", "st", "*"]:
        c = Counter(r["jax"] for r in phys if r["v"] == v)
        if c:
            print(f"  {v:>2}: rows {sum(c.values()):3d}  done {c['done']:3d}  part {c['part']:3d}  none {c['none']:3d}")
    print("open J/N rows by phase (jax != done):")
    for p in ["P0", "P1", "P2", "P3", "P4", "P5", "-"]:
        rows = [r for r in phys if r["route"] in {"J", "N"} and r["jax"] != "done" and r["phase"] == p]
        if rows:
            print(f"  {p}: {len(rows):3d}  ({', '.join(sorted(Counter(r['v'] for r in rows)))})")
    v4 = [f"{r['id']}@{r['v']}" for r in records if "V4" in r["verify"]]
    print("closed-loop (V4) rows: " + (", ".join(v4) if v4 else "none"))

    if errors:
        print(f"\n{len(errors)} error(s):")
        for e in errors:
            print("  " + e)
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
