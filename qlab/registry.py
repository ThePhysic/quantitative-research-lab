"""Verify released evidence or reproduce a registered experiment in a fresh directory."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/experiments.json"
TEXT_SUFFIXES = {".md", ".csv", ".toml", ".lock", ".json", ".py", ".yml"}


def digest(path: Path) -> str:
    """Text hashes ignore operating-system newline convention; binaries hash verbatim."""
    raw = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def local(root, relative):
    rel = Path(relative)
    path = (root / rel).resolve()
    if rel.is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes the checkout: {relative}")
    return path


def validate(registry):
    if registry.get("schema") != "qlab.experiments/v1" or not registry.get("experiments"):
        raise ValueError("invalid or empty experiment registry")
    catalog = registry["sha256"]
    referenced = set()
    for name, spec in registry["experiments"].items():
        if not re.fullmatch(r"[a-z][a-z0-9-]+", name) or not spec.get("commands") or not spec.get("outputs"):
            raise ValueError(f"incomplete experiment: {name}")
        freeze = spec.get("registration")
        if freeze is not None and (not re.fullmatch("[0-9a-f]{40}", freeze["commit"])
                                  or any(p not in spec["inputs"] for p in
                                         [freeze["path"], *freeze.get("companion_paths", [])])):
            raise ValueError(f"invalid registration: {name}")
        if spec["trials"] not in [p["reference"] for p in spec["outputs"]]:
            raise ValueError(f"unregistered trials: {name}")
        for command in spec["commands"]:
            if not command or not re.fullmatch(r"qlab\.[a-zA-Z0-9_]+", command[0]):
                raise ValueError(f"invalid Python module in {name}")
        referenced.update(spec["inputs"])
        for out in spec["outputs"]:
            referenced.add(out["reference"])
            local(ROOT, out["generated"])
            if out["compare"] not in {"json", "csv", "text", "binary", "figure", "benchmark"}:
                raise ValueError(f"unknown comparison for {out['reference']}")
    if referenced != set(catalog) or any(not re.fullmatch("[0-9a-f]{64}", h) for h in catalog.values()):
        raise ValueError("registry references and checksum catalogue disagree")
    for name in catalog:
        local(ROOT, name)
    return registry


def verify(registry, names, root=ROOT, *, include_outputs=True):
    required = set()
    for name in names:
        s = registry["experiments"][name]
        required.update(s["inputs"])
        if include_outputs:
            required.update(o["reference"] for o in s["outputs"])
    failures = []
    for path in sorted(required):
        ref = local(root, path)
        if not ref.is_file() or digest(ref) != registry["sha256"][path]:
            failures.append(path)
    if failures:
        raise ValueError("Missing or modified registered evidence: " + ", ".join(failures))
    return len(required)


def verify_registrations(registry, root=ROOT):
    """Check each research protocol's actual committed contents in a full Git clone."""
    n = 0
    for spec in registry["experiments"].values():
        reg = spec["registration"]
        if reg is None:
            continue
        path, commit = reg["path"], reg["commit"]
        result = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root)
        if result.returncode:
            raise ValueError(f"registration commit unavailable in checkout history: {commit}")
        for frozen in [path, *reg.get("companion_paths", [])]:
            blob = subprocess.check_output(["git", "show", f"{commit}:{frozen}"], cwd=root)
            if hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest() != registry["sha256"][frozen]:
                raise ValueError(f"frozen protocol no longer matches registration: {frozen}")
        n += 1
    return n


def equivalent(a, b, name="root"):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            equivalent(a[k], b[k], f"{name}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a,b)):
            equivalent(x, y, f"{name}[{i}]")
    elif type(a) is bool or type(b) is bool:
        if type(a) != type(b) or a != b:
            raise ValueError(f"different Boolean value at {name}")
    elif isinstance(a,(float,int)) and isinstance(b,(float,int)):
        if type(a) is int:
            same = a == b
        else:
            same = math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-10)
        if not same:
            raise ValueError(f"different numeric value at {name}: {a} vs {b}")
    elif type(a) != type(b) or a != b:
        raise ValueError(f"different value at {name}")


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    def scalar(x):
        if re.fullmatch(r"[+-]?(0|[1-9]\d*)", x):
            return int(x)
        if re.fullmatch(r"[+-]?0\d+", x):
            return x  # identifiers with significant leading zeros
        try:
            v = float(x)
            return v if math.isfinite(v) else x
        except ValueError:
            return x
    return [[scalar(x) for x in line] for line in rows]


def compare_one(reference, generated, kind):
    if not generated.is_file():
        raise ValueError(f"missing regenerated artifact {generated.name}")
    if kind == "figure":
        from PIL import Image, ImageChops, ImageStat
        with Image.open(reference) as original, Image.open(generated) as reproduced:
            if original.format != "PNG" or reproduced.format != "PNG" or original.size != reproduced.size:
                raise ValueError(f"figure format or size changed: {reference.name}")
            # Compare the actual visible canvas. Area averaging tolerates small
            # antialiasing differences while preserving local missing traces.
            def canvas(im):
                rgba = im.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                white.alpha_composite(rgba)
                return white.convert("RGB")
            delta = ImageChops.difference(canvas(original), canvas(reproduced))
            tile_size = (math.ceil(delta.width / 32), math.ceil(delta.height / 32))
            tiles = delta.resize(tile_size, Image.Resampling.BOX)
            if max(ImageStat.Stat(delta).mean) > 1.0 or max(hi for _, hi in tiles.getextrema()) > 6:
                raise ValueError(f"rendered figure differs: {reference.name}")
        return "rendered figure content"
    if kind == "csv":
        equivalent(_csv(reference), _csv(generated), reference.name)
    elif kind in {"json", "benchmark"}:
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (reference,generated))
        if kind == "benchmark":
            for v in (a, b):
                for name in ("direct", "rolling"):
                    timed = v[name]
                    profile = timed.get("profile_separate_pass")
                    if (not timed["seconds"] or not all(math.isfinite(t) and t > 0 for t in timed["seconds"])
                        or not math.isclose(statistics.median(timed["seconds"]), timed["median_seconds"])
                        or type(timed["peak_traced_bytes"]) is not int or timed["peak_traced_bytes"] <= 0
                        or not profile or any(not p["function"] or type(p["calls"]) is not int or p["calls"] < 1
                            or not math.isfinite(p["self_seconds"]) or p["self_seconds"] < 0 for p in profile)):
                        raise ValueError("invalid timing or memory measurements")
                if (not math.isclose(v["direct"]["median_seconds"] / v["rolling"]["median_seconds"],
                                     v["median_speedup"]) or not 0 <= v["max_abs_error"] <= 1e-6):
                    raise ValueError("inconsistent benchmark summary")
                if not all(isinstance(v["environment"].get(k), str) and v["environment"][k]
                           for k in ("cpu", "system", "python", "numpy", "pandas")):
                    raise ValueError("missing benchmark environment")
            if not all(len(b[n]["seconds"]) == len(a[n]["seconds"]) for n in ("direct", "rolling")):
                raise ValueError("benchmark repetition count changed")
            stable = ("schema_version", "workload", "assets", "observations", "lookbacks",
                      "outputs", "valid", "first", "last", "frequency", "input_sha256", "method")
            a, b = ({key: record[key] for key in stable} for record in (a, b))
        elif reference.name == "study.json":
            # The mean study records interpreter/package metadata beside its measured results.
            for v in (a,b):
                v.pop("python_version")
                v.pop("versions")
        equivalent(a,b,reference.name)
    elif digest(reference) != digest(generated):
        raise ValueError(f"output differs: {reference.name}")
    return kind


def compare(spec, out, root=ROOT):
    for o in spec["outputs"]:
        yield o["reference"], compare_one(local(root,o["reference"]), local(out,o["generated"]), o["compare"])


def run(registry, name, destination, root=ROOT, source_cache=None):
    spec = registry["experiments"][name]
    verify(registry, [name], root)
    if source_cache is not None and "source_cache" not in spec:
        raise ValueError("this registered workflow has no external source cache")
    cache = source_cache.resolve() if source_cache else local(root, spec.get("source_cache", "."))
    destination = destination.resolve()
    if destination.exists():
        raise ValueError(f"choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qlab-", dir=destination.parent) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        started = datetime.now(timezone.utc)
        clock = time.perf_counter()
        for cmd in spec["commands"]:
            args = [s.replace("{out}", str(stage)).replace("{cache}", str(cache)) for s in cmd]
            subprocess.run([sys.executable, "-m", *args], cwd=root, check=True)
        checks = dict(compare(spec, stage, root))
        provenance = {"experiment":name, "protocol":spec.get("registration"), "commands":spec["commands"],
                      "started_utc":started.isoformat(), "elapsed_seconds":time.perf_counter()-clock,
                      "inputs_sha256":{p:registry["sha256"][p] for p in spec["inputs"]},
                      "environment":{"python":platform.python_version(), "system":platform.platform(),
                                     "cpu":platform.processor() or platform.machine()},
                      "comparisons":checks}
        (stage/"reproduction.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
        stage.rename(destination)
    return destination


def main():
    registry = validate(json.loads(REGISTRY.read_text(encoding="utf-8")))
    specs = registry["experiments"]
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("history")
    check = sub.add_parser("verify")
    check.add_argument("experiment", nargs="?", choices=sorted(specs))
    for command in ("run","compare"):
        s = sub.add_parser(command)
        s.add_argument("experiment", choices=sorted(specs))
        s.add_argument("output", type=Path)
        if command == "run":
            s.add_argument("--source-cache", type=Path, help="Use existing pinned microstructure archives")
    a = p.parse_args()
    if a.cmd == "list":
        for name,spec in specs.items():
            print(f"{name:<14} {spec['title']}")
    elif a.cmd == "history":
        print(f"Verified {verify_registrations(registry)} frozen Git registrations.")
    elif a.cmd == "verify":
        n = verify(registry, [a.experiment] if a.experiment else specs)
        print(f"Verified {n} registered inputs and artifacts.")
    elif a.cmd == "run":
        print(run(registry, a.experiment, a.output, source_cache=a.source_cache))
    else:
        verify(registry,[a.experiment])
        for path, kind in compare(specs[a.experiment], a.output):
            print(f"{kind:<35} {path}")


if __name__ == "__main__":
    main()
