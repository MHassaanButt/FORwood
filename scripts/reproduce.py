"""Rebuild the benchmark entry (results/uploads/ens2.zip) from the competition data and compare.

usage: python scripts/reproduce.py run [--workers 8] [--only a,b] [--from step]
       python scripts/reproduce.py list [--workers 8]
       python scripts/reproduce.py step <name> [--workers 8]
       python scripts/reproduce.py part whorls_fise|whorls_no|stem
       python scripts/reproduce.py assemble
       python scripts/reproduce.py compare [--zip results/review/ens2_rebuilt.zip] [--ref ...]
       python scripts/reproduce.py weights manifest|pack|unpack|unpack-nets|diff [--file ...]
       python scripts/reproduce.py env

run       every step of pcw.rebuild.reproduce_steps in order, each in a process of its own, with
          the seeds and deterministic kernels of pcw.determinism; stops at the first failure.
          Wall time per step goes to results/review/steps.csv.
step      one step in this process (what run calls; a job wrapper can call it per step).
part      one row part of pcw.reproduce, saved to results/review/parts/<part>.json.
assemble  the zip results/review/ens2_rebuilt.zip from the parts, then compare.
compare   rows, values and sha256 against the entry; text to results/review/compare.txt.
weights   manifest --names F: the net outputs listed in F and the weights of their nets, with
          sha256, to results/review/weights_manifest.json; pack: those files into one tar; unpack:
          check the tar against the manifest and place the files in the cache (then run skips the
          training); unpack-nets: place the net files only, into a cache without predictions; diff:
          the recomputed predictions against the shipped ones.
env       versions, devices and the determinism settings to results/review/environment.txt.
The data folders must be ./dataset (FOR-wood v2) and ./dataset_v0 (the v1 labels); see REPRODUCE.md.
"""
import argparse
import csv
import os
import runpy
import subprocess  # nosec B404
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcw import determinism, rebuild, reproduce

STEPS_CSV = reproduce.OUT / "steps.csv"


def steps(workers: int) -> list:
    return rebuild.reproduce_steps(workers)


def one_step(name: str, workers: int) -> None:
    """Run one step here: determinism first, then the step's script as __main__."""
    by = {s.name: s for s in steps(workers)}
    if name not in by:
        raise SystemExit(f"unknown step {name}; steps: {', '.join(by)}")
    s = by[name]
    determinism.setup()
    t0 = time.time()
    argv = sys.argv
    sys.argv = [s.argv[0], *s.argv[1:]]
    try:
        runpy.run_path(str(ROOT / s.argv[0]), run_name="__main__")
    finally:
        sys.argv = argv
    sec = time.time() - t0
    reproduce.OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    new = not STEPS_CSV.exists()
    with STEPS_CSV.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step", "kind", "seconds", "finished"])
        w.writerow([s.name, s.kind, round(sec, 1), time.strftime("%Y-%m-%d %H:%M:%S")])
    print(f"step {s.name} done in {sec:.0f} s", flush=True)


def run(workers: int, only: str, start: str) -> None:
    items = steps(workers)
    names = [s.name for s in items]
    if start:
        if start not in names:
            raise SystemExit(f"unknown step {start}")
        items = items[names.index(start):]
    if only:
        keep = set(only.split(","))
        items = [s for s in items if s.name in keep]
    for s in items:
        print(f"== step {s.name}: {' '.join(s.argv)}", flush=True)
        subprocess.run([sys.executable, str(Path(__file__)), "step", s.name,  # nosec B603
                        "--workers", str(workers)], check=True, cwd=ROOT)
    print("reproduce finished; see results/review/compare.txt", flush=True)


def part(name: str) -> None:
    fn = {"whorls_fise": reproduce.whorls_fise, "whorls_no": reproduce.whorls_no,
          "stem": reproduce.stem_parts}[name]
    f = reproduce.save_part(name, fn())
    print(f"{name}: {f}", flush=True)


def compare(new: Path, ref: Path) -> bool:
    res = reproduce.compare(new, ref)
    text = reproduce.report(res)
    out = reproduce.OUT / "compare.txt"
    out.write_text(text + "\n")
    out.chmod(0o600)
    print(text, flush=True)
    return bool(res.get("csv_identical"))


def assemble() -> None:
    p = reproduce.assemble(reproduce.load_part("whorls_fise"), reproduce.load_part("whorls_no"),
                           reproduce.load_part("stem"))
    print(f"wrote {p}", flush=True)
    compare(p, reproduce.ENTRY["zip"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "list", "step", "part", "assemble", "compare", "weights",
                                    "env"))
    ap.add_argument("name", nargs="?", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--from", dest="start", default="")
    ap.add_argument("--zip", default=str(reproduce.REBUILT))
    ap.add_argument("--ref", default=str(reproduce.ENTRY["zip"]))
    ap.add_argument("--file", default="ens2_weights.tar")
    ap.add_argument("--names", default="", help="weights manifest: file of the net outputs to ship")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "run":
        run(a.workers, a.only, a.start)
    elif a.cmd == "list":
        print(rebuild.format_steps(steps(a.workers)))
    elif a.cmd == "step":
        one_step(a.name, a.workers)
    elif a.cmd == "part":
        determinism.setup()
        part(a.name)
    elif a.cmd == "assemble":
        assemble()
    elif a.cmd == "compare":
        sys.exit(0 if compare(Path(a.zip), Path(a.ref)) else 1)
    elif a.cmd == "weights":
        print("\n".join(reproduce.weights(a.name, Path(a.file), Path(a.names) if a.names
                                          else None)), flush=True)
    else:
        text = reproduce.environment(determinism.setup())
        out = reproduce.OUT / "environment.txt"
        reproduce.OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
        out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
