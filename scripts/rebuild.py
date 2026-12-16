"""Rebuild everything from a dataset folder: audit, caches, stem and whorl CV, validated zip.

usage: python scripts/rebuild.py [--root dataset] [--old_root dataset_v0] [--tag TAG]
                                 [--list] [--only step,step]
       python scripts/rebuild.py --final [--list] [--only step,step]

Runs the steps in order on this machine and stops at the first failure. With --list it prints
the steps (name|resource class|command) without running anything. The tag is appended to the
run ids so a rebuild never overwrites earlier results; it defaults to the data version, and
--tag none adds no tag (for the main runs of a task). --final runs the shipped build instead
(pcw.rebuild.final_steps: pool rows, pool zips, final, no_cal); with ZIP_STAMPS_FROM set to a copy
of results/submissions the zips reuse its member timestamps and can be compared by sha256.
"""
import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, rebuild


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--old_root", default="dataset_v0")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.final:
        items = rebuild.final_steps()
    else:
        tag = "" if a.tag == "none" else (a.tag or dataversion.data_version(a.root))
        items = rebuild.steps(tag, a.root, a.old_root)
    if a.only:
        keep = set(a.only.split(","))
        items = [s for s in items if s.name in keep]
    if a.list:
        print(rebuild.format_steps(items))
        return
    for s in items:
        print(f"== step {s.name}: {' '.join(s.argv)}", flush=True)
        # every step in a process of its own: no state (installed views, memory caches) carries
        # over; a step that fails stops the chain
        subprocess.run([sys.executable, *s.argv], check=True)  # nosec B603
    print("rebuild finished")


if __name__ == "__main__":
    main()
