"""The ordered steps that rebuild the entry from the data folders.

scripts/reproduce.py runs them one by one, and a job wrapper can submit each step as a job of its own.
Each step names a script, its arguments and a resource class (cpu_small, cpu, cpu_big or gpu). A step
that fails stops the chain.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    name: str
    kind: str  # cpu_small, cpu, cpu_big or gpu
    argv: tuple  # script path first


def format_steps(items) -> str:
    """One line per step: name|kind|arguments, for the job wrapper."""
    return "\n".join(f"{s.name}|{s.kind}|{' '.join(s.argv)}" for s in items)


REPRO_TMP = "cache/tmp/reproduce"
GPU_STEPS = ("nets_s0", "nets_s1", "nets_s2", "member_nets")


def reproduce_steps(workers: int = 8) -> list:
    """The rebuild of the entry ens2 from the data folders (dataset: FOR-wood v2, dataset_v0: the v1
    labels), every step a process of its own: per tree caches, the nets (GPU), the NO score dump,
    the three row parts (pcw.reproduce), the zip and its comparison with results/uploads/ens2.zip.
    Steps whose outputs are cached skip their work, so the shipped nets (the weights bundle) turn
    the GPU steps into loads."""
    w = ("--workers", str(int(workers)))
    r = "dataset"
    rep = "scripts/reproduce.py"
    out = [
        Step("version", "cpu_small", ("scripts/data_version.py", r, "--out", "results/review")),
        Step("stem_data", "cpu_small", ("scripts/run_stem_data.py", r, *w, "--out", REPRO_TMP)),
        Step("whorl_data", "cpu_small", ("scripts/run_whorl_data.py", r, *w)),
        Step("seq_data", "cpu_small", ("scripts/run_seq_data.py", r, *w)),
        Step("view_data", "cpu_small", ("scripts/run_view_data.py", r, *w)),
        Step("insert_data", "cpu_small", ("scripts/run_insert_data.py", r, *w)),
        Step("inner_data", "cpu_small", ("scripts/run_inner_data.py", *w)),
        Step("tooth_data", "cpu_small", ("scripts/run_notooth_data.py", r, "--with_test",
                                         "--version", "1")),
        Step("member_features", "cpu_small", ("scripts/ensemble.py", "features", *w)),
    ]
    out += [Step(f"nets_s{s}", "gpu", ("scripts/train_final.py", "--net_seed", str(s),
                                       "--units", "0,1,2,3")) for s in (0, 1, 2)]
    out += [
        Step("member_nets", "gpu", ("scripts/ensemble.py", "heat", "--sets", "final",
                                    "--seeds", "0,1,2")),
        Step("no_scores", "cpu", ("scripts/final_scores.py", "--config", "configs/whorl_v10c.yaml",
                                  "--tag", "final39m", "--prof", "1")),
        Step("whorls_fise", "cpu", (rep, "part", "whorls_fise")),
        Step("whorls_no", "cpu", (rep, "part", "whorls_no")),
        Step("stem", "cpu", (rep, "part", "stem")),
        Step("zip", "cpu_small", (rep, "assemble")),
    ]
    return out
