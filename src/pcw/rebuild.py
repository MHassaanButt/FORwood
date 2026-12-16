"""The ordered steps that rebuild everything from a dataset folder.

One list serves two runners: scripts/rebuild.py runs it step by step on one machine, and the
local job wrapper submits each step as a chained job. Each step names a script, its arguments and
a resource class (cpu_small, cpu, cpu_big or gpu). A step that fails stops the chain.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Step:
    name: str
    kind: str  # cpu_small, cpu, cpu_big or gpu
    argv: tuple  # script path first


def steps(tag: str, root: str = "dataset", old_root: str = "dataset_v0") -> list:
    """Audit, caches, stem CV, whorl CV and the validated zip, in order. An empty tag adds none."""
    tg = ("--tag", tag) if tag else ()
    out = [
        Step("version", "cpu_small", ("scripts/data_version.py", root)),
        Step("audit", "cpu_small", ("scripts/inspect_data.py", root, "results/audit",
                                    "--workers", "4")),
    ]
    if Path(old_root).is_dir():
        out.append(Step("label_diff", "cpu_small", ("scripts/diff_labels.py", old_root, root)))
    out += [
        Step("stem_data", "cpu_small", ("scripts/run_stem_data.py", root, "--workers", "4")),
        Step("whorl_data", "cpu_small", ("scripts/run_whorl_data.py", root, "--workers", "4")),
        Step("seq_data", "cpu_small", ("scripts/run_seq_data.py", root, "--workers", "4")),
        Step("insert_data", "cpu_small", ("scripts/run_insert_data.py", root, "--workers", "4")),
        Step("view_data", "cpu_small", ("scripts/run_view_data.py", root, "--workers", "4")),
        Step("stem_cv", "cpu", ("scripts/run_cv.py", "--config", "configs/stem_v6.yaml", *tg)),
        Step("whorl_cv", "gpu", ("scripts/run_cv.py", "--config", "configs/whorl_v7.yaml", *tg)),
        Step("zip", "gpu", ("scripts/make_submission.py", "--config", "configs/full_v8.yaml", *tg)),
    ]
    return out


FINAL = {"pool": "cache/tmp/pool34", "plan": "results/submissions/pool/plan.csv"}


def final_steps() -> list:
    """The shipped build from the cached nets, fold free caches and score dumps: the whorl rows of
    the pool candidates (final model with net seeds 0 to 2 and 0 to 4, the NO filters), the pool
    zips, final (FI threshold 0.37, SE current, NO avg filter at 1.1 F* / 2, stem_c6) and no_cal
    (final with the NO rows of the context decoder). Inputs kept from Task 34: the candidate lists
    (cache/tmp/pool34/lists.json) and the NO score dump final29m."""
    out = "results/audit"
    return [
        Step("pool_rows_s3", "cpu", ("scripts/pool_rows.py", "final", "--seeds", "0,1,2")),
        Step("pool_rows_s5", "cpu", ("scripts/pool_rows.py", "final", "--seeds", "0,1,2,3,4")),
        Step("pool_rows_no", "cpu", ("scripts/pool_rows.py", "no")),
        Step("pool_zips", "cpu_small", ("scripts/pool_zips.py", "--out",
                                        f"{out}/rebuild_pool_zips.txt")),
        Step("final", "cpu_small", ("scripts/combine_best.py", "--FI", "FI_thr37", "--SE", "SE_cur",
                                    "--NO", "NO_avg_110", "--check-out",
                                    f"{out}/rebuild_final.txt")),
        Step("final_scores", "cpu", ("scripts/final_scores.py", "--config",
                                     "configs/whorl_v10c.yaml", "--tag", "final39m", "--prof",
                                     "1")),
        Step("no_cal", "cpu_small", ("scripts/make_no_zip.py", "--base", "final", "--out", "no_cal",
                                     "--decoder", "context_matched", "--scores", "final39m",
                                     "--prof", "1", "--check-out", f"{out}/rebuild_no_cal.txt")),
    ]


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
