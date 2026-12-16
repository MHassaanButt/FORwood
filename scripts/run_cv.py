"""Grouped cross validation of one model.

usage: python scripts/run_cv.py --config configs/baseline.yaml

Writes results/runs/<run_id>.json, appends a row to results/log.csv, and with keep_oof: true in
the config also writes results/oof/<run_id>/. The run json records whether the source (src, scripts,
configs, tests) matched the commit when the run started; if not, the diff against HEAD and the
untracked source files are archived to cache/run_source/<run_id>_<time>.tar.gz (not tracked) and the
json names the archive and its sha256.
"""
import argparse
import hashlib
import io as _io
import json
import subprocess  # nosec B404
import sys
import tarfile
import time
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import cv, dataversion, io, models

SCOPES = ("all", "FI", "NO", "SE", "testmix")
LOG_METRICS = ("f1", "precision", "recall", "match_mae", "f1_pooled", "stem_rmse_dense",
               "stem_rmse_tree_dense", "stem_mae_dense", "stem_bias_dense", "stem_rmse_official")


def git_sha() -> str:
    """Short sha of HEAD, read from the repository files. Run after committing."""
    head = Path(".git/HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = Path(".git") / head[5:]
        if ref.exists():
            return ref.read_text().strip()[:7]
        for line in Path(".git/packed-refs").read_text().splitlines():
            if line.endswith(head[5:]):
                return line.split()[0][:7]
    return head[:7]


SOURCE_PATHS = ("src", "scripts", "configs", "tests")
ARCHIVE = Path("cache/run_source")


def _git(*args) -> str:
    """A fixed git command, no shell."""
    return subprocess.run(["git", *args], capture_output=True, text=True,  # nosec B603 B607
                          check=True).stdout


def source_state(run_id: str, archive_dir=ARCHIVE) -> dict:
    """{"clean": True} when the source paths match HEAD; else the changed paths and an archive of
    the diff (diff.patch) and the untracked source files. {"clean": None} when git fails."""
    try:
        status = _git("status", "--porcelain", "--", *SOURCE_PATHS)
        if not status.strip():
            return {"clean": True}
        diff = _git("diff", "HEAD", "--binary", "--", *SOURCE_PATHS)
        untracked = [p for p in _git("ls-files", "--others", "--exclude-standard", "--",
                                     *SOURCE_PATHS).splitlines() if p]
    except (OSError, subprocess.CalledProcessError) as e:
        return {"clean": None, "error": type(e).__name__}
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    f = archive_dir / f"{run_id}_{time.strftime('%Y%m%d_%H%M%S')}.tar.gz"
    tmp = f.with_name(f.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        data = diff.encode()
        info = tarfile.TarInfo("diff.patch")
        info.size, info.mtime, info.mode = len(data), int(time.time()), 0o600
        tar.addfile(info, _io.BytesIO(data))
        for p in untracked:
            tar.add(p, arcname=f"untracked/{p}")
    tmp.chmod(0o600)
    tmp.replace(f)
    return {"clean": False, "changed": [line[3:] for line in status.splitlines()],
            "archive": f.as_posix(), "archive_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


def log_row(result: dict, config_name: str) -> dict:
    """The results/log.csv row of a run, from its results/runs json."""
    cfg, met = result["config"], result["metrics"]

    def get(scope, metric, stat="mean"):
        k = f"{scope}/{metric}"
        return round(float(met[k][stat]), 5) if k in met else float("nan")

    row = {"run_id": result["run_id"], "date": result["date"], "git_sha": result["git_sha"],
           "stage": cfg["stage"], "config": config_name, "data_version": result["data_version"]}
    for s in SCOPES:
        for m in LOG_METRICS:
            row[f"{s}_{m}"] = get(s, m)
        row[f"{s}_f1_sd"] = get(s, "f1", "std")
        row[f"{s}_stem_rmse_sd"] = get(s, "stem_rmse_dense", "std")
    row["skill"] = get("all", "off_skill")
    row["skill_sd"] = get("all", "off_skill", "std")
    row["stem_rmse_pooled"] = get("all", "off_stem_rmse")
    for s in ("FI", "NO", "SE"):
        row[f"{s}_skill"] = get(s, "off_skill")
        row[f"{s}_off_f1"] = get(s, "off_f1")
        row[f"{s}_comb_f1"] = get(s, "off_comb_f1")
        row[f"{s}_stem_rmse_pooled"] = get(s, "off_stem_rmse")
    row["notes"] = cfg.get("notes", "")
    return row


def append_log(row: dict, log=Path("results/log.csv"), wait: float = 300.0) -> None:
    """Add or replace the row of a run. Runs finishing at the same time take turns, so none of
    them loses or garbles another's row. The lock is a folder next to the log (creating a folder
    is atomic on network file systems, where file locks can fail); one older than a minute is
    left over from a crashed run and is removed."""
    import time
    log = Path(log)
    lock = log.with_suffix(".lock")
    t0 = time.time()
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 60:
                    lock.rmdir()
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > wait:
                raise TimeoutError(f"{lock} is held") from None
            time.sleep(0.05)
    try:
        old = pd.read_csv(log, dtype=str) if log.exists() else pd.DataFrame()
        old = old[old.run_id != row["run_id"]] if len(old) else old
        tmp = log.with_suffix(".tmp")
        pd.concat([old, pd.DataFrame([row]).astype(str)], ignore_index=True).to_csv(tmp,
                                                                                    index=False)
        tmp.replace(log)
    finally:
        lock.rmdir()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="", help="appended to the run id, for reruns on other data")
    ap.add_argument("--no_oof", action="store_true", help="do not write out of fold files")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if set(cfg["test_mix"]) != set(io.SOURCES):
        raise ValueError(f"test_mix keys must be {io.SOURCES}, got {list(cfg['test_mix'])}")
    sha = git_sha()  # the code this run starts with, not the code at its end
    source = source_state(cfg["run_id"] + (f"_{a.tag}" if a.tag else ""))
    version = dataversion.use(cfg["data_root"])
    trees, stem, branch, report = io.load_train(cfg["data_root"])
    print("label cleaning:", report)
    wc, sc, wpred, spred, points, off = cv.collect(lambda: models.get_model(cfg), trees, stem, branch,
                                              cfg)
    long, agg = cv.summarise(wc, sc, cfg, trees, off)
    agg = agg.set_index(["scope", "metric"])

    run_id = cfg["run_id"] + (f"_{a.tag}" if a.tag else "")
    if cfg.get("keep_oof", False) and not a.no_oof:  # only the best run of a task keeps its out of fold files
        oof = Path("results/oof") / run_id
        oof.mkdir(parents=True, exist_ok=True)
        wpred.round(4).to_csv(oof / "whorls.csv", index=False)
        spred.round(5).to_csv(oof / "stem_official_grid.csv", index=False)
        points.round(5).to_csv(oof / "stem_points.csv", index=False)
    Path("results/runs").mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": run_id, "date": str(date.today()), "git_sha": sha, "source": source,
        "config": cfg,
        "label_cleaning": report, "data_version": version,
        "metrics": {f"{s}/{m}": {"mean": float(r["mean"]), "std": float(r["std"])}
                    for (s, m), r in agg.iterrows()},
        "per_repeat": long.round(6).to_dict("records"),
    }
    (Path("results/runs") / f"{run_id}.json").write_text(json.dumps(result, indent=1))

    append_log(log_row(result, Path(a.config).name))

    pd.set_option("display.width", 200)
    show = agg["mean"].unstack("scope")[list(SCOPES)]
    sd = agg["std"].unstack("scope")[list(SCOPES)]
    print(f"\n{run_id}  mean over {len(cfg['seeds'])} repeats, {cfg['n_folds']} folds, "
          f"tolerance {cfg['tolerance']} m")
    print(show.round(4).to_string())
    print("\nspread (std across repeats)")
    print(sd.round(4).to_string())


if __name__ == "__main__":
    main()
