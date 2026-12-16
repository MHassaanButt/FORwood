import importlib.util
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd


def _load():
    spec = importlib.util.spec_from_file_location("run_cv", Path("scripts") / "run_cv.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _result(run_id, skill=0.4):
    met = {f"{s}/{m}": {"mean": 0.5, "std": 0.01} for s in ("all", "FI", "NO", "SE", "testmix")
           for m in ("f1", "precision", "recall", "stem_rmse_dense")}
    met["all/off_skill"] = {"mean": skill, "std": 0.006}
    met["FI/off_skill"] = {"mean": 0.66, "std": 0.003}
    return {"run_id": run_id, "date": "2026-11-12", "git_sha": "abc1234",
            "config": {"stage": 13, "notes": "a, b"}, "data_version": "v1", "metrics": met}


def test_log_row_reads_the_run_metrics_and_marks_missing_ones():
    row = _load().log_row(_result("r1"), "r1.yaml")
    assert row["run_id"] == "r1" and row["skill"] == 0.4 and row["skill_sd"] == 0.006
    assert row["FI_skill"] == 0.66 and row["FI_f1_sd"] == 0.01 and row["notes"] == "a, b"
    assert pd.isna(row["SE_skill"]) and pd.isna(row["all_match_mae"])


def _append(args):
    log, k = args
    mod = _load()
    mod.append_log(mod.log_row(_result(f"r{k}"), "x.yaml"), log)


def test_runs_appending_at_the_same_time_keep_every_row(tmp_path):
    # regression: parallel runs rewrote the whole log at once, losing and garbling rows
    log = tmp_path / "log.csv"
    with Pool(8) as pool:
        pool.map(_append, [(log, k) for k in range(40)])
    d = pd.read_csv(log, dtype=str)
    assert sorted(d.run_id) == sorted(f"r{k}" for k in range(40))
    mod = _load()
    mod.append_log(mod.log_row(_result("r3", skill=0.5), "x.yaml"), log)
    d = pd.read_csv(log, dtype=str)
    assert len(d) == 40 and d.set_index("run_id").loc["r3", "skill"] == "0.5"
    assert json.dumps(list(d.columns)).count("notes") == 1


def test_source_state_is_clean_on_the_commit_and_archives_changes(tmp_path, monkeypatch):
    import subprocess
    import tarfile

    mod = _load()
    monkeypatch.chdir(tmp_path)

    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                       check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("a = 1\n")
    (tmp_path / "notes.txt").write_text("not source\n")
    git("add", "src/m.py")
    git("commit", "-q", "-m", "c")
    assert mod.source_state("r", tmp_path / "arch") == {"clean": True}
    (tmp_path / "src" / "m.py").write_text("a = 2\n")
    (tmp_path / "src" / "new.py").write_text("b = 1\n")
    st = mod.source_state("r", tmp_path / "arch")
    assert st["clean"] is False and set(st["changed"]) == {"src/m.py", "src/new.py"}
    with tarfile.open(st["archive"]) as tar:
        names = tar.getnames()
        patch = tar.extractfile("diff.patch").read().decode()
    assert names == ["diff.patch", "untracked/src/new.py"] and "+a = 2" in patch
