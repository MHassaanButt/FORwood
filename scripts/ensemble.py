"""The independent ensemble member (pcw.ensemble): features, heat, evaluation.

usage: python scripts/ensemble.py features [--workers 8] [--ids a,b]
       python scripts/ensemble.py heat --sets std:0,1,2 w:0,1 final [--seeds 0,1,2] [--part 0/4]
       python scripts/ensemble.py whorl [--workers 8]
       python scripts/ensemble.py no
       python scripts/ensemble.py stem [--repeats 0:10] [--workers 8]
       python scripts/ensemble.py report [--out results/audit/ensemble_report.txt]
       python scripts/ensemble.py build --stem FI
       python scripts/ensemble.py build_whorl --whorl SE

features  their per tree features of every training and test cloud (cached, parallel over trees)
heat      their nets of every inner and outer training set of the fold sets, each seed, with the heat
          of the trees each one predicts (cached); --part i/n takes every n-th net from the i-th
whorl     FI and SE variants (pcw.ensemble.fold_variants) on every saved fold model of the
          standard (repeats 0 to 2) and se_within (0 and 1) splits, parallel over folds; held out
          whorls to cache/tmp/t41/whorl_rows.csv, settings to whorl_params.csv
no        the NO decoder with their heat as a third tooth probability (pcw.no.cv_rows, matched),
          standard repeats 0 to 2; rows to cache/tmp/t41/no_rows.csv
stem      stem_c6, stem_c4 and their stem profile per outer fold of the standard split (FI by tree,
          SE by site, NO by plot), the member weights per source tuned on 3 inner folds
          (pcw.ensemble.stem_fold), parallel over folds; evaluation height errors to
          cache/tmp/t41/stem_rows.csv, weights to stem_weights.csv
report    tables and the decision rules from the saved rows (pcw.ensemble report helpers)
build     results/uploads/ens.zip = no_cal with the stem rows of the passing sources from the member
          average (pcw.ensemble.stem_lines), everything else byte identical; validator, sha256,
          README line
build_whorl  results/uploads/ens2.zip = no_cal with the FI stem rows of ens and the whorl rows of the
          given sources (SE) from the final model with the member blend (pcw.ensemble.final_whorls);
          the blend at weight 0 must reproduce the no_cal rows; validator, sha256, README line
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if len(sys.argv) > 1 and sys.argv[1] in ("whorl", "stem"):  # one thread per pool worker
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
import numpy as np
import yaml

from pcw import dataversion, ensemble, gates, io

CONFIG = Path("configs/whorl_v10c.yaml")
DATA = Path("dataset")
OUT = Path("cache/tmp/t41")
COLS = ["variant", "split", "repeat", "fold", "TreeID", "source", "Z"]


def clouds() -> dict:
    return {p.stem: p for split in ("train", "test") for p in sorted((DATA / split / "laz").glob("*.laz"))}


def _one(item):
    tid, path = item
    dataversion.use(DATA)
    t0 = time.time()
    return tid, ensemble.cache_features(tid, path), time.time() - t0


def stage_features(workers: int, ids) -> None:
    items = sorted(clouds().items())
    if ids:
        items = [x for x in items if x[0] in set(ids)]
    with Pool(workers) as pool:
        for i, (tid, status, sec) in enumerate(pool.imap_unordered(_one, items), 1):
            print(f"[{i}/{len(items)}] {tid}: {status} {sec:.1f}s", flush=True)


def fold_sets(names) -> list:
    cfg = yaml.safe_load(CONFIG.read_text())
    trees, _, _, _ = io.load_train(DATA)
    out = []
    for name in names:
        if name == "final":
            test = sorted(p.stem for p in (DATA / "test" / "laz").glob("*.laz"))
            out.append(ensemble.final_set(trees, cfg, test))
        else:
            split, reps = name.split(":")
            out += ensemble.sets(trees, cfg, split, [int(r) for r in reps.split(",")])
    return out


def labels() -> dict:
    _, _, branch, _ = io.load_train(DATA)
    return {t: np.sort(g.Z.to_numpy()) for t, g in branch.groupby("TreeID")}


def stage_heat(names, seeds, part: str) -> None:
    import torch
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    lab = labels()
    nets = {}
    for fs in fold_sets(names):
        for train, ids in ensemble.set_jobs(fs):
            for s in seeds:
                key = (tuple(sorted(train)), s)
                nets.setdefault(key, (train, s, []))[2].extend(ids)
    todo = sorted(nets.values(), key=lambda v: ensemble.net_key(v[0], v[1]))
    i, n = (int(x) for x in part.split("/"))
    todo = todo[i::n]
    print(f"{len(nets)} nets in all, {len(todo)} in this part", flush=True)
    t0 = time.time()
    for j, (train, s, ids) in enumerate(todo, 1):
        t1 = time.time()
        ensemble.fit_heat(train, list(dict.fromkeys(ids)), lab, s)
        print(f"net {j}/{len(todo)} seed {s} trees {len(train)} predicted {len(set(ids))} "
              f"{time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)


def _fold(path):
    """Rows and settings of the variants of one saved fold model."""
    import pandas as pd
    dataversion.use(DATA)
    cfg = yaml.safe_load(CONFIG.read_text())
    trees, _, branch, _ = io.load_train(DATA)
    src = dict(zip(trees.TreeID, trees.source))
    st = gates.load_fold(path)
    split = "std" if "_std_" in Path(path).name else "w"
    fs = next(x for x in ensemble.sets(trees, cfg, split, [st["repeat"]]) if x["fold"] == st["fold"])
    if set(fs["test"]) != set(st["test_ids"]) or set(fs["train"]) != set(st["model"].inner_comps):
        raise RuntimeError(f"{path}: the fold set {fs['name']} does not hold the fold's trees")
    heat = ensemble.fold_heat(fs, labels())
    rows, params = [], []
    for (source, v), m in ensemble.fold_variants(st, heat, src, branch).items():
        held = [t for t, s in zip(st["test_ids"], st["test_src"]) if s == source]
        got = gates.predict_rows(st, m, sources=(source,))
        rows += [(v, split, r, k, t, s, z) for r, k, t, s, z in got]
        rows += [(v, split, st["repeat"], st["fold"], t, source, np.nan) for t in held]  # empty trees
        p = m.params_by_source[source]
        params.append({"variant": v, "source": source, "split": split, "repeat": st["repeat"],
                       "fold": st["fold"], "thr": p["thr"], "gap": p["gap"], "w": p["w"],
                       "wj": p.get("wj", 0.0), "f1_inner": p["f1_inner"]})
    return pd.DataFrame(rows, columns=COLS), pd.DataFrame(params)


def stage_whorl(workers: int) -> None:
    import pandas as pd
    files = sorted(gates.FOLDS.glob("g29base_*_s[0-9]_f[0-9].pkl"))
    out = []
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_fold, files), 1):
            out.append(res)
            print(f"[{i}/{len(files)}] fold done", flush=True)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for j, name in enumerate(("whorl_rows", "whorl_params")):
        f = OUT / f"{name}.csv"
        pd.concat([o[j] for o in out]).to_csv(f, index=False)
        f.chmod(0o600)


def stage_no() -> None:
    from pcw import no
    cfg = yaml.safe_load(CONFIG.read_text())
    d = no.Data(prof_version="1")
    rows, conv = no.cv_rows(d, [0, 1, 2], "matched", ensemble.no_third(d, d.trees, cfg, labels()))
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for df, name in ((rows, "no_rows"), (conv, "no_fstar")):
        df.to_csv(OUT / f"{name}.csv", index=False)
        (OUT / f"{name}.csv").chmod(0o600)


def test_frame():
    import pandas as pd
    laz = DATA / "test" / "laz"
    test = pd.DataFrame({"TreeID": [p.stem for p in sorted(laz.glob("*.laz"))]})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = [io.tree_height(laz / f"{t}.laz") for t in test.TreeID]
    return test


def _stem_one(item):
    from pcw import cv
    r, k = item
    dataversion.use(DATA)
    trees, st2, br2, _ = io.load_train(DATA)
    _, st1, br1, _ = io.load_train("dataset_v0")
    fold = cv.folds_for(trees, {"split": "standard", "n_folds": 5, "fi_group": "tree"}, r)
    return ensemble.stem_fold(trees, test_frame(), {"v1": (st1, br1), "v2": (st2, br2)}, r, k,
                              fold)


def stage_stem(repeats, workers: int) -> None:
    import pandas as pd
    items = [(r, k) for r in repeats for k in range(5)]
    rows, wts = [], []
    with Pool(workers) as pool:
        for i, (e, w) in enumerate(pool.imap_unordered(_stem_one, items), 1):
            rows.append(e)
            wts += w
            print(f"[{i}/{len(items)}] stem fold done", flush=True)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for df, name in ((pd.concat(rows, ignore_index=True), "stem_rows"),
                     (pd.DataFrame(wts), "stem_weights")):
        df.to_csv(OUT / f"{name}.csv", index=False)
        (OUT / f"{name}.csv").chmod(0o600)


def stage_report(out: str) -> None:
    import pandas as pd

    from pcw import no, scoring, stemcand
    pd.set_option("display.width", 250)
    lines = []

    def say(x=""):
        print(x, flush=True)
        lines.append(str(x))

    trees, _, _, _ = io.load_train(DATA)
    heights = dict(zip(trees.TreeID, trees.height))
    lab = labels()
    rows = pd.read_csv(OUT / "whorl_rows.csv", dtype={"TreeID": str})
    params = pd.read_csv(OUT / "whorl_params.csv")
    # the base variants reproduce the saved CV runs of the shipped settings
    for source, tag in (("FI", "p34fi_thr37"), ("SE", "g29base")):
        for sp, reps in (("std", (0, 1, 2)), ("w", (0, 1))):
            for r in reps:
                ref = pd.read_csv(Path("cache/tmp/se_runs") / f"{tag}_{sp}_s{r}.csv", dtype={"TreeID": str})
                ref = ref[ref.source == source].sort_values(["TreeID", "Z"]).Z.to_numpy()
                new = rows[(rows.variant == "base") & (rows.source == source) & (rows.split == sp)
                           & (rows.repeat == r)].dropna().sort_values(["TreeID", "Z"]).Z.to_numpy()
                if len(ref) != len(new) or not np.allclose(ref, new, rtol=0, atol=1e-12):
                    raise RuntimeError(f"base {source} {sp} {r} does not reproduce {tag}")
    say("ENSEMBLE  diverse ensemble: an independent whorl model and stem estimator (no upload)")
    say("Member: third_party/cnn1d (source and licence in third_party/cnn1d/VENDOR.txt), its code with its")
    say("defaults; trained in every outer and inner fold, 3 seeds; every setting tuned in our inner folds.")
    say("Base rows reproduce the saved CV runs (FI threshold 0.37: p34fi_thr37; SE: g29base) exactly.")
    say()
    scores = pd.DataFrame(ensemble.tree_scores(rows, lab, heights))
    scores = scores.merge(rows.drop_duplicates(["TreeID"])[["TreeID", "source"]], on="TreeID")
    verdict = {}
    for source in ("FI", "SE"):
        sc = scores[scores.source == source]
        mix = scoring.mix_weights(sorted(sc.TreeID.unique())) if source == "SE" else None
        for sp, reps in (("std", "0 to 2"), ("w", "0 and 1")):
            name = {"std": "standard", "w": "se_within"}[sp]
            say(f"{source}  {name} repeats {reps}, {sc.TreeID.nunique()} trees"
                + (", test site mix weights" if mix is not None else ""))
            say(ensemble.whorl_table(sc, source, sp, mix).round(4).to_string())
            if mix is not None:
                say("  unweighted: " + ", ".join(
                    f"{v} {x:.4f}" for v, x in ensemble.whorl_table(sc, source, sp)["F1 0.05"].items()))
            for cand in [c for c in ("ens", "ens_thr", "alone") if c in set(sc.variant)]:
                r = ensemble.whorl_rule(sc, source, sp, cand, mix)
                say(f"  {cand} against base: gain {r['gain']:+.4f}, share {r['share']:.3f}, gain without the "
                    f"best group ({r['drop_group']}) {r['drop_gain']:+.4f}, rule {'PASS' if r['pass'] else 'fail'}")
                if cand == "ens":
                    verdict.setdefault(source, []).append(r["pass"])
            p = params[(params.source == source) & (params.split == sp) & (params.variant == "ens")]
            say("  blend weight chosen per fold: " + ", ".join(f"{k:g} x{v}" for k, v in
                                                            p.wj.value_counts().sort_index().items()))
            say()
        o = ensemble.overlap_table(rows, lab, heights, source, ["std"] if source == "FI" else ["std", "w"])
        say(f"{source} errors, base against their model alone (our decoder on their heat), all held out trees"
            f" and repeats{' (standard)' if source == 'FI' else ''}:")
        say(f"  our misses {o['miss_ours']}, of which they match {o['miss_ours_theirs_hit']} "
            f"({o['miss_ours_theirs_hit'] / max(o['miss_ours'], 1):.1%}); their misses {o['miss_theirs']}, of "
            f"which we match {o['miss_theirs_ours_hit']} ({o['miss_theirs_ours_hit'] / max(o['miss_theirs'], 1):.1%})")
        say(f"  our far false positives {o['far_ours']}, of which they have nothing within 5 cm "
            f"{o['far_ours_theirs_clear']} ({o['far_ours_theirs_clear'] / max(o['far_ours'], 1):.1%}); theirs "
            f"{o['far_theirs']}, of which we have nothing within 5 cm {o['far_theirs_ours_clear']} "
            f"({o['far_theirs_ours_clear'] / max(o['far_theirs'], 1):.1%})")
        say()
    say("Rule FI: gain at least +0.003 on the standard split (trees resampled, best tree removed); SE: at least")
    say("+0.003 on both splits (site mix, trees resampled inside sites, best site removed); 80 percent of")
    say("resamples. FI decision on the standard split; se_within shown for FI as a check (same FI folds).")
    fi_pass = verdict["FI"][0]
    se_pass = all(verdict["SE"])
    say(f"Verdict FI: {'PASS' if fi_pass else 'fail'}; SE: {'PASS' if se_pass else 'fail'}")
    say()
    # NO
    base = pd.read_csv("cache/tmp/no28/t41_nocv_rows.csv", dtype={"TreeID": str})
    new = pd.read_csv(OUT / "no_rows.csv", dtype={"TreeID": str})
    allr = pd.concat([base[base.decoder.isin(["context_matched@1", "matched@1"])], new])
    say("NO  standard repeats 0 to 2, 33 trees grouped by plot, official F1 at 0.05 m after the branch file round trip;")
    say("base context_matched@1 (no_cal); + = their heat as a third calibrated tooth probability (matched)")
    t = no.cv_table(allr, "context_matched@1")
    say(t.round(4).to_string())
    no_pass = bool(t.loc["context_matched+@1", "PASS"] == "yes")
    say(f"Verdict NO (context_matched+@1 against no_cal, gain at least +0.005): {'PASS' if no_pass else 'fail'}")
    say()
    # stem
    srows = pd.read_csv(OUT / "stem_rows.csv", dtype={"TreeID": str})
    wts = pd.read_csv(OUT / "stem_weights.csv")
    w = scoring.test_weights(trees, test_frame())
    var = ensemble.stem_variants(srows, wts)
    for m, f in (("c6", "q30"), ("c4", "track")):
        ref = pd.concat([pd.read_csv(p, dtype={"TreeID": str}) for p in sorted(Path("cache/tmp").glob(f"t38_fise_{f}_*.csv"))])
        mine = var[m][var[m].source != "NO"]
        k = ["repeat", "TreeID", "z"]
        mm = mine.merge(ref, on=k, suffixes=("", "_ref"))
        say(f"stem check: {m} FI and SE rows against the saved candidate {f} rows: {len(mm)} of {len(mine)} matched, "
            f"largest difference {np.abs(mm.e - mm.e_ref).max():.2e} m")
    tabs = {v: stemcand.group_table(e, w) for v, e in var.items()}
    say("STEM  standard split, repeats 0 to 9, v2 labels, official rule, test weights (pooled RMSE, m)")
    out_rows = []
    for v, tab in tabs.items():
        e = var[v]
        ww = e.TreeID.map(w).to_numpy(float)
        rec = {"variant": v, "pooled": stemcand.pooled_rmse(tab)}
        for s in ("FI", "SE", "NO"):
            rec[s] = stemcand.pooled_rmse(tab.xs(s, level="source", drop_level=False))
        fi_up = ((e.source == "FI") & (e.H >= 27.0) & (e.z >= 0.6 * e.H)).to_numpy()
        se_sh = ((e.source == "SE") & (e.H < 15.0)).to_numpy()
        for name, m in (("FI tall upper", fi_up), ("SE short", se_sh)):
            rec[name] = float(np.sqrt(np.sum(ww[m] * e.e.to_numpy()[m] ** 2) / np.sum(ww[m])))
        rec["bias"] = float(np.sum(ww * e.e) / np.sum(ww))
        out_rows.append(rec)
    say(pd.DataFrame(out_rows).set_index("variant").round(5).to_string())
    say("tall FI upper: trees of 27 m and more, z at least 0.6 H; SE short: trees under 15 m")
    say("weights tuned per fold (c6, c4, jk): " + "; ".join(
        f"{s} " + ", ".join(f"{a:g}/{b:g}/{c:g} x{n}" for (a, b, c), n in
                            g.groupby(["w_c6", "w_c4", "w_jk"]).size().items())
        for s, g in wts.groupby("source")))
    stem_pass = {}
    for v in ("ens", "a3", "jk", "c4"):
        r = ensemble.paired_all(tabs["c6"], tabs[v])
        per = {s: stemcand.paired_test(tabs["c6"], tabs[v], s) for s in ("FI", "SE", "NO")}
        say(f"  {v} against c6, all sources: gain {r['gain']:+.5f}, share {r['share']:.3f}, without the best group "
            f"({r['drop_group']}) {r['drop_gain']:+.5f}, rule {'PASS' if r['pass'] else 'fail'}; per source "
            + ", ".join(f"{s} {x['gain']:+.5f} ({'PASS' if x['pass'] else 'fail'})" for s, x in per.items()))
        stem_pass[v] = (r["pass"], {s: x["pass"] for s, x in per.items()})
    base_off = 0.011329260888591111  # stem_whorl_final (stem_c6), official
    cv_b = stemcand.pooled_rmse(tabs["c6"])
    say("ens per source (the rows of one source from ens, the others from c6), pooled over all sources:")
    for src in ("FI", "SE", "NO"):
        x = stemcand.paired_test(tabs["c6"], tabs["ens"], src)
        cv_s = stemcand.pooled_rmse(stemcand.swap(tabs["c6"], tabs["ens"], src))
        pred = float(np.sqrt(max(base_off ** 2 + cv_s ** 2 - cv_b ** 2, 0.0)))
        say(f"  {src}: pooled {cv_b:.5f} to {cv_s:.5f}, gain {x['gain']:+.5f}, share {x['share']:.3f}, without the "
            f"best group ({x['drop_group']}) {x['drop_gain']:+.5f}, rule {'PASS' if x['pass'] else 'fail'}; "
            f"predicted official {pred:.5f} m")
    cv_e = stemcand.pooled_rmse(tabs["ens"])
    pred = float(np.sqrt(max(base_off ** 2 + cv_e ** 2 - cv_b ** 2, 0.0)))
    say(f"Predicted official pooled RMSE of ens (all sources): {pred:.5f} m (official base 0.011329 plus the "
        f"CV change in mean square error, {cv_b:.5f} to {cv_e:.5f})")
    say(f"Verdict stem: all sources {'PASS' if stem_pass['ens'][0] else 'fail'}; per source "
        + ", ".join(f"{k} {'PASS' if v else 'fail'}" for k, v in stem_pass["ens"][1].items()))
    text = "\n".join(lines)
    Path(out).write_text(text + "\n")
    Path(out).chmod(0o600)
    import json
    (OUT / "verdict.json").write_text(json.dumps(
        {"FI": bool(fi_pass), "SE": bool(se_pass), "NO": no_pass, "stem": bool(stem_pass["ens"][0]),
         "stem_sources": stem_pass["ens"][1]}))


def stage_build(sources) -> None:
    import datetime
    import hashlib
    import io as _io
    import shutil

    import pandas as pd

    from pcw import scoring, stempool, submit
    sub = submit.SUBMISSIONS
    trees, st2, br2, _ = io.load_train(DATA)
    _, st1, br1, _ = io.load_train("dataset_v0")
    labels_ = {"v1": (st1, br1), "v2": (st2, br2)}
    laz = DATA / "test" / "laz"
    heights = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    w = scoring.test_weights(trees, test_frame())
    base_text = (sub / "no_cal" / submit.STEM_NAME).read_text()
    text = base_text
    for s in sources:
        new, wt, c6, _ = ensemble.stem_lines(s, trees, labels_, heights, w)
        if c6 != stempool.lines_of(base_text, s):
            raise RuntimeError(f"the c6 model does not reproduce the {s} lines of no_cal")
        text = stempool.replace_source(text, new, s)
        changed = sum(a != b for a, b in zip(stempool.lines_of(text, s), stempool.lines_of(base_text, s)))
        print(f"{s}: weights c6 {wt[0]:g}, c4 {wt[1]:g}, jk {wt[2]:g}; c6 lines reproduce no_cal; "
              f"{changed} of {len(new)} rows changed", flush=True)
    for s in ("FI", "SE", "NO"):
        if s not in sources and stempool.lines_of(text, s) != stempool.lines_of(base_text, s):
            raise RuntimeError(f"{s} rows changed")
    branch = pd.read_csv(sub / "no_cal" / submit.BRANCH_NAME, dtype={"TreeID": str})
    stem = pd.read_csv(_io.StringIO(text), dtype={"TreeID": str})
    zp = submit.write_upload(branch, stem, heights, sub / "ens")
    if (sub / "ens" / submit.BRANCH_NAME).read_bytes() != (sub / "no_cal" / submit.BRANCH_NAME).read_bytes():
        raise RuntimeError("whorl file differs from no_cal")
    b, st = submit.read_zip(zp)
    probs = submit.validate(b, st, heights)
    if probs or len(heights) != 64:
        raise RuntimeError(f"validator: {probs[:3]}")
    sha = hashlib.sha256(zp.read_bytes()).hexdigest()
    up = Path("results/uploads")
    shutil.copyfile(zp, up / "ens.zip")
    (up / "ens.zip").chmod(0o600)
    readme = up / "README.txt"
    lines = [x for x in readme.read_text().splitlines() if not x.startswith("ens.zip ")]
    lines.append(f"ens.zip {sha} {sub / 'ens'} {datetime.date.today().isoformat()}")
    readme.write_text("\n".join(lines) + "\n")
    print(f"ens.zip: no_cal with the {', '.join(sources)} stem rows of the member average; whorl file and "
          f"other stem rows byte identical to no_cal; validator 0 problems on 64 trees; sha256 {sha}")


def stage_build_whorl(sources) -> None:
    import datetime
    import hashlib
    import shutil
    import zipfile

    import pandas as pd

    os.environ["CACHED_NETS_ONLY"] = "1"
    from pcw import models, submit, tta
    sub = submit.SUBMISSIONS
    cfg = yaml.safe_load(Path("configs/full_v12.yaml").read_text())
    cfg["whorl"]["cnn"]["seeds"] = [0, 1, 2]
    dataversion.use(cfg["data_root"])
    trees, stem, branch, _ = io.load_train(cfg["data_root"])
    src = dict(zip(trees.TreeID, trees.source))
    laz = DATA / "test" / "laz"
    heights = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    tta.install()
    m = models.get_model(cfg).fit(trees, stem, branch)
    ecfg = yaml.safe_load(CONFIG.read_text())
    fs = ensemble.final_set(trees, ecfg, sorted(heights))
    inner = [(sorted(trees.TreeID.iloc[a]), sorted(trees.TreeID.iloc[b]))
             for a, b in m.inner_splits(trees, src)]
    if inner != [(sorted(a), sorted(b)) for a, b in fs["inner"]] or set(m.inner_comps) != set(trees.TreeID):
        raise RuntimeError("the inner splits of the final model are not those of the member nets")
    heat = ensemble.fold_heat(fs, labels())  # cached nets only (training is refused)
    old = pd.read_csv(sub / "no_cal" / submit.BRANCH_NAME, dtype={"TreeID": str})
    whorls = {t: g.Z.to_numpy(float) for t, g in old.groupby("TreeID", sort=False)}
    new = dict(whorls)
    for s in sources:
        hs = {t: h for t, h in heights.items() if io.source_from_name(t) == s}
        zero, _ = ensemble.final_whorls(m, src, branch, s, heat, hs, grid=(0.0,))
        same = all(np.array_equal(submit.serialized_whorls({t: z}, {t: hs[t]})[t], whorls[t])
                   for t, z in zero.items())
        if not same:
            raise RuntimeError(f"the weight 0 blend does not reproduce the {s} rows of no_cal")
        blend, par = ensemble.final_whorls(m, src, branch, s, heat, hs)
        new.update(blend)
        n0, n1 = sum(len(v) for v in zero.values()), sum(len(v) for v in blend.values())
        diff = sum(not np.array_equal(submit.serialized_whorls({t: blend[t]}, {t: hs[t]})[t], whorls[t])
                   for t in hs)
        print(f"{s}: weight 0 reproduces no_cal ({n0} rows); blend {n1} rows, {diff} of {len(hs)} trees "
              f"changed; settings { {k: float(v) for k, v in par.items()} }", flush=True)
    br = submit.format_branch({t: new[t] for t in whorls}, heights)
    stem_txt = pd.read_csv(sub / "ens" / submit.STEM_NAME, dtype={"TreeID": str})
    zp = submit.write_upload(br, stem_txt, heights, sub / "ens2")
    cal = sub / "no_cal"

    def rows(folder, name, srcs):
        txt = (folder / name).read_text().splitlines()[1:]
        return [x for x in txt if io.source_from_name(x.split(",")[0]) in srcs]

    keep = [s for s in ("FI", "SE", "NO") if s not in sources]
    out = sub / "ens2"
    if rows(out, submit.BRANCH_NAME, keep) != rows(cal, submit.BRANCH_NAME, keep):
        raise RuntimeError("whorl rows of the other sources differ from no_cal")
    if rows(out, submit.STEM_NAME, ("SE", "NO")) != rows(cal, submit.STEM_NAME, ("SE", "NO")):
        raise RuntimeError("SE or NO stem rows differ from no_cal")
    if rows(out, submit.STEM_NAME, ("FI",)) != rows(sub / "ens", submit.STEM_NAME, ("FI",)):
        raise RuntimeError("FI stem rows differ from ens")
    b, st = submit.read_zip(zp)
    probs = submit.validate(b, st, heights)
    if probs or len(heights) != 64:
        raise RuntimeError(f"validator: {probs[:3]}")
    with zipfile.ZipFile(Path("results/uploads/ens.zip")) as z:
        if z.read(submit.STEM_NAME) != (sub / "ens" / submit.STEM_NAME).read_bytes():
            raise RuntimeError("ens.zip stem file differs from the ens folder")
    sha = hashlib.sha256(zp.read_bytes()).hexdigest()
    up = Path("results/uploads")
    shutil.copyfile(zp, up / "ens2.zip")
    (up / "ens2.zip").chmod(0o600)
    readme = up / "README.txt"
    lines = [x for x in readme.read_text().splitlines() if not x.startswith("ens2.zip ")]
    lines.append(f"ens2.zip {sha} {out} {datetime.date.today().isoformat()}")
    readme.write_text("\n".join(lines) + "\n")
    print(f"ens2.zip: no_cal with the FI stem rows of ens and the {', '.join(sources)} whorl rows of the "
          f"member blend; FI and NO whorl rows and SE and NO stem rows byte identical to no_cal; "
          f"validator 0 problems on 64 trees; sha256 {sha}")


WHORL_SOURCES = ("SE",)  # build_whorl is checked only for the SE blend (weight 0 reproduces no_cal there)


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("features", "heat", "whorl", "no", "stem", "report", "build", "build_whorl"))
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--ids", default="")
    ap.add_argument("--sets", nargs="*", default=["std:0,1,2", "w:0,1", "final"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--repeats", default="0:10")
    ap.add_argument("--out", default="results/audit/ensemble_report.txt")
    ap.add_argument("--stem", nargs="*", default=[], help="sources whose stem rows change (build)")
    ap.add_argument("--whorl", nargs="*", default=["SE"], help="sources whose whorl rows change (build_whorl)")
    a = ap.parse_args(argv)
    if a.stage == "build_whorl":
        bad = sorted(set(a.whorl) - set(WHORL_SOURCES))
        if bad or not a.whorl:
            ap.error(f"build_whorl --whorl takes only {', '.join(WHORL_SOURCES)}; got "
                     f"{', '.join(bad) if bad else 'nothing'}")
    return a


def main() -> None:
    a = parse()
    dataversion.use(DATA)
    if a.stage == "features":
        stage_features(a.workers, [x for x in a.ids.split(",") if x])
    elif a.stage == "heat":
        stage_heat(a.sets, [int(s) for s in a.seeds.split(",")], a.part)
    elif a.stage == "whorl":
        stage_whorl(a.workers)
    elif a.stage == "no":
        stage_no()
    elif a.stage == "report":
        stage_report(a.out)
    elif a.stage == "build":
        stage_build(a.stem)
    elif a.stage == "build_whorl":
        stage_build_whorl(a.whorl)
    else:
        lo, hi = (int(x) for x in a.repeats.split(":"))
        stage_stem(range(lo, hi), a.workers)


if __name__ == "__main__":
    main()
