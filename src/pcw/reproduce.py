"""Rebuild of the benchmark entry (results/uploads/ens2.zip) from the competition data.

Every row is computed from models fitted here; no earlier submission file is read. Parts:
  whorls_fise  the final whorl model (configs/full_v12.yaml: all training trees, net seeds 0 to 2,
               mirror views for FI and SE). FI: threshold fixed at 0.37, the other FI settings tuned
               on the inner components. SE: the member heat (pcw.ensemble, their 1D CNN, 3 seeds)
               blended in, blend weight and SE settings tuned on the inner components.
  whorls_no    the NO context decoder (pcw.no.final_context) on the score dump of the final model
               (scripts/final_scores.py, tag final39m) and tooth profiles version 1.
  stem         FI: the member average of c6 (q30 radius), c4 (tracked radius) and their profile,
               weights tuned on 3 inner folds of the training trees (pcw.ensemble.stem_lines);
               SE: c6; NO: c4 plus the offset of 3 inner folds (pcw.nostem c4_offset). The FI and
               SE stem model is trained on the v1 labels (dataset_v0), the rest on v2.
  assemble     the two csv files in sorted tree order and the zip, member timestamps of the entry.
  compare      the rebuilt zip against the entry: rows, values and sha256.
Paths are relative to the repository root, where dataset/ and dataset_v0/ hold the data.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from pcw import io, scoring, submit

DATA, DATA_V1 = Path("dataset"), Path("dataset_v0")
OUT = Path("results/review")
PARTS = OUT / "parts"
ENTRY = {"name": "ens2", "zip": Path("results/uploads/ens2.zip"),
         "zip_sha256": "f610cad13b5f3dd1cb739f756a516b1a53f1dc5dd326e41280bb38bcfc4debc9",
         "stamp": (2026, 12, 7, 22, 6, 42)}
REBUILT = OUT / "ens2_rebuilt.zip"
FINAL_CONFIG = Path("configs/full_v12.yaml")
NO_CONFIG = Path("configs/whorl_v10c.yaml")  # the same whorl settings; final_scores reads it
NET_SEEDS = (0, 1, 2)
FI_THR = 0.37
NO_TAG, NO_PROF = "final39m", "1"
NO_OFFSET_SERIALIZED = False  # the base stem file fitted the NO offset before CV scored rounded rows
N_TEST = 64


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_heights(root: Path = DATA) -> dict:
    """Test tree to height above ground (file header), in sorted name order."""
    laz = Path(root) / "test" / "laz"
    out = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    if len(out) != N_TEST:
        raise ValueError(f"expected {N_TEST} test clouds in {laz}, found {len(out)}")
    return out


def of_source(heights: dict, source: str) -> dict:
    return {t: h for t, h in heights.items() if io.source_from_name(t) == source}


def save_part(name: str, obj) -> Path:
    PARTS.mkdir(mode=0o700, parents=True, exist_ok=True)
    f = PARTS / f"{name}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    tmp.chmod(0o600)
    tmp.replace(f)
    return f


def load_part(name: str):
    return json.loads((PARTS / f"{name}.json").read_text())


def _whorl_lists(d: dict) -> dict:
    """{tree: heights} as plain float lists (json keeps every bit of a float)."""
    return {t: [float(z) for z in np.ravel(np.asarray(v, float))] for t, v in d.items()}


# ------------------------------------------------------------------ whorls
def final_model():
    """The final whorl model fitted on all training trees (nets must be cached)."""
    import yaml

    from pcw import dataversion, models, tta
    cfg = yaml.safe_load(FINAL_CONFIG.read_text())
    cfg["whorl"]["cnn"]["seeds"] = list(NET_SEEDS)
    dataversion.use(cfg["data_root"])
    trees, stem, branch, _ = io.load_train(cfg["data_root"])
    tta.install()
    m = models.get_model(cfg).fit(trees, stem, branch)
    return m, trees, branch


def whorls_fise() -> dict:
    """FI and SE whorls of the test trees and the settings chosen for them."""
    import yaml

    from pcw import ensemble, gates
    heights = test_heights()
    m, trees, branch = final_model()
    src = dict(zip(trees.TreeID, trees.source))
    fi_h, se_h = of_source(heights, "FI"), of_source(heights, "SE")
    v = gates.with_fixed_thr({"model": m}, src, branch, "FI", FI_THR)
    fi = {t: v.predict_whorls("FI", h, t) for t, h in fi_h.items()}
    ecfg = yaml.safe_load(NO_CONFIG.read_text())
    fs = ensemble.final_set(trees, ecfg, sorted(heights))
    inner = [(sorted(trees.TreeID.iloc[a]), sorted(trees.TreeID.iloc[b]))
             for a, b in m.inner_splits(trees, src)]
    if inner != [(sorted(a), sorted(b)) for a, b in fs["inner"]]:
        raise RuntimeError("the inner splits of the final model are not those of the member nets")
    lab = {t: np.sort(g.Z.to_numpy()) for t, g in branch.groupby("TreeID")}
    heat = ensemble.fold_heat(fs, lab)
    se, se_par = ensemble.final_whorls(m, src, branch, "SE", heat, se_h)
    settings = {"FI": {k: float(x) for k, x in v.params_by_source["FI"].items()},
                "SE": {k: float(x) for k, x in se_par.items()}}
    return {"FI": _whorl_lists(fi), "SE": _whorl_lists(se), "settings": settings}


def whorls_no() -> dict:
    """NO whorls of the test trees from the context decoder."""
    from pcw import dataversion, no
    dataversion.use(DATA)
    heights = test_heights()
    d = no.Data(prof_version=NO_PROF)
    kept, info = no.final_context(d, of_source(heights, "NO"), NO_TAG)
    return {"NO": _whorl_lists(kept), "info": info}


# ------------------------------------------------------------------ stem
def _lines(profiles: dict, source: str) -> list:
    text = submit.format_stem(profiles).to_csv(index=False)
    return [x for x in text.splitlines()[1:] if io.source_from_name(x.split(",")[0]) == source]


def stem_parts() -> dict:
    """Stem lines per source: FI member average, SE c6, NO c4 with the offset."""
    from pcw import dataversion, ensemble, nostem, scoring, stemcand
    from pcw import stem as stem_mod
    dataversion.use(DATA)
    trees, st2, br2, _ = io.load_train(DATA)
    _, st1, br1, _ = io.load_train(DATA_V1)
    labels = {"v1": (st1, br1), "v2": (st2, br2)}
    heights = test_heights()
    test = pd.DataFrame({"TreeID": list(heights)})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = list(heights.values())
    weights = scoring.test_weights(trees, test)
    # crown and stem class data of the NO clouds (cached; the stem models of every source read them)
    for t in trees.TreeID[trees.source == "NO"]:
        stem_mod.crown_data(t, DATA / "train" / "laz" / f"{t}.laz")
    for t in of_source(heights, "NO"):
        stem_mod.crown_data(t, DATA / "test" / "laz" / f"{t}.laz")
    fi, wt, _, _ = ensemble.stem_lines("FI", trees, labels, heights, weights)
    q30 = stem_mod.StemModel(**stemcand.STEM_KW, radius="q30").fit(trees, st1, br1)
    se_names = list(of_source(heights, "SE"))
    se = _lines(submit.predict_trees(q30, se_names, heights)[1], "SE")
    # the offset as stem_c6 was built: errors of the unrounded c4 profiles (NO_OFFSET_SERIALIZED)
    fitted = nostem.fit_candidates(trees, labels, weights, 3, offset_serialized=NO_OFFSET_SERIALIZED)
    prof = {t: scoring.extend_above_top(*nostem.profile(fitted, "c4_offset", t, h), h)
            for t, h in of_source(heights, "NO").items()}
    return {"FI": fi, "SE": se, "NO": _lines(prof, "NO"),
            "settings": {"FI_weights_c6_c4_member": [float(x) for x in wt],
                         "NO_offset": float(fitted.get("c4_offset_b", float("nan")))}}


# ------------------------------------------------------------------ zip
def assemble(fise: dict, no_part: dict, stem: dict, out: Path = REBUILT, heights=None) -> Path:
    """Both csv files in sorted tree order and the zip with the entry's member timestamps.
    heights: test tree to height (default: read from the test clouds)."""
    heights = test_heights() if heights is None else dict(sorted(heights.items()))
    whorls = {}
    for t in heights:
        s = io.source_from_name(t)
        z = (no_part["NO"] if s == "NO" else fise[s]).get(t, [])
        whorls[t] = np.asarray(z, float)
    branch = submit.format_branch(whorls, heights)
    by_tree = {}
    for s in ("FI", "SE", "NO"):
        for line in stem[s]:
            by_tree.setdefault(line.split(",")[0], []).append(line)
    missing = [t for t in heights if t not in by_tree]
    if missing:
        raise ValueError(f"no stem rows for {missing[:5]}")
    text = "\n".join(["TreeID,Z,D"] + [x for t in heights for x in by_tree[t]]) + "\n"
    stem_df = submit.parse_csv(text)
    out = Path(out)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamps = {submit.BRANCH_NAME: ENTRY["stamp"], submit.STEM_NAME: ENTRY["stamp"]}
    submit.write_zip(branch, stem_df, heights, out, stamps=stamps)
    out.chmod(0o600)
    return out


# ------------------------------------------------------------------ comparison
def _members(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in sorted(z.namelist())}


def compare_csv(name: str, new: bytes, ref: bytes) -> dict:
    """Row by row comparison of one member: counts, identical lines, keys, largest value change."""
    a, b = new.decode().splitlines(), ref.decode().splitlines()
    same = sum(x == y for x, y in zip(a[1:], b[1:]))
    out = {"file": name, "rows_new": len(a) - 1, "rows_ref": len(b) - 1,
           "identical_rows": same, "same_header": a[:1] == b[:1], "sha256_new": sha256(new), "sha256_ref": sha256(ref),
           "identical": new == ref}
    da, db = submit.parse_csv(new), submit.parse_csv(ref)
    if name == submit.BRANCH_NAME:
        out["trees_with_other_rows"] = sorted(
            t for t in set(da.TreeID) | set(db.TreeID)
            if not np.array_equal(da.Z[da.TreeID == t].to_numpy(), db.Z[db.TreeID == t].to_numpy()))
        out["max_abs_dz_same_count"] = _max_dz(da, db)
        out["agreement_f1"] = agreement_f1(da, db)
    else:
        m = da.merge(db, on=["TreeID", "Z"], how="outer", suffixes=("_new", "_ref"),
                     indicator=True)
        both = m[m["_merge"] == "both"]
        out["keys_only_new"] = int((m["_merge"] == "left_only").sum())
        out["keys_only_ref"] = int((m["_merge"] == "right_only").sum())
        dd = (both.D_new - both.D_ref).abs()
        out["max_abs_dd"] = float(dd.max()) if len(dd) else 0.0
        out["rows_dd_nonzero"] = int((dd > 0).sum())
    return out


def agreement_f1(da, db, tol: float = scoring.TOL) -> dict:
    """Whorl F1 of the rebuilt rows against the entry rows per source (the scorer's matching
    within tol): the size of a difference in benchmark terms. 1.0 when the whorls agree."""
    n = {}
    for t in sorted(set(da.TreeID) | set(db.TreeID)):
        a, b = da.Z[da.TreeID == t].to_numpy(), db.Z[db.TreeID == t].to_numpy()
        s = io.source_from_name(str(t))
        m = len(scoring.match_whorls(a, b, tol))
        c = n.setdefault(s, [0, 0, 0])
        c[0], c[1], c[2] = c[0] + m, c[1] + len(a), c[2] + len(b)
    return {s: (2 * m / (x + y) if x + y else 1.0) for s, (m, x, y) in sorted(n.items())}


def _max_dz(da, db) -> float:
    """Largest height change between trees with the same number of whorls (0 when all equal)."""
    worst = 0.0
    for t, g in da.groupby("TreeID"):
        r = db.Z[db.TreeID == t].to_numpy()
        if len(r) == len(g):
            worst = max(worst, float(np.max(np.abs(g.Z.to_numpy() - r))) if len(r) else 0.0)
    return worst


def compare(new_zip: Path, ref_zip: Path = ENTRY["zip"]) -> dict:
    new_b, ref_b = Path(new_zip).read_bytes(), Path(ref_zip).read_bytes()
    a, b = _members(new_zip), _members(ref_zip)
    if sorted(a) != sorted(b):
        return {"identical": False, "members_new": sorted(a), "members_ref": sorted(b)}
    files = [compare_csv(n, a[n], b[n]) for n in sorted(a)]
    return {"zip_sha256_new": sha256(new_b), "zip_sha256_ref": sha256(ref_b),
            "zip_identical": new_b == ref_b, "csv_identical": all(f["identical"] for f in files),
            "files": files}


def report(res: dict) -> str:
    """The comparison as plain lines."""
    lines = [f"rebuilt zip sha256 {res.get('zip_sha256_new')}",
             f"entry   zip sha256 {res.get('zip_sha256_ref')}",
             (f"zip identical: {res.get('zip_identical')}; both csv files identical: "
              f"{res.get('csv_identical')}")]
    for f in res.get("files", []):
        lines.append(f"{f['file']}: rows {f['rows_new']} (entry {f['rows_ref']}), identical rows "
                     f"{f['identical_rows']}, sha256 {f['sha256_new'][:16]} (entry "
                     f"{f['sha256_ref'][:16]})")
        if "trees_with_other_rows" in f:
            lines.append(f"  trees whose whorls differ: {len(f['trees_with_other_rows'])} "
                         f"{f['trees_with_other_rows'][:10]}; largest height change where the count "
                         f"is equal {f['max_abs_dz_same_count']:.4f} m")
            if "agreement_f1" in f:
                lines.append("  whorl F1 of the rebuilt rows against the entry rows (5 cm): " + ", ".join(
                    f"{s} {v:.4f}" for s, v in f["agreement_f1"].items()))
        else:
            lines.append(f"  heights only in the rebuilt file {f['keys_only_new']}, only in the entry "
                         f"{f['keys_only_ref']}; rows with another D {f['rows_dd_nonzero']}, largest "
                         f"change {f['max_abs_dd']:.5f} m")
    lines.append("RESULT: " + ("EXACT (zip sha256 equal)" if res.get("zip_identical") else
                               "csv files identical, zip container differs" if res.get("csv_identical")
                               else "DIFFERENT"))
    return "\n".join(lines)


# ------------------------------------------------------------------ environment
PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "lightgbm", "torch", "laspy", "lazrs",
            "pyyaml", "tqdm", "matplotlib")


def environment(det: dict) -> str:
    """Versions, processor, devices and determinism settings (no host or user names)."""
    import platform
    import zlib
    from importlib import metadata
    lines = [f"python {platform.python_version()} ({platform.python_implementation()})",
             f"system {platform.system()} {platform.release()} {platform.machine()}",
             f"zlib {zlib.ZLIB_RUNTIME_VERSION} (deflate of the zip members)"]
    cpu = ""
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next((x.split(":", 1)[1].strip() for x in info.read_text().splitlines()
                    if x.startswith("model name")), "")
    lines.append(f"cpu {cpu or platform.processor()}, {len(_affinity())} cores available")
    for p in PACKAGES:
        try:
            lines.append(f"{p} {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{p} not installed")
    try:
        import torch
        lines.append(f"cuda (torch build) {torch.version.cuda}, cudnn {torch.backends.cudnn.version()}, "
                     f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    except ImportError:
        pass
    lines.append("determinism " + ", ".join(f"{k} {v}" for k, v in sorted(det.items())))
    return "\n".join(lines)


def _affinity() -> set:
    import os
    return os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count()))


# ------------------------------------------------------------------ weights bundle
MANIFEST = OUT / "weights_manifest.json"


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _safe_member(name: str, allowed: set) -> bool:
    p = Path(name)
    return name in allowed and not p.is_absolute() and ".." not in p.parts


def with_weights(names) -> list:
    """The net output files plus the weight file of every net they come from (our nets in cnn/,
    the member's in cnn1d/net/)."""
    out = set(names)
    for n in names:
        parts = n.split("/")
        if parts[0] in ("cnnpred", "mirror"):
            out.add(f"cnn/{parts[1]}.pt")
        elif parts[:2] == ["cnn1d", "heat"]:
            out.add(f"cnn1d/net/{Path(parts[2]).stem}.pt")
    return sorted(out)


NET_DIRS = ("cnn/", "cnn1d/net/")
PRED_DIRS = ("cnnpred", "mirror", "cnn1d/heat")
DIFF_REPORT = OUT / "inference_predictions.txt"


def is_net(name: str) -> bool:
    return name.startswith(NET_DIRS)


def cached_predictions(cache: Path) -> list:
    """Every file in the prediction caches under cache."""
    return sorted(p for d in PRED_DIRS for p in (Path(cache) / d).rglob("*") if p.is_file())


def array_diffs(new: Path, ref) -> dict:
    """{array name: absolute differences (flat)} of two npz files (ref: a path or a file object).
    The meta record is left out. Other names or shapes are an error."""
    with np.load(new, allow_pickle=False) as a, np.load(ref, allow_pickle=False) as b:
        keys = sorted(set(a.files) - {"_meta"})
        if keys != sorted(set(b.files) - {"_meta"}):
            raise ValueError(f"{new}: other arrays than the shipped file")
        out = {}
        for k in keys:
            x, y = a[k].astype(np.float64), b[k].astype(np.float64)
            if x.shape != y.shape:
                raise ValueError(f"{new} {k}: shape {x.shape}, shipped {y.shape}")
            out[k] = np.abs(x - y).ravel()
    return out


def prediction_diffs(cache: Path, tar: Path, names: list) -> list:
    """The prediction files under cache against the same files in the shipped tar, as report lines:
    per group the file counts and the largest and median absolute difference over all values. The
    groups are the folder and the quantity (heat: probability; off: offset in 1 cm bins)."""
    import io as stream
    import tarfile

    names = sorted(n for n in names if not is_net(n))
    missing = [n for n in names if not (Path(cache) / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} predictions were not regenerated: {missing[:5]}")
    values, files, same = {}, {}, {}
    with tarfile.open(tar, "r") as t:
        for n in names:
            folder = n.rsplit("/", 2)[0]  # cnnpred, mirror or cnn1d/heat
            if folder == "cnn1d":
                folder = "cnn1d/heat"
            d = array_diffs(Path(cache) / n, stream.BytesIO(t.extractfile(n).read()))
            files[folder] = files.get(folder, 0) + 1
            same[folder] = same.get(folder, 0) + all(not v.any() for v in d.values())
            for k, v in d.items():
                kind = "off" if k == "off" else "heat"  # cnn1d files hold one heat array per tree
                values.setdefault((folder, kind), []).append(v.astype(np.float32))
    lines = [f"{len(names)} prediction files regenerated and compared with the shipped ones"]
    lines += [f"{f}: {files[f]} files, {same[f]} with every value equal" for f in sorted(files)]
    totals = {}
    for (folder, kind), v in sorted(values.items()):
        x = np.concatenate(v)
        totals.setdefault(kind, []).append(x)
        lines.append(_diff_line(f"{folder} {kind}", x))
    lines += [_diff_line(f"all {kind}", np.concatenate(v)) for kind, v in sorted(totals.items())]
    return lines


def _diff_line(label: str, x: np.ndarray) -> str:
    if not len(x):
        return f"{label}: no values"
    return (f"{label}: {len(x)} values, largest difference {float(x.max()):.3g}, median "
            f"{float(np.median(x)):.3g}")


def weights(cmd: str, tar: Path, names_file: Path | None = None) -> list:
    """manifest: the files of names_file (paths under the data version cache folder, the net outputs
    the rebuild reads, as traced) and the weights of their nets, with sha256, from this repository's
    cache; pack: one tar of them; unpack: the tar checked against the manifest (names and sha256)
    and placed in this repository's cache. unpack-nets: the same check, but only the net files are
    placed, and the prediction caches must be empty, so every prediction comes from inference.
    diff: the predictions in the cache against those in the tar (report in DIFF_REPORT)."""
    import tarfile

    from pcw import dataversion
    dataversion.use(DATA)
    ver = dataversion.data_version()
    cache = dataversion.cache_dir("x").parent
    if cmd == "manifest":
        listed = [x.strip() for x in Path(names_file).read_text().splitlines() if x.strip()]
        names = with_weights(listed)
        missing = [n for n in names if not (cache / n).is_file()]
        if missing:
            raise FileNotFoundError(f"not in the cache: {missing[:5]}")
        files = {n: {"sha256": _file_sha(cache / n), "bytes": (cache / n).stat().st_size}
                 for n in names}
        MANIFEST.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps({"data_version": ver, "files": files}, indent=1,
                                       sort_keys=True) + "\n")
        total = sum(v["bytes"] for v in files.values())
        return [f"{len(files)} files, {total / 1e6:.1f} MB, manifest {MANIFEST}"]
    man = json.loads(MANIFEST.read_text())
    if man["data_version"] != ver:
        raise ValueError(f"manifest is for data version {man['data_version']}, the data is {ver}")
    files = man["files"]
    if cmd == "pack":
        with tarfile.open(tar, "w") as t:
            for n in sorted(files):
                if _file_sha(cache / n) != files[n]["sha256"]:
                    raise ValueError(f"{n} differs from the manifest")
                t.add(cache / n, arcname=n, recursive=False)
        Path(tar).chmod(0o600)
        return [f"wrote {tar}: {len(files)} files, sha256 {_file_sha(tar)}"]
    if cmd == "diff":
        lines = prediction_diffs(cache, tar, list(files))
        DIFF_REPORT.write_text("\n".join(lines) + "\n")
        DIFF_REPORT.chmod(0o600)
        return lines
    if cmd not in ("unpack", "unpack-nets"):
        raise ValueError(f"unknown weights command {cmd}")
    if cmd == "unpack-nets":
        have = cached_predictions(cache)
        if have:
            raise ValueError(f"the cache holds {len(have)} prediction files already, for example "
                             f"{have[0]}; run from an empty cache")
    allowed = set(files)
    placed = 0
    with tarfile.open(tar, "r") as t:
        members = t.getmembers()
        bad = [m.name for m in members if not (m.isfile() and _safe_member(m.name, allowed))]
        if bad or len(members) != len(allowed):
            raise ValueError(f"tar does not match the manifest: {bad[:5]}")
        if cmd == "unpack-nets":
            members = [m for m in members if is_net(m.name)]
        for m in members:
            dest = cache / m.name
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            src = t.extractfile(m)
            tmp = dest.with_name(dest.name + ".part")
            with tmp.open("wb") as f:
                f.write(src.read())
            if _file_sha(tmp) != files[m.name]["sha256"]:
                tmp.unlink()
                raise ValueError(f"{m.name}: sha256 differs from the manifest")
            tmp.chmod(0o600)
            tmp.replace(dest)
            placed += 1
    return [f"placed {placed} files under {cache}, all sha256 equal to the manifest"]
