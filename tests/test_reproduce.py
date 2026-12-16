import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pcw import dataversion, determinism, notooth, rebuild, reproduce, submit


def _parts():
    """Two FI trees, one SE and one NO tree, with stem lines (the same shape as the saved parts)."""
    heights = {"101": 5.2, "102": 4.4, "plot1_tree1": 3.3, "west_001": 4.1}
    fise = {"FI": {"101": [1.0, 2.04999, 2.5], "102": [1.5]}, "SE": {"west_001": [1.234567]}}
    no = {"NO": {"plot1_tree1": [1.1, 2.2]}}
    stem = {}
    for t, h in heights.items():
        s = "NO" if t.startswith("plot") else "SE" if t.startswith("west") else "FI"
        z = submit.required_heights(h)
        prof = {t: (np.r_[0.0, z, h + 0.5], np.linspace(0.3, 0.01, len(z) + 2))}
        stem.setdefault(s, []).extend(reproduce._lines(prof, s))
    return heights, fise, no, stem


def test_assemble_sorts_trees_and_stamps_members(tmp_path):
    heights, fise, no, stem = _parts()
    out = reproduce.assemble(fise, no, stem, tmp_path / "a.zip", heights=heights)
    with zipfile.ZipFile(out) as z:
        assert [i.date_time for i in z.infolist()] == [reproduce.ENTRY["stamp"]] * 2
        b = submit.parse_csv(z.read(submit.BRANCH_NAME))
        s = submit.parse_csv(z.read(submit.STEM_NAME))
    assert list(dict.fromkeys(b.TreeID)) == sorted(heights)
    assert list(dict.fromkeys(s.TreeID)) == sorted(heights)
    assert b[b.TreeID == "west_001"].Z.tolist() == [1.2346]
    again = reproduce.assemble(fise, no, stem, tmp_path / "b.zip", heights=heights)
    assert out.read_bytes() == again.read_bytes()  # same parts, same bytes


def test_assemble_refuses_a_tree_without_stem_rows(tmp_path):
    heights, fise, no, stem = _parts()
    stem["NO"] = []
    with pytest.raises(ValueError, match="no stem rows"):
        reproduce.assemble(fise, no, stem, tmp_path / "a.zip", heights=heights)


def test_compare_finds_identity_and_one_changed_value(tmp_path):
    heights, fise, no, stem = _parts()
    a = reproduce.assemble(fise, no, stem, tmp_path / "a.zip", heights=heights)
    res = reproduce.compare(a, a)
    assert res["zip_identical"] and res["csv_identical"]
    assert "EXACT" in reproduce.report(res)
    changed = dict(stem)
    first = changed["SE"][0].split(",")
    changed["SE"] = [",".join(first[:2] + [f"{float(first[2]) + 1e-5:.5f}"])] + changed["SE"][1:]
    fise2 = {"FI": {**fise["FI"], "102": [1.51]}, "SE": fise["SE"]}
    b = reproduce.assemble(fise2, no, changed, tmp_path / "b.zip", heights=heights)
    res = reproduce.compare(b, a)
    assert not res["zip_identical"] and not res["csv_identical"]
    br, st = res["files"]
    assert br["trees_with_other_rows"] == ["102"]
    assert br["max_abs_dz_same_count"] == pytest.approx(0.01)
    assert br["agreement_f1"] == {"FI": 1.0, "NO": 1.0, "SE": 1.0}  # 1 cm is within 5 cm
    assert st["rows_dd_nonzero"] == 1 and st["max_abs_dd"] == pytest.approx(1e-5)
    assert "DIFFERENT" in reproduce.report(res)


def test_agreement_f1_counts_missing_and_moved_whorls_per_source(tmp_path):
    heights, fise, no, stem = _parts()
    a = reproduce.assemble(fise, no, stem, tmp_path / "a.zip", heights=heights)
    fise2 = {"FI": {"101": [1.0, 2.04999], "102": [1.5]}, "SE": {"west_001": [1.3]}}
    b = reproduce.assemble(fise2, no, stem, tmp_path / "b.zip", heights=heights)
    f1 = reproduce.compare(b, a)["files"][0]["agreement_f1"]
    assert f1["FI"] == pytest.approx(6 / 7) and f1["SE"] == 0.0 and f1["NO"] == 1.0
    assert "FI 0.8571" in reproduce.report(reproduce.compare(b, a))


def test_compare_reports_csv_identity_when_only_the_container_differs(tmp_path):
    heights, fise, no, stem = _parts()
    a = reproduce.assemble(fise, no, stem, tmp_path / "a.zip", heights=heights)
    with zipfile.ZipFile(a) as z:
        members = {n: z.read(n) for n in z.namelist()}
    b = tmp_path / "b.zip"
    with zipfile.ZipFile(b, "w", zipfile.ZIP_STORED) as z:
        for n, data in members.items():
            z.writestr(n, data)
    res = reproduce.compare(b, a)
    assert res["csv_identical"] and not res["zip_identical"]
    assert "container differs" in reproduce.report(res)


def test_whorl_parts_keep_every_bit_through_json():
    z = np.array([1.0 / 3.0, 2.000000000000001])
    back = json.loads(json.dumps(reproduce._whorl_lists({"t": z})))
    assert np.array_equal(np.asarray(back["t"]), z)


def test_reproduce_steps_run_existing_scripts_with_gpu_only_for_nets():
    items = rebuild.reproduce_steps(4)
    names = [s.name for s in items]
    assert names[0] == "version" and names[-1] == "zip"
    assert names.index("tooth_data") < names.index("no_scores") < names.index("whorls_no")
    assert names.index("member_nets") < names.index("whorls_fise")
    for s in items:
        assert Path(s.argv[0]).is_file(), s.argv[0]
        assert (s.kind == "gpu") == (s.name in rebuild.GPU_STEPS), s.name
    tooth = next(s for s in items if s.name == "tooth_data")
    assert tooth.argv[tooth.argv.index("--version") + 1] == reproduce.NO_PROF


def test_determinism_setup_seeds_and_selects_deterministic_kernels(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv(determinism.STRICT_ENV, "1")
    out = determinism.setup(seed=3)
    a = np.random.rand(3)
    t = torch.rand(2)
    determinism.setup(seed=3)
    assert np.array_equal(a, np.random.rand(3)) and torch.equal(t, torch.rand(2))
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert out["strict"] and out["cublas"]
    monkeypatch.delenv(determinism.STRICT_ENV)
    determinism.setup()
    assert torch.is_deterministic_algorithms_warn_only_enabled()


def _tooth_cloud(seed=0):
    rng = np.random.default_rng(seed)
    n = 4000
    z = rng.uniform(0, 3.0, n)
    x = 0.2 * z + rng.normal(0, 0.3, n)  # leaning crown
    y = rng.normal(0, 0.3, n)
    cls = np.where(rng.random(n) < 0.3, 4, 5)
    return x, y, z, cls, np.ones(n, int), rng.integers(0, 100, n)


def test_tooth_profile_version_1_moves_the_axis_knots_half_a_step_up():
    x, y, z, cls, rn, inten = _tooth_cloud()
    rows = int(np.ceil(z.max() * 100)) + 1
    ax2, _ = notooth.crown_axis(x, y, z, cls, rows, "2")
    ax1, _ = notooth.crown_axis(x, y, z, cls, rows, "1")
    kz, kx, _ = notooth.axis_knots(x, y, z, cls, rows)
    zc = (np.arange(rows) + 0.5) * 0.01
    assert np.allclose(ax2, np.interp(zc, kz, kx))
    assert np.allclose(ax1, np.interp(zc, kz + notooth.AXIS_STEP / 200, kx))
    p1 = notooth.profiles(x, y, z, cls, rn, inten, "1")
    p2 = notooth.profiles(x, y, z, cls, rn, inten, "2")
    assert "lean" not in p1 and "lean" in p2
    assert p2["cnt"].sum() == p1["cnt"].sum()  # the same points, binned around another axis


def test_tooth_profiles_cache_per_version(tmp_path, monkeypatch):
    x, y, z, cls, rn, inten = _tooth_cloud(1)

    class Las:
        pass
    las = Las()
    las.x, las.y, las.z, las.classification, las.return_number, las.intensity = \
        x, y, z, cls, rn, inten
    monkeypatch.setattr(notooth.laspy, "read", lambda p: las)
    assert notooth.cache_profiles("t", "any.laz", tmp_path, version="1")
    assert not notooth.cache_profiles("t", "any.laz", tmp_path, version="1")
    assert notooth.cache_profiles("t", "any.laz", tmp_path, version="2")
    assert "lean" not in notooth.load_profiles("t", tmp_path, "1")
    with pytest.raises(ValueError):
        notooth.cache_profiles("t", "any.laz", tmp_path, version="3")


def test_with_weights_adds_the_net_of_every_output():
    names = ["cnnpred/k1/101_p1_q1_m1_g6.npz", "mirror/k1/101.npz", "mirror/k2/102.npz",
             "cnn1d/heat/j1.npz"]
    got = reproduce.with_weights(names)
    assert got == sorted(names + ["cnn/k1.pt", "cnn/k2.pt", "cnn1d/net/j1.pt"])


def test_tar_members_outside_the_manifest_are_unsafe():
    allowed = {"cnn/a.pt"}
    assert reproduce._safe_member("cnn/a.pt", allowed)
    assert not reproduce._safe_member("../cnn/a.pt", allowed | {"../cnn/a.pt"})
    assert not reproduce._safe_member("/etc/x", allowed | {"/etc/x"})
    assert not reproduce._safe_member("cnn/b.pt", allowed)


def test_tar_round_trip_of_a_manifest_file(tmp_path):
    f = tmp_path / "cnn" / "a.pt"
    f.parent.mkdir()
    f.write_bytes(b"weights")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        t.add(f, arcname="cnn/a.pt")
    buf.seek(0)
    with tarfile.open(fileobj=buf) as t:
        m = t.getmembers()[0]
        assert m.isfile() and reproduce._safe_member(m.name, {"cnn/a.pt"})
        assert t.extractfile(m).read() == b"weights"
    assert reproduce._file_sha(f) == reproduce.sha256(b"weights")


def _weights_setup(tmp_path, monkeypatch):
    """A cache with one net and one prediction of each kind, packed, with its manifest."""
    cache = tmp_path / "cache" / "test"
    monkeypatch.setattr(dataversion, "use", lambda root: "test")
    monkeypatch.setattr(dataversion, "data_version", lambda root=None: "test")
    monkeypatch.setattr(dataversion, "cache_dir", lambda name: cache / name)
    monkeypatch.setattr(reproduce, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(reproduce, "DIFF_REPORT", tmp_path / "diff.txt")
    names = ["cnn/k.pt", "cnn1d/net/j.pt", "cnnpred/k/101.npz", "mirror/k/101.npz",
             "cnn1d/heat/j.npz"]
    for n in names:
        (cache / n).parent.mkdir(parents=True, exist_ok=True)
        if n.endswith(".pt"):
            (cache / n).write_bytes(n.encode())
        else:
            np.savez(cache / n, heat=np.zeros(4, np.float32), off=np.zeros(4, np.float32))
    listed = tmp_path / "names.txt"
    listed.write_text("\n".join(n for n in names if n.endswith(".npz")))
    reproduce.weights("manifest", tmp_path / "w.tar", listed)
    reproduce.weights("pack", tmp_path / "w.tar")
    return cache, names, tmp_path / "w.tar"


def test_unpack_nets_places_only_the_nets(tmp_path, monkeypatch):
    cache, names, tar = _weights_setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="empty cache"):
        reproduce.weights("unpack-nets", tar)
    for n in names:
        (cache / n).unlink()
    reproduce.weights("unpack-nets", tar)
    assert sorted(n for n in names if (cache / n).exists()) == ["cnn/k.pt", "cnn1d/net/j.pt"]


def test_diff_reports_values_and_refuses_a_missing_prediction(tmp_path, monkeypatch):
    cache, _, tar = _weights_setup(tmp_path, monkeypatch)
    np.savez(cache / "mirror/k/101.npz", heat=np.array([0, 0, 0, 0.5], np.float32),
             off=np.zeros(4, np.float32))
    lines = reproduce.weights("diff", tar)
    assert "mirror: 1 files, 0 with every value equal" in lines
    assert "cnnpred: 1 files, 1 with every value equal" in lines
    assert "all heat: 12 values, largest difference 0.5, median 0" in lines
    (cache / "cnnpred/k/101.npz").unlink()
    with pytest.raises(FileNotFoundError):
        reproduce.weights("diff", tar)


def test_no_net_is_trained_when_only_cached_nets_are_allowed(tmp_path, monkeypatch):
    from pcw import ensemble, seqmodel
    monkeypatch.setenv("CACHED_NETS_ONLY", "1")
    monkeypatch.setattr(dataversion, "data_version", lambda root=None: "test")
    net = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu")
    monkeypatch.setattr(net, "_train", lambda *a: pytest.fail("trained"))
    with pytest.raises(RuntimeError, match="CACHED_NETS_ONLY"):
        net._load_or_train(tmp_path / "absent.pt", [], {}, None)
    with pytest.raises(RuntimeError, match="CACHED_NETS_ONLY"):
        ensemble._train(["101"], {}, 0, "cpu")
