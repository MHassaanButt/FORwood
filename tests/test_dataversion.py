import os

import numpy as np
import pytest

from pcw import dataversion as dv
from pcw import geometry, stem, whorl


def _make(root, stem_text="a", branch_text="b", clouds=("1.laz", "2.laz"), tests=("9.laz",)):
    (root / "train" / "laz").mkdir(parents=True)
    (root / "test" / "laz").mkdir(parents=True)
    (root / "train" / "stem_references.csv").write_text(stem_text)
    (root / "train" / "branch_references.csv").write_text(branch_text)
    for c in clouds:
        (root / "train" / "laz" / c).write_bytes(b"x" * 10)
    for c in tests:
        (root / "test" / "laz" / c).write_bytes(b"y" * 20)
    return root


def test_same_content_same_version_and_other_folder_name_does_not_matter(tmp_path):
    a = _make(tmp_path / "a")
    b = _make(tmp_path / "b")
    assert dv.describe(a)["version"] == dv.describe(b)["version"]
    assert len(dv.describe(a)["version"]) == 12


def test_version_changes_with_each_label_file(tmp_path):
    base = dv.describe(_make(tmp_path / "base"))["version"]
    assert dv.describe(_make(tmp_path / "s", stem_text="a2"))["version"] != base
    assert dv.describe(_make(tmp_path / "b", branch_text="b2"))["version"] != base


def test_version_changes_with_the_cloud_list_in_both_splits(tmp_path):
    base = dv.describe(_make(tmp_path / "base"))["version"]
    assert dv.describe(_make(tmp_path / "add", clouds=("1.laz", "2.laz", "3.laz")))["version"] != base
    assert dv.describe(_make(tmp_path / "ren", clouds=("1.laz", "5.laz")))["version"] != base
    assert dv.describe(_make(tmp_path / "t", tests=("9.laz", "8.laz")))["version"] != base


def test_version_changes_when_a_cloud_changes_size_but_not_with_modification_time(tmp_path):
    root = _make(tmp_path / "r")
    base = dv.describe(root)["version"]
    f = root / "train" / "laz" / "1.laz"
    os.utime(f, (1, 1))
    assert dv.describe(root)["version"] == base
    f.write_bytes(b"x" * 11)
    assert dv.describe(root)["version"] != base


def test_cloud_contents_are_not_read(tmp_path):
    root = _make(tmp_path / "r")
    base = dv.describe(root)["version"]
    (root / "train" / "laz" / "1.laz").write_bytes(b"z" * 10)  # same size, other bytes
    assert dv.describe(root)["version"] == base


def test_cache_dir_follows_the_selected_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(dv, "CACHE_ROOT", tmp_path / "cache")
    old = _make(tmp_path / "old")
    new = _make(tmp_path / "new", stem_text="changed")
    v_old = dv.use(old)
    p_old = dv.cache_dir("stem")
    v_new = dv.use(new)
    p_new = dv.cache_dir("stem")
    assert v_old != v_new and p_old != p_new
    assert p_old == tmp_path / "cache" / v_old / "stem"
    assert dv.resolve("explicit/place", "stem") == dv.Path("explicit/place")
    assert dv.resolve(None, "stem") == p_new
    dv.use("dataset")


def test_old_caches_are_not_reused_on_new_data(tmp_path, monkeypatch):
    """Regression guard: a cache written for one data version is invisible to another."""
    monkeypatch.setattr(dv, "CACHE_ROOT", tmp_path / "cache")
    old = _make(tmp_path / "old")
    new = _make(tmp_path / "new", branch_text="moved labels")
    calls = []

    def loader(_):
        calls.append(1)
        n = 4000
        z = np.linspace(0, 8, n)
        a = np.linspace(0, 40, n)
        return 0.1 * np.cos(a), 0.1 * np.sin(a), z

    dv.use(old)
    geometry.cached_geometry("unused", "t1", loader=loader)
    geometry.cached_geometry("unused", "t1", loader=loader)
    assert len(calls) == 1  # same data: reused
    dv.use(new)
    geometry.cached_geometry("unused", "t1", loader=loader)
    assert len(calls) == 2  # new data: rebuilt
    folders = sorted(p.parent.parent.name for p in (tmp_path / "cache").glob("*/geometry/*.npz"))
    assert len(set(folders)) == 2
    dv.use("dataset")


def test_all_cache_functions_resolve_a_missing_folder_to_the_versioned_default(tmp_path,
                                                                               monkeypatch):
    monkeypatch.setattr(dv, "CACHE_ROOT", tmp_path / "cache")
    dv.use(_make(tmp_path / "d"))
    for fn in (lambda: stem.tree_data("nope"), lambda: whorl.whorl_data("nope"),
               lambda: whorl.seq_data("nope")):
        with pytest.raises(FileNotFoundError):
            fn()
    assert stem.StemModel()._td_dir() == dv.cache_dir("stem")
    dv.use("dataset")


def test_savez_atomic_uses_its_own_temp_name_and_leaves_none_behind(tmp_path, monkeypatch):
    import numpy as np

    from pcw import io
    seen = []
    real = np.savez

    def spy(f, **kw):
        seen.append(str(f))
        real(f, **kw)

    monkeypatch.setattr(np, "savez", spy)
    f = io.savez_atomic(tmp_path / "sub" / "a.npz", x=np.arange(3))
    g = io.savez_atomic(tmp_path / "sub" / "a.npz", x=np.arange(4))
    assert f == g and len(set(seen)) == 2 and all(s.endswith(".tmp.npz") for s in seen)
    assert np.load(f)["x"].tolist() == [0, 1, 2, 3] and [p.name for p in f.parent.iterdir()] == ["a.npz"]
    assert (f.stat().st_mode & 0o777) == 0o600 and (f.parent.stat().st_mode & 0o777) == 0o700
