import numpy as np
import pytest

from pcw import dataversion, scoredump


@pytest.fixture(autouse=True)
def _version(monkeypatch):
    monkeypatch.setattr(dataversion, "data_version", lambda root=None: "v1")


def test_meta_round_trip_and_every_mismatch_is_refused(tmp_path):
    cfg, folds = {"a": 1}, {"t1": 0, "t2": 1}
    f = scoredump.save(tmp_path / "d.npz", {"0|te|t1|lgb": np.ones(3)},
                       scoredump.make_meta(cfg, folds, True, repeat=2))
    arr, meta = scoredump.load(f, cfg=cfg, folds=folds, mirror=True)
    assert list(arr) == ["0|te|t1|lgb"] and meta["repeat"] == 2 and (f.stat().st_mode & 0o777) == 0o600
    for kw in ({"cfg": {"a": 2}}, {"folds": {"t1": 1, "t2": 0}}, {"mirror": False}):
        with pytest.raises(ValueError):
            scoredump.load(f, **kw)
    dataversion.data_version = lambda root=None: "v2"
    with pytest.raises(ValueError, match="data version"):
        scoredump.load(f)
    assert not list(tmp_path.glob("*.tmp*"))  # no temp file left


def test_legacy_dumps_need_the_flag_and_have_their_fold_keys_checked(tmp_path):
    f = tmp_path / "no28_s0.npz"  # a dump of Task 28, before the record existed
    np.savez(f, **{"0|te|t1|lgb": np.ones(2), "0|tr|t2|lgb": np.ones(2)})
    with pytest.raises(ValueError, match="legacy"):
        scoredump.load(f)
    arr, meta = scoredump.load(f, folds={"t1": 0, "t2": 1}, legacy=True)
    assert meta is None and len(arr) == 2
    with pytest.raises(ValueError, match="fold membership"):
        scoredump.load(f, folds={"t1": 1, "t2": 1}, legacy=True)
    g = tmp_path / "final29m.npz"
    np.savez(g, **{"te|t1|lgb": np.ones(2)})  # final dumps carry no fold
    assert scoredump.load(g, folds={}, legacy=True)[1] is None


def test_a_new_dump_without_the_record_is_refused_even_with_the_legacy_flag(tmp_path):
    f = tmp_path / "final39m.npz"
    np.savez(f, **{"te|t1|lgb": np.ones(2)})
    with pytest.raises(ValueError, match="not one of the legacy"):
        scoredump.load(f, legacy=True)


def test_expected_record_fields_are_checked(tmp_path):
    f = scoredump.save(tmp_path / "final39m.npz", {"te|t1|lgb": np.ones(2)},
                       scoredump.make_meta({}, {}, True, prof_version="1", config="configs/x.yaml"))
    assert scoredump.load(f, mirror=True, expect={"prof_version": "1"})[1]["config"] == "configs/x.yaml"
    with pytest.raises(ValueError, match="prof_version"):
        scoredump.load(f, expect={"prof_version": "2"})
    with pytest.raises(ValueError, match="no inner_sets"):
        scoredump.load(f, expect={"inner_sets": 3})


def test_inner_held_out_keys_count_as_held_out_in_the_fold_check(tmp_path):
    f = tmp_path / "no29m_s0.npz"
    np.savez(f, **{"0|ti1|t1|lgb": np.ones(2), "0|tr|t2|lgb": np.ones(2)})
    assert len(scoredump.load(f, folds={"t1": 0, "t2": 1}, legacy=True)[0]) == 2
    with pytest.raises(ValueError, match="fold membership"):
        scoredump.load(f, folds={"t1": 1, "t2": 1}, legacy=True)
