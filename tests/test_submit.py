import zipfile

import numpy as np
import pandas as pd
import pytest

from pcw import scoring, submit

H = {"101": 12.4, "plot1_tree2": 20.0}


def _good(h=H):
    whorls = {t: [3.0 + 0.5 * i for i in range(6)][::-1] for t in h}  # unsorted on purpose
    prof = {}
    for t, top in h.items():
        g = scoring.dense_grid(top)
        prof[t] = scoring.extend_above_top(g, 0.3 - 0.01 * g, top)
    return submit.format_branch(whorls), submit.format_stem(prof)


def test_valid_submission_passes_and_numbers_whorls_by_ascending_z():
    b, s = _good()
    assert submit.validate(b, s, H) == []
    first = b[b.TreeID == "101"].sort_values("Z")
    assert list(first.whorl_number) == [1, 2, 3, 4, 5, 6]


def test_required_heights_listed():
    assert list(submit.required_heights(5.5)) == [0.6, 1.3, 2.0, 3.0, 4.0, 5.0]
    assert list(submit.required_heights(2.5)) == [0.6, 1.3, 2.0]


@pytest.mark.parametrize("mutate,needle", [
    (lambda b, s: (b.drop(columns="whorl_number"), s), "columns"),
    (lambda b, s: (b, s.rename(columns={"D": "d"})), "columns"),
    (lambda b, s: (b[b.TreeID != "101"], s), "missing TreeIDs"),
    (lambda b, s: (b, s[s.TreeID != "plot1_tree2"]), "missing TreeIDs"),
    (lambda b, s: (b, s.assign(D=s.D.where(s.index != 3))), "missing or non finite"),
    (lambda b, s: (b.assign(Z=b.Z.where(b.index != 0, 99.0)), s), "outside the tree"),
    (lambda b, s: (b, s[~np.isclose(s.Z, 1.3)]), "required heights"),
    (lambda b, s: (b, s.assign(D=s.D.where(s.index != 2, -0.1))), "outside (0, 2]"),
    (lambda b, s: (b.assign(whorl_number=b.whorl_number.where(b.index != 0, 9)), s),
     "whorl_number"),
    (lambda b, s: (pd.concat([b, b.iloc[:1]]), s), "duplicate"),
    (lambda b, s: (pd.concat([b, pd.DataFrame({"TreeID": ["zzz"], "Z": [1.0],
                                               "whorl_number": [1]})]), s), "unknown"),
])
def test_validator_catches_each_problem(mutate, needle):
    b, s = mutate(*_good())
    problems = submit.validate(b.reset_index(drop=True), s.reset_index(drop=True), H)
    assert any(needle in p for p in problems), problems


def test_zip_roundtrip_and_exact_names(tmp_path):
    b, s = _good()
    out = tmp_path / "x.zip"
    submit.write_zip(b, s, H, out)
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == ["branch_references.csv", "stem_references.csv"]
    b2, s2 = submit.read_zip(out)
    assert list(b2.columns) == submit.BRANCH_COLS and len(s2) == len(s)
    assert submit.validate(b2, s2, H) == []


def test_refuses_to_write_when_invalid(tmp_path):
    b, s = _good()
    out = tmp_path / "bad.zip"
    with pytest.raises(ValueError):
        submit.write_zip(b[b.TreeID != "101"], s, H, out)
    assert not out.exists() and not list(tmp_path.iterdir())


def test_read_zip_rejects_wrong_contents(tmp_path):
    p = tmp_path / "w.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("sub/branch_references.csv", "a")
    with pytest.raises(ValueError):
        submit.read_zip(p)


def test_predict_trees_uses_model_and_both_grids():
    class Fixed:
        def predict(self, source, height, tree_id=None):
            g = scoring.dense_grid(height)
            return np.array([2.0, 1.0]), g, 0.3 - 0.01 * g

    w, dense, off = submit.predict_trees(Fixed(), ["101", "plot1_tree2"], H)
    assert list(w["101"]) == [2.0, 1.0]
    assert np.isclose(dense["101"][0], 1.3).any() and 12.4 < dense["101"][0].max() <= 12.9 + 1e-9
    assert list(off["plot1_tree2"][0][:4]) == [0.0, 0.6, 1.3, 2.0]
    inside = off["101"][0] <= 12.4
    assert np.allclose(off["101"][1][inside], 0.3 - 0.01 * off["101"][0][inside])
    assert off["101"][0].max() > 12.4


def test_validator_requires_a_profile_from_zero_to_above_the_top():
    b, s = _good()
    low = s[s.Z <= H["101"] + 1e-9]  # cut at the tree top
    assert any("above the tree top" in p for p in submit.validate(b, low, H))
    late = s[~((s.TreeID == "101") & (s.Z < 0.05))]  # no 0.0 row
    assert any("start at 0.0" in p for p in submit.validate(b, late, H))


def test_every_tree_needs_at_least_one_whorl():
    b, s = _good()
    problems = submit.validate(b[b.TreeID != "plot1_tree2"], s, H)
    assert any("missing TreeIDs" in p and "plot1_tree2" in p for p in problems)


def test_profile_extension_tapers_above_the_top():
    g = scoring.dense_grid(12.4)
    z, d = scoring.extend_above_top(g, 0.3 - 0.01 * g, 12.4)
    above = z > 12.4
    assert z.max() == pytest.approx(12.9) and above.sum() == 5
    assert np.all(np.diff(d[above]) < 0) and d[above][-1] == pytest.approx(0.005)
    assert d[above][0] < d[~above][-1] and np.all(np.diff(z) > 0)
    z2, _d2 = scoring.extend_above_top(z, d, 12.4)  # nothing more to add
    assert len(z2) == len(z)


def test_write_upload_writes_one_zip_and_its_two_csv_files(tmp_path):
    b, s = _good()
    out = submit.write_upload(b, s, H, tmp_path / "run")
    assert out == tmp_path / "run" / "upload.zip"
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == [
        "branch_references.csv", "stem_references.csv", "upload.zip"]
    b2, s2 = submit.read_zip(out)
    assert submit.validate(b2, s2, H) == []
    assert all(p.stat().st_mode & 0o077 == 0 for p in (tmp_path / "run").iterdir())
    assert (tmp_path / "run").stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError):
        submit.write_upload(b[b.TreeID != "101"], s, H, tmp_path / "bad")
    assert not list((tmp_path / "bad").iterdir())


def test_stem_of_reads_an_earlier_submission_and_refuses_paths_outside(tmp_path):
    b, s = _good()
    submit.write_upload(b, s, H, tmp_path / "subs" / "old")
    got = submit.stem_of("old", tmp_path / "subs")
    assert list(got.columns) == list(s.columns) and len(got) == len(s)
    assert submit.validate(b, got, H) == []
    (tmp_path / "stem_references.csv").write_text("TreeID,Z,D\n")
    for bad in ("missing", "..", "../.."):
        with pytest.raises(ValueError):
            submit.stem_of(bad, tmp_path / "subs")


# ---------------------------------------------------------------- Task 39: score what the zip holds
def test_exact_5cm_pair_is_scored_on_the_written_value():
    from pcw import scoring
    lab = np.array([1.25])
    raw = 1.300049  # 5.0049 cm away as a float, written as 1.3000: exactly 5 cm
    assert scoring.tree_f1([raw], lab) == 0.0
    z = submit.serialized_whorls({"101": [raw]}, {"101": 12.0})["101"]
    assert z.tolist() == [1.3] and scoring.tree_f1(z, lab) == 1.0
    # and the other way: 4.99996 cm as a float is written as 5.0000 cm, still a match
    assert scoring.tree_f1(submit.serialized_whorls({"101": [1.2000004]})["101"], lab) == 1.0


def test_peak_just_below_a_non_round_apex_stays_inside_the_tree():
    top = 10.00006  # the cloud top is not on the 4 decimal grid
    raw = 10.000059  # a peak below the top that rounds to 10.0001, above it
    assert round(raw, 4) > top
    b = submit.format_branch({"101": [5.0, raw]}, {"101": top})
    assert b.Z.max() <= top and b.Z.tolist() == [5.0, 10.0]
    prof = {"101": scoring.extend_above_top(scoring.dense_grid(top), np.full(len(scoring.dense_grid(top)), 0.3),
                                            top)}
    assert submit.validate(b, submit.format_stem(prof), {"101": top}) == []
    assert submit.serialized_whorls({"101": [raw]}, {"101": top})["101"].tolist() == [10.0]


def test_two_peaks_that_round_to_the_same_z_are_written_once():
    b = submit.format_branch({"101": [2.00001, 2.00004, 3.0]}, {"101": 12.0})
    assert b.Z.tolist() == [2.0, 3.0] and b.whorl_number.tolist() == [1, 2]
    assert not b.duplicated(["TreeID", "Z"]).any()
    assert submit.serialized_whorls({"101": [2.00001, 2.00004]})["101"].tolist() == [2.0]


def test_format_branch_writes_the_same_values_as_before_on_ordinary_heights():
    z = [7.942109594915984, 8.904966483128023, 1.00005, 2.675]
    b = submit.format_branch({"105": z}, {"105": 26.0753})
    assert b.Z.tolist() == sorted(round(v, 4) for v in z)


def test_serialized_stem_rounds_z_and_d_and_keeps_tree_keys():
    out = submit.serialized_stem({"101": ([0.0, 0.6, 1.3], [0.312345678, 0.30000049, 0.2])})
    z, d = out["101"]
    assert z.tolist() == [0.0, 0.6, 1.3] and d.tolist() == [0.31235, 0.3, 0.2]


def test_serialized_whorls_gives_empty_arrays_for_trees_without_rows():
    out = submit.serialized_whorls({"101": [], "plot1_tree2": [3.0]})
    assert out["101"].size == 0 and out["plot1_tree2"].tolist() == [3.0]


def test_zip_reuses_member_timestamps_from_the_reference_folder(tmp_path, monkeypatch):
    import time
    import zipfile
    b, s = _good()
    ref = tmp_path / "ref" / "final"
    ref.mkdir(parents=True)
    with zipfile.ZipFile(ref / "upload.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in ((submit.BRANCH_NAME, b.to_csv(index=False)),
                           (submit.STEM_NAME, s.to_csv(index=False))):
            z.writestr(zipfile.ZipInfo(name, date_time=(2026, 11, 30, 10, 0, 2)), text)
    out = tmp_path / "new" / "final" / "upload.zip"
    out.parent.mkdir(parents=True)
    monkeypatch.setenv(submit.STAMPS_ENV, str(tmp_path / "ref"))
    submit.write_zip(b, s, H, out)
    with zipfile.ZipFile(out) as z:
        assert {i.date_time for i in z.infolist()} == {(2026, 11, 30, 10, 0, 2)}
    first = out.read_bytes()
    time.sleep(2.1)
    submit.write_zip(b, s, H, out)
    assert out.read_bytes() == first  # the stamps no longer follow the clock
    monkeypatch.delenv(submit.STAMPS_ENV)
    assert submit.zip_stamps(out) == {}
