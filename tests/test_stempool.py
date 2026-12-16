import numpy as np
import pandas as pd
import pytest

from pcw import stempool, submit

HEIGHTS = {"101": 6.2, "west_001": 5.1, "plot1_tree1": 7.3}


def _stem(d_fi=0.30, d_se=0.20, d_no=0.25) -> pd.DataFrame:
    rows = []
    for t, h in HEIGHTS.items():
        d0 = {"101": d_fi, "west_001": d_se, "plot1_tree1": d_no}[t]
        z = sorted({0.0, 0.6, 1.3, 2.0, *[float(m) for m in range(3, int(h) + 1)], round(h + 0.4, 1)})
        for v in z:
            rows.append((t, v, round(d0 * (1 - 0.8 * v / (h + 0.5)), 5)))
    return pd.DataFrame(rows, columns=submit.STEM_COLS)


def _branch() -> pd.DataFrame:
    return pd.DataFrame([(t, 2.0, 1) for t in HEIGHTS], columns=submit.BRANCH_COLS)


def _write(folder, stem, branch=None):
    folder.mkdir(parents=True, exist_ok=True)
    stem.to_csv(folder / submit.STEM_NAME, index=False)
    if branch is not None:
        branch.to_csv(folder / submit.BRANCH_NAME, index=False)


@pytest.fixture
def pool(tmp_path):
    root = tmp_path / "stem_pool"
    base = _stem()
    _write(tmp_path / "base", base)
    _write(root / "P_SE", _stem(d_se=0.21))
    _write(root / "P_NO", _stem(d_no=0.23))
    _write(root / "P_FI_bad", _stem(d_fi=0.31, d_se=0.22))  # changes two sources
    _write(tmp_path / "whorls", base, _branch())
    rows = []
    for i, src, d, folder in (("base", "", "", tmp_path / "base"), ("P_SE", "SE", "", root / "P_SE"),
                              ("P_NO", "NO", "", root / "P_NO"), ("P_FI_bad", "FI", "", root / "P_FI_bad")):
        rows.append({"id": i, "source": src, "description": d, "folder": str(folder), "cv_rmse": np.nan,
                     "cv_gain": np.nan, "cv_rule": "", "zip_sha256": "",
                     "stem_sha256": stempool.sha256((folder / submit.STEM_NAME).read_bytes()),
                     "official_rmse": np.nan})
    return tmp_path, root, pd.DataFrame(rows)


def test_replace_source_keeps_the_other_rows_and_the_tree_order():
    base = _stem().to_csv(index=False)
    new = stempool.lines_of(_stem(d_se=0.21).to_csv(index=False), "SE")
    out = stempool.replace_source(base, new, "SE")
    assert stempool.lines_of(out, "SE") == new
    for s in ("FI", "NO"):
        assert stempool.lines_of(out, s) == stempool.lines_of(base, s)
    assert stempool.tree_order(out) == stempool.tree_order(base)
    with pytest.raises(ValueError):
        stempool.replace_source(base, stempool.lines_of(base, "FI"), "SE")


def test_changes_only_sees_a_second_source_and_a_changed_header_or_order():
    base = _stem().to_csv(index=False)
    one = _stem(d_se=0.21).to_csv(index=False)
    two = _stem(d_se=0.21, d_no=0.2).to_csv(index=False)
    assert stempool.changes_only(base, one, "SE") and not stempool.changes_only(base, two, "SE")
    assert not stempool.changes_only(base, one, "NO")
    swapped = "\n".join([base.splitlines()[0], *reversed(base.splitlines()[1:])]) + "\n"
    assert not stempool.changes_only(base, swapped, "SE")


def _plan(b=0.0120, se=0.0118, no=0.0123):
    return pd.DataFrame({"id": ["base", "S1", "S2"], "source": ["", "SE", "NO"],
                         "official_rmse": [b, se, no], "cv_rmse": [0.0106, 0.0107, 0.0105]})


def test_the_prediction_adds_the_mean_square_changes_of_the_probes():
    plan = _plan()
    r, _ = stempool.predict_rmse(plan, {"FI": "base", "SE": "S1", "NO": "S2"})
    mse = 0.0120**2 + (0.0118**2 - 0.0120**2) + (0.0123**2 - 0.0120**2)
    assert r == pytest.approx(np.sqrt(mse))
    assert stempool.predict_rmse(plan, {"FI": "base", "SE": "base", "NO": "base"})[0] == pytest.approx(0.0120)
    assert stempool.predict_rmse(plan, {"FI": "base", "SE": "S1", "NO": "base"})[0] == pytest.approx(0.0118)
    r2, _ = stempool.predict_rmse(plan, {"FI": "base", "SE": "S1", "NO": "S2"}, "cv_rmse")
    assert r2 == pytest.approx(np.sqrt(0.0106**2 + 0.0107**2 - 0.0106**2 + 0.0105**2 - 0.0106**2))


def test_the_prediction_refuses_a_missing_score_or_a_probe_of_another_source():
    plan = _plan()
    with pytest.raises(ValueError, match="changes SE"):
        stempool.predict_rmse(plan, {"FI": "S1", "SE": "base", "NO": "base"})
    with pytest.raises(ValueError, match="no official_rmse"):
        stempool.predict_rmse(plan.assign(official_rmse=[0.012, np.nan, 0.0123]),
                              {"FI": "base", "SE": "S1", "NO": "base"})
    with pytest.raises(ValueError, match="base has no"):
        stempool.predict_rmse(plan.assign(official_rmse=np.nan), {"FI": "base", "SE": "base", "NO": "base"})
    with pytest.raises(ValueError, match="not in the plan"):
        stempool.predict_rmse(plan, {"FI": "base", "SE": "S9", "NO": "base"})


def test_combine_builds_one_variant_per_source_and_checks_everything(pool):
    tmp, root, plan = pool
    plan.loc[plan.id == "base", "official_rmse"] = 0.0120
    plan.loc[plan.id == "P_SE", "official_rmse"] = 0.0118
    plan.loc[plan.id == "P_NO", "official_rmse"] = 0.0123
    lines, ok, pred = stempool.combine(plan, {"FI": "base", "SE": "P_SE", "NO": "P_NO"}, HEIGHTS, root,
                                       "both", tmp / "whorls")
    assert ok, "\n".join(lines)
    out = (root / "both" / submit.STEM_NAME).read_text()
    assert stempool.lines_of(out, "SE") == stempool.lines_of(_stem(d_se=0.21).to_csv(index=False), "SE")
    assert stempool.lines_of(out, "NO") == stempool.lines_of(_stem(d_no=0.23).to_csv(index=False), "NO")
    assert stempool.lines_of(out, "FI") == stempool.lines_of(_stem().to_csv(index=False), "FI")
    assert pred == pytest.approx(np.sqrt(0.0120**2 + (0.0118**2 - 0.0120**2) + (0.0123**2 - 0.0120**2)))
    assert (root / "both" / "upload.zip").exists()
    assert (root / "both" / submit.BRANCH_NAME).read_bytes() == (tmp / "whorls" / submit.BRANCH_NAME).read_bytes()


def test_combine_without_scores_still_builds_and_says_no_prediction(pool):
    tmp, root, plan = pool
    lines, ok, pred = stempool.combine(plan, {"FI": "base", "SE": "P_SE", "NO": "base"}, HEIGHTS, root,
                                       "se_only", tmp / "whorls")
    assert ok and pred is None and any("no prediction" in x for x in lines)


def test_combine_refuses_a_probe_that_changes_two_sources_or_a_changed_file(pool):
    tmp, root, plan = pool
    lines, ok, _ = stempool.combine(plan, {"FI": "P_FI_bad", "SE": "base", "NO": "base"}, HEIGHTS, root,
                                    "bad", tmp / "whorls")
    assert not ok and any("FAIL" in x and "differs from the base" in x for x in lines)
    (root / "P_SE" / submit.STEM_NAME).write_text(
        (root / "P_SE" / submit.STEM_NAME).read_text().replace("0.2", "0.3", 1))
    lines, ok, _ = stempool.combine(plan, {"FI": "base", "SE": "P_SE", "NO": "base"}, HEIGHTS, root,
                                    "bad2", tmp / "whorls")
    assert not ok and any("FAIL" in x and "as planned" in x for x in lines)
