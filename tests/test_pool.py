import pandas as pd
import pytest

from pcw import pool


def test_pool_keeps_current_first_and_drops_what_loses_beyond_the_margin():
    cv = {"cur": 0.800, "a": 0.803, "b": 0.7955, "c": 0.7949, "d": 0.790}
    # best 0.803: b loses 0.0075 and c 0.0081, both beyond 0.005; the current setting stays first
    assert pool.in_pool(cv, "cur", 0.005) == ["cur", "a"]
    assert pool.in_pool(cv, "cur", 0.0076) == ["cur", "a", "b"]


def test_current_setting_stays_even_when_it_is_outside_the_margin():
    cv = {"cur": 0.790, "a": 0.800, "b": 0.798}
    assert pool.in_pool(cv, "cur", 0.005) == ["cur", "a", "b"]


def test_context_best_can_exclude_candidates():
    cv = {"cur": 0.800, "a": 0.801}
    assert pool.in_pool(cv, "cur", 0.005, best=0.810) == ["cur"]


def test_pool_is_capped_and_ordered_by_score():
    cv = {"cur": 0.80, **{f"x{i}": 0.80 + 0.0001 * i for i in range(12)}}
    got = pool.in_pool(cv, "cur", 0.01, cap=8)
    assert len(got) == 8 and got[0] == "cur" and got[1] == "x11" and got[-1] == "x5"


def test_missing_current_is_an_error():
    with pytest.raises(ValueError):
        pool.in_pool({"a": 1.0}, "cur", 0.005)


def test_pad_repeats_the_current_setting():
    assert pool.pad(["cur", "a"], 4) == ["cur", "a", "cur", "cur"]
    with pytest.raises(ValueError):
        pool.pad(["cur", "a", "b"], 2)


def test_plan_has_one_row_per_zip_of_the_longest_list():
    lists = {"FI": ["f0", "f1"], "SE": ["s0", "s1", "s2"], "NO": ["n0"]}
    cv = {"FI": {"f0": 0.8, "f1": 0.79}, "SE": {"s0": 0.7, "s1": 0.71, "s2": 0.69}, "NO": {"n0": 0.42}}
    t = pool.plan_table(lists, cv)
    assert list(t.k) == [1, 2, 3]
    assert list(t.FI) == ["f0", "f1", "f0"] and list(t.NO) == ["n0", "n0", "n0"]
    assert list(t.SE_cv_f1) == [0.7, 0.71, 0.69]
    assert pool.zip_for(t, "FI", "f0") == 1 and pool.zip_for(t, "SE", "s2") == 3
    with pytest.raises(ValueError):
        pool.zip_for(t, "NO", "n9")


def test_source_lines_pick_the_trees_of_a_source():
    text = "TreeID,Z,whorl_number\nedge_001,1.0,1\nplot1_tree2,2.0,1\n"
    assert pool.source_lines(text, ("SE",)) == ["edge_001,1.0,1"]
    assert pool.source_lines(text, ("NO",)) == ["plot1_tree2,2.0,1"]


H = {"101": 12.4, "edge_001": 15.2, "plot1_tree2": 20.0}


def _build_pool(root):
    """A stem folder and two pool zips of three trees (one per source) with different whorls."""
    from pcw import scoring, submit

    prof = {}
    for t, top in H.items():
        g = scoring.dense_grid(top)
        prof[t] = scoring.extend_above_top(g, 0.3 - 0.01 * g, top)
    stem = submit.format_stem(prof)
    submit.write_upload(submit.format_branch({t: [3.0, 4.0] for t in H}), stem, H, root / "stem_c6")
    lists = {"FI": ["f0", "f1"], "SE": ["s0", "s1"], "NO": ["n0", "n1"]}
    cv = {s: {n: 0.5 for n in v} for s, v in lists.items()}
    plan = pool.plan_table(lists, cv)
    shas = []
    for k in (1, 2):
        whorls = {"101": [2.0 + k, 5.0], "edge_001": [3.0, 6.0 + 0.1 * k, 9.0], "plot1_tree2": [1.5 * k, 8.0]}
        out = submit.write_upload(submit.format_branch(whorls), stem, H, root / f"pool_{k}")
        shas.append(pool.sha256(out.read_bytes()))
    plan["zip_sha256"] = shas
    return plan


def _stem_counts(root) -> dict:
    n = pd.read_csv(root / "stem_c6" / "stem_references.csv", dtype={"TreeID": str}).TreeID.value_counts()
    return {"FI": int(n["101"]), "SE": int(n["edge_001"]), "NO": int(n["plot1_tree2"])}


def test_combine_takes_each_source_from_its_pool_zip(tmp_path):
    plan = _build_pool(tmp_path)
    chosen = {"FI": "f1", "SE": "s0", "NO": "n1"}
    lines, ok = pool.combine(plan, chosen, H, tmp_path, expect_stem=_stem_counts(tmp_path))
    assert ok, lines
    b = pd.read_csv(tmp_path / "final" / "branch_references.csv", dtype={"TreeID": str})
    z = {t: list(g.sort_values("Z").Z) for t, g in b.groupby("TreeID")}
    assert z == {"101": [4.0, 5.0], "edge_001": [3.0, 6.1, 9.0], "plot1_tree2": [3.0, 8.0]}
    assert list(b.TreeID.unique()) == sorted(H)  # tree order as in a normal build


def test_combine_flags_the_wrong_stem_row_counts(tmp_path):
    plan = _build_pool(tmp_path)
    lines, ok = pool.combine(plan, {"FI": "f0", "SE": "s0", "NO": "n0"}, H, tmp_path)
    assert not ok and any("stem rows" in x and "FAIL" in x for x in lines)


def test_combine_refuses_a_changed_pool_zip(tmp_path):
    plan = _build_pool(tmp_path)
    with open(tmp_path / "pool_2" / "upload.zip", "ab") as f:
        f.write(b"x")
    lines, ok = pool.combine(plan, {"FI": "f1", "SE": "s0", "NO": "n0"}, H, tmp_path,
                             expect_stem=_stem_counts(tmp_path))
    assert not ok and any("FAIL" in x and x.startswith("FI") for x in lines)
