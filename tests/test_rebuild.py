from pathlib import Path

from pcw import rebuild


def test_steps_are_in_order_and_use_existing_scripts(tmp_path):
    items = rebuild.steps("t1", "dataset", str(tmp_path / "nothing"))
    names = [s.name for s in items]
    assert names == ["version", "audit", "stem_data", "whorl_data", "seq_data", "insert_data",
                     "view_data", "stem_cv",
                     "whorl_cv", "zip"]
    for s in items:
        assert Path(s.argv[0]).is_file(), s.argv[0]
    assert {s.kind for s in items} <= {"cpu_small", "cpu", "cpu_big", "gpu"}


def test_label_diff_step_only_when_the_old_data_exists(tmp_path):
    old = tmp_path / "dataset_v0"
    old.mkdir()
    names = [s.name for s in rebuild.steps("t", "dataset", str(old))]
    assert names[:3] == ["version", "audit", "label_diff"]
    assert "label_diff" not in [s.name for s in rebuild.steps("t", "dataset", str(old / "no"))]


def test_every_run_step_carries_the_tag_and_configs_exist():
    for s in rebuild.steps("abc123"):
        if s.argv[0] in ("scripts/run_cv.py", "scripts/make_submission.py"):
            assert s.argv[s.argv.index("--tag") + 1] == "abc123"
            assert Path(s.argv[s.argv.index("--config") + 1]).is_file()


def test_gpu_is_used_only_where_a_network_is_trained():
    import yaml
    for s in rebuild.steps("t"):
        if "--config" in s.argv:
            cfg = yaml.safe_load(Path(s.argv[s.argv.index("--config") + 1]).read_text())
            needs_gpu = "cnn" in cfg.get("whorl", {})
            assert (s.kind == "gpu") == needs_gpu, s.name
        else:
            assert s.kind != "gpu"


def test_list_format_has_three_fields_per_line():
    text = rebuild.format_steps(rebuild.steps("t"))
    for line in text.splitlines():
        name, kind, cmd = line.split("|")
        assert name and kind in ("cpu_small", "cpu", "cpu_big", "gpu") and cmd.startswith("scripts/")


def test_rebuild_configs_are_the_chosen_models():
    import yaml
    for cfg, run in (("stem_v6", "stem_v6"), ("whorl_v7", "whorl_v7"), ("full_v8", "full_v8")):
        assert yaml.safe_load(Path(f"configs/{cfg}.yaml").read_text())["run_id"] == run


def test_final_steps_use_existing_scripts_and_end_with_the_two_shipped_zips():
    items = rebuild.final_steps()
    for s in items:
        assert Path(s.argv[0]).is_file(), s.argv[0]
        assert s.kind != "gpu"
    assert [s.name for s in items][-3:] == ["final", "final_scores", "no_cal"]
    no_cal = items[-1].argv
    assert no_cal[no_cal.index("--decoder") + 1] == "context_matched"


def test_an_empty_tag_adds_no_tag_argument():
    for s in rebuild.steps(""):
        assert "--tag" not in s.argv
    text = rebuild.format_steps(rebuild.steps(""))
    assert "--tag" not in text and "configs/whorl_v7.yaml" in text
