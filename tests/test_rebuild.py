from pathlib import Path

from pcw import rebuild


def test_list_format_has_three_fields_per_line():
    text = rebuild.format_steps(rebuild.reproduce_steps(4))
    for line in text.splitlines():
        name, kind, cmd = line.split("|")
        assert name and kind in ("cpu_small", "cpu", "cpu_big", "gpu") and cmd.startswith("scripts/")


def test_reproduce_steps_use_the_kept_configs():
    for s in rebuild.reproduce_steps(4):
        if "--config" in s.argv:
            assert Path(s.argv[s.argv.index("--config") + 1]).is_file(), s.name
