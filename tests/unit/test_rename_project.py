from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "rename_project.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rename_project", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_tree(root: Path, old: str, old_display: str) -> None:
    # Built from the script's own defaults, so this test file holds no literal placeholder and
    # survives the real rename unchanged.
    package = root / "src" / old
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        f'"""{old_display} package."""\nPREFIX = "{old.upper()}_"\n'
    )
    (root / "README.md").write_text(f"# {old_display}\nRun `{old} --help`.\n")
    (root / ".venv").mkdir()
    (root / ".venv" / "site.py").write_text(old)


def test_rename_rewrites_every_form_and_moves_the_package(tmp_path: Path) -> None:
    rename = _load()
    _make_tree(tmp_path, rename.DEFAULT_OLD, rename.DEFAULT_OLD_DISPLAY)

    rename.main(["acme", "--display", "Acme", "--root", str(tmp_path)])

    assert (tmp_path / "src" / "acme" / "__init__.py").read_text() == (
        '"""Acme package."""\nPREFIX = "ACME_"\n'
    )
    assert not (tmp_path / "src" / rename.DEFAULT_OLD).exists()
    assert (tmp_path / "README.md").read_text() == "# Acme\nRun `acme --help`.\n"
    assert (tmp_path / ".venv" / "site.py").read_text() == rename.DEFAULT_OLD  # skipped folder


def test_uv_lock_conflict_markers_get_the_new_length() -> None:
    rename = _load()
    old = rename.DEFAULT_OLD
    line = f"marker = \"extra == 'extra-{len(old)}-{old}-cpu'\", group-{len(old)}-{old}-dev"

    out = rename.rewrite(line, old, rename.DEFAULT_OLD_DISPLAY, "acmecorp", "AcmeCorp")

    assert out == "marker = \"extra == 'extra-8-acmecorp-cpu'\", group-8-acmecorp-dev"


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    rename = _load()
    _make_tree(tmp_path, rename.DEFAULT_OLD, rename.DEFAULT_OLD_DISPLAY)
    before = (tmp_path / "README.md").read_text()

    rename.main(["acme", "--root", str(tmp_path), "--dry-run"])

    assert (tmp_path / "README.md").read_text() == before
    assert (tmp_path / "src" / rename.DEFAULT_OLD).is_dir()
