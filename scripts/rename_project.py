#!/usr/bin/env python3
"""Swap the placeholder project name for the final one, everywhere.

Three forms are rewritten in every text file of the repository (and in any --extra paths), and
the package directory src/<old>/ is renamed:

    cardpilot  ->  <new>        package, CLI and folder names
    CardPilot  ->  <Display>    prose
    CARDPILOT  ->  <NEW>        environment-variable prefix

Usage:
    uv run python scripts/rename_project.py kosh --display Kosh [--dry-run] [--extra ../planning]

Afterwards, rename the repository folder itself and run `uv sync` to refresh the lock file.
This script never edits itself, so a later rename passes --old <current-name>.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

DEFAULT_OLD = "cardpilot"
DEFAULT_OLD_DISPLAY = "CardPilot"
REPO_ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "cache",
    "runs",
    "raw",
    "interim",
    "processed",
}


def iter_text_files(roots: Sequence[Path]) -> Iterator[Path]:
    for root in roots:
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if not path.is_file() or path.resolve() == SELF:
                continue
            if SKIP_DIRS.intersection(path.relative_to(root).parts[:-1] if root.is_dir() else ()):
                continue
            with path.open("rb") as handle:
                if b"\0" in handle.read(8192):  # binary file
                    continue
            yield path


def rewrite(text: str, old: str, old_display: str, new: str, display: str) -> str:
    text = text.replace(old.upper(), new.upper()).replace(old_display, display)
    # uv.lock encodes conflicting extras/groups as `extra-<len(name)>-<name>-<extra>`, so the
    # length prefix must change with the name, or `uv sync --locked` rejects the lock file.
    text = re.sub(rf"\b(extra|group)-{len(old)}-{re.escape(old)}-", rf"\1-{len(new)}-{new}-", text)
    return text.replace(old, new)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("new", help="new package name: lowercase letters, digits, underscores")
    parser.add_argument("--display", help="name used in prose (default: capitalised new name)")
    parser.add_argument(
        "--old", default=DEFAULT_OLD, help=f"current package name (default {DEFAULT_OLD})"
    )
    parser.add_argument(
        "--old-display",
        default=DEFAULT_OLD_DISPLAY,
        help=f"current prose name (default {DEFAULT_OLD_DISPLAY})",
    )
    parser.add_argument(
        "--root", default=str(REPO_ROOT), help="repository root (default: this repo)"
    )
    parser.add_argument("--extra", nargs="*", default=[], help="extra files or folders to rewrite")
    parser.add_argument("--dry-run", action="store_true", help="list changes without writing")
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.new):
        parser.error("the new name must be a valid lowercase Python identifier")
    display = args.display or args.new.capitalize()
    root = Path(args.root).resolve()
    roots = [root, *(Path(extra).resolve() for extra in args.extra)]

    changed = 0
    for path in iter_text_files(roots):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        updated = rewrite(text, args.old, args.old_display, args.new, display)
        if updated != text:
            changed += 1
            print(f"{'would update' if args.dry_run else 'updated'}: {path}")
            if not args.dry_run:
                path.write_text(updated, encoding="utf-8")

    package = root / "src" / args.old
    if package.is_dir():
        verb = "would rename" if args.dry_run else "renamed"
        print(f"{verb}: {package} -> {package.with_name(args.new)}")
        if not args.dry_run:
            package.rename(package.with_name(args.new))

    print(f"{changed} file(s) {'would change' if args.dry_run else 'changed'}.")
    if not args.dry_run:
        print("Next: rename the repository folder, then run `uv sync`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
