"""
demo_inject_bugs.py — inject or restore bugs across all demo target files.

Usage:
  python scripts/demo_inject_bugs.py --inject    # inject all bugs (demo ready)
  python scripts/demo_inject_bugs.py --restore   # restore all files to clean state
  python scripts/demo_inject_bugs.py --status    # show which bugs are active
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR     = PROJECT_ROOT / "testing_localstack" / "local_stack_core"

# ── bug definitions ───────────────────────────────────────────────────────────
# Each entry: file, description, clean (correct) string, buggy string

BUGS: list[dict] = [
    # ── catolog_exceptions.py ─────────────────────────────────────────────────
    {
        "file": DEMO_DIR / "catolog_exceptions.py",
        "desc": "Wrong base class: CommonException → CommonServiceException",
        "clean": "class AwsServiceAvailabilityException(CommonServiceException):",
        "buggy": "class AwsServiceAvailabilityException(CommonException):",
    },
    {
        "file": DEMO_DIR / "catolog_exceptions.py",
        "desc": 'Typo in string: "InternalFAilure" → "InternalFailure"',
        "clean": 'super().__init__(code="InternalFailure", message=message, status_code=501)',
        "buggy": 'super().__init__(code="InternalFAilure", message=message, status_code=5001)',
    },
    {
        "file": DEMO_DIR / "catolog_exceptions.py",
        "desc": "Attribute typo: self.error_cde → self.error_code",
        "clean": "        self.error_code = error_code",
        "buggy": "        self.error_cde = error_code",
    },
    # ── accounts.py ───────────────────────────────────────────────────────────
    {
        "file": DEMO_DIR / "accounts.py",
        "desc": "Off-by-one: len(access_key_id) > 20 → >= 20",
        "clean": "    elif len(access_key_id) >= 20:",
        "buggy": "    elif len(access_key_id) > 20:",
    },
    {
        "file": DEMO_DIR / "accounts.py",
        "desc": 'Wrong string prefix: "LKIA-" → "LKIA"',
        "clean": '            elif access_key_id.startswith("LSIA") or access_key_id.startswith("LKIA"):',
        "buggy": '            elif access_key_id.startswith("LSIA") or access_key_id.startswith("LKIA-"):',
    },
    # ── deprecations.py ───────────────────────────────────────────────────────
    {
        "file": DEMO_DIR / "deprecations.py",
        "desc": "Logic inversion: `if deprecations is not None` → `if deprecations is None`",
        "clean": "    if deprecations is None:",
        "buggy": "    if deprecations is not None:",
    },
    # ── plugins.py ────────────────────────────────────────────────────────────
    {
        "file": DEMO_DIR / "plugins.py",
        "desc": "Inverted assertion: `assert not self.spec_path.exists()` → `assert self.spec_path.exists()`",
        "clean": "        assert self.spec_path.exists()",
        "buggy": "        assert not self.spec_path.exists()",
    },
]


# ── helpers ───────────────────────────────────────────────────────────────────

def _status(bug: dict) -> str:
    code = bug["file"].read_text(encoding="utf-8")
    if bug["buggy"] in code:
        return "BUGGY"
    if bug["clean"] in code:
        return "CLEAN"
    return "UNKNOWN"


def cmd_status() -> None:
    print(f"\n{'File':<30} {'Status':<8} Description")
    print("-" * 80)
    for bug in BUGS:
        s = _status(bug)
        marker = "✗" if s == "BUGGY" else ("✓" if s == "CLEAN" else "?")
        print(f"  {marker}  {bug['file'].name:<27} {s:<8} {bug['desc']}")
    print()


def cmd_inject() -> None:
    print("\nInjecting bugs...")
    changed = 0
    for bug in BUGS:
        code = bug["file"].read_text(encoding="utf-8")
        if bug["buggy"] in code:
            print(f"  [skip]    {bug['file'].name}: already buggy")
        elif bug["clean"] in code:
            code = code.replace(bug["clean"], bug["buggy"], 1)
            bug["file"].write_text(code, encoding="utf-8")
            print(f"  [inject]  {bug['file'].name}: {bug['desc']}")
            changed += 1
        else:
            print(f"  [warn]    {bug['file'].name}: neither clean nor buggy string found — skipping")
    print(f"\nDone. {changed} bug(s) injected across {len({b['file'] for b in BUGS})} files.")


def cmd_restore() -> None:
    print("\nRestoring clean versions...")
    changed = 0
    for bug in BUGS:
        code = bug["file"].read_text(encoding="utf-8")
        if bug["clean"] in code:
            print(f"  [skip]    {bug['file'].name}: already clean")
        elif bug["buggy"] in code:
            code = code.replace(bug["buggy"], bug["clean"], 1)
            bug["file"].write_text(code, encoding="utf-8")
            print(f"  [restore] {bug['file'].name}: {bug['desc']}")
            changed += 1
        else:
            print(f"  [warn]    {bug['file'].name}: neither clean nor buggy string found — skipping")
    print(f"\nDone. {changed} fix(es) restored.")


# ── cli ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Inject / restore demo bugs across target files.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--inject",  action="store_true", help="Inject all bugs (demo ready)")
    g.add_argument("--restore", action="store_true", help="Restore all files to clean state")
    g.add_argument("--status",  action="store_true", help="Show current bug status per file")
    args = p.parse_args()

    if args.status:
        cmd_status()
    elif args.inject:
        cmd_inject()
    elif args.restore:
        cmd_restore()


if __name__ == "__main__":
    main()
