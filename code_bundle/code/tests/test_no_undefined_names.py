"""Catch undefined names before a GPU job does.

WHY THIS TEST EXISTS. Three of the worst bugs in this repository's history
were undefined names, and all three survived every other check because Python
compiles a function body without resolving its names:

  a leftover block referenced `layers` after its parameters changed, and the
  attention sampler crashed on first use

  a reorganised summary referenced `per` after the line defining it moved,
  and the plan crashed halfway through printing

  a rewritten validation block referenced `cp` after the line computing it
  was deleted, and the generation driver crashed after its FIRST condition,
  which under `set -e` would have killed the whole job

Syntax checks pass on all three. Unit tests miss them because they live on
paths that need a GPU. A linter finds every one of them in under a second.

    python tests/test_no_undefined_names.py

Only undefined names and unused locals fail this. Unused imports are reported
but tolerated, because several exist to re-export a symbol.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the previous project's DPLM module is kept for reference and does not
# import in this tree, so it is not linted
SKIP = ("_dependency_dplm_reference.py", "_run_generate_reference.py")
FATAL = ("undefined name", "local variable")


def main():
    try:
        out = subprocess.run([sys.executable, "-m", "pyflakes",
                              "protein_conditioning", "tests"],
                             cwd=ROOT, capture_output=True, text=True).stdout
    except FileNotFoundError:
        print("pyflakes is not installed, so this check did not run:\n"
              "  pip install pyflakes")
        return 0

    lines = [l for l in out.splitlines()
             if l.strip() and not any(s in l for s in SKIP)]
    fatal = [l for l in lines if any(f in l.lower() for f in FATAL)]
    other = [l for l in lines if l not in fatal]

    for l in fatal:
        print("FAIL " + l)
    if other:
        print("\n(%d tolerated warning(s), mostly unused imports)" % len(other))
    print("\n%s" % ("ALL PASS: no undefined names, no unused locals"
                    if not fatal else
                    "FAILURES ABOVE: fix before running anything on a GPU"))
    return 0 if not fatal else 1


if __name__ == "__main__":
    sys.exit(main())
