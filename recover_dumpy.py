#!/usr/bin/env python3
"""
Generate a complete environment + schema + source snapshot
for the regal-sim debugging and recovery process.

Creates: regal-sim/recover021126/
"""

import os
import sys
import subprocess
from pathlib import Path
import inspect
import pkgutil

# ---------------------------
# Create output directory
# ---------------------------

root = Path(__file__).resolve().parent
outdir = root / "recover021126"
outdir.mkdir(exist_ok=True)

print(f"[OK] Output directory: {outdir}")


def write_text(filename: str, text: str):
    path = outdir / filename
    path.write_text(text, encoding="utf-8")
    print(f"[OK] Wrote {path.relative_to(root)}")


# ---------------------------
# 1) pip freeze
# ---------------------------

try:
    freeze_out = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    write_text("env_pip_freeze.txt", freeze_out)
except Exception as e:
    write_text("env_pip_freeze.txt", f"ERROR: {e}")

# ---------------------------
# 2) pip list
# ---------------------------

try:
    list_out = subprocess.check_output(
        [sys.executable, "-m", "pip", "list", "--format=columns"], text=True
    )
    write_text("env_pip_list.txt", list_out)
except Exception as e:
    write_text("env_pip_list.txt", f"ERROR: {e}")

# ---------------------------
# 3) Python path snapshot
# ---------------------------

try:
    import platform
    import site

    lines = []
    lines.append(f"Python: {platform.python_version()}")
    lines.append(f"Executable: {sys.executable}")
    lines.append("")

    lines.append("Site-packages:")
    try:
        for p in site.getsitepackages():
            lines.append(f"  {p}")
    except Exception:
        lines.append("  (site.getsitepackages not available in this environment)")

    lines.append("")
    lines.append("sys.path:")
    for p in sys.path:
        lines.append(f"  {p}")

    write_text("env_sys_path.txt", "\n".join(lines))

except Exception as e:
    write_text("env_sys_path.txt", f"ERROR: {e}")

# ---------------------------
# 4) Dump SweepConfig definition
# ---------------------------

try:
    from regal.sweeps.runner import SweepConfig
    write_text("sweepconfig_definition.txt", inspect.getsource(SweepConfig))
except Exception as e:
    write_text("sweepconfig_definition.txt", f"ERROR: {e}")

# ---------------------------
# 5) Dump RegalInputs definition
# ---------------------------

try:
    from regal.io.schema import RegalInputs
    write_text("regalinp_definition.txt", inspect.getsource(RegalInputs))
except Exception as e:
    write_text("regalinp_definition.txt", f"ERROR: {e}")

# ---------------------------
# 6) Dump regal package tree
# ---------------------------

try:
    import regal

    root_pkg = Path(regal.__file__).resolve().parent
    lines = [f"regal package root: {root_pkg}", ""]

    for dp, dn, fn in os.walk(root_pkg):
        rel = Path(dp).relative_to(root_pkg)
        indent = "  " * len(rel.parts)
        lines.append(f"{indent}{Path(dp).name}/")
        for f in fn:
            lines.append(f"{indent}  {f}")

    write_text("regal_tree.txt", "\n".join(lines))

except Exception as e:
    write_text("regal_tree.txt", f"ERROR: {e}")

# ---------------------------
# 7 & 8) Backup Home.py and plots.py
# ---------------------------

def safe_copy(module_path: str, fname_out: str):
    try:
        src = Path(module_path)
        if src.exists():
            text = src.read_text(encoding="utf-8")
            write_text(fname_out, text)
        else:
            write_text(fname_out, f"ERROR: file not found: {src}")
    except Exception as e:
        write_text(fname_out, f"ERROR: {e}")

safe_copy("regal/app/Home.py", "home_baseline.py")
safe_copy("regal/viz/plots.py", "plots_baseline.py")

print("\n[COMPLETE] Recovery snapshot written to recover021126/")
