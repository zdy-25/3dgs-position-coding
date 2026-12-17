"""Recreate manuscript figures from local PLYs and measured tables."""
if __name__=='__main__':
    from pathlib import Path
    from subprocess import run
    from sys import executable
    Path("paper/figures").mkdir(exist_ok=True,parents=True)
    for script in ("render_figures.py","panels.py","plots.py","plaza_plot.py","angles.py"):
        run([executable,script],check=True)
