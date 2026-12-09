"""paper_figures.py

Print (white-background) versions of the deck's results charts for the written paper. Same data and drawing code as
deck_figures.py and final_figures.py; only the color constants and the output folder change.

Usage (from src/): ../venv/Scripts/python.exe paper_figures.py
Output: artifacts/figures/paper/*.png
"""
import deck_figures as d

# white page: dark ink, light grid and bar tracks, slightly deeper blue/amber so they hold up in print
d.PANEL, d.INK, d.MUTED, d.GRID, d.DEEP = "#FFFFFF", "#1B2430", "#5B6675", "#D3D9E0", "#EDF0F4"
d.BLUE, d.AMBER = "#2F8FCB", "#EFA632"
d.OUT = d.FIG_DIR / "paper"
d.STRAT_COLORS.update({"left": d.BLUE, "right": d.AMBER, "brake first": "#7F8C9C", "neither": "#DDE3EA"})
d.plt.rcParams.update({"text.color": d.INK, "axes.labelcolor": d.MUTED, "xtick.color": d.MUTED,
                       "ytick.color": d.INK, "axes.edgecolor": d.GRID})

import final_figures as f  # noqa: E402  (imports the patched constants above)

f.LIGHT = "#B4C0CD"

if __name__ == "__main__":
    d.main()
    f.main()
