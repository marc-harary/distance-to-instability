"""Shared publication style for empirical figures."""

from __future__ import annotations

import matplotlib


# Stable redundant encodings for methods that recur across empirical figures.
# Color is retained, but every series also has its own dash and marker.
METHOD_STYLES = {
    "pvalue_laplace": {
        "color": "#1b9e77",
        "linestyle": "-",
        "marker": "o",
    },
    "randomized_response": {
        "color": "#666666",
        "linestyle": (0, (1.4, 2.0)),
        "marker": "^",
    },
    "inverse_sensitivity": {
        "color": "#6a3d9a",
        "linestyle": "-.",
        "marker": "D",
    },
    "laplace_schedule": {
        "color": "#d95f02",
        "linestyle": "--",
        "marker": "s",
    },
    "pointwise_schedule": {
        "color": "#1f78b4",
        "linestyle": (0, (8.0, 3.0)),
        "marker": "v",
    },
}


def apply_paper_style() -> None:
    """Match the manuscript's restrained serif typography and line weights."""

    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.linewidth": 0.7,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
