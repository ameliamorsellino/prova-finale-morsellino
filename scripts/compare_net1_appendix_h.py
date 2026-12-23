from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT
    / "results"
    / "evaluation"
    / "full"
)

OUTPUT_DIR = INPUT_DIR / "appendix_h"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


REFERENCE = {
    "t0": {
        "overall": 59.1,
        "replay": 61.5,
        "novel": 56.6,
    },
    "chronos2": {
        "overall": 43.7,
        "replay": 52.9,
        "novel": 32.8,
    },
    "tirex2": {
        "overall": 41.4,
        "replay": 40.5,
        "novel": 42.2,
    },
}

LABELS = {
    "t0": "t0-gamma",
    "chronos2": "Chronos-2",
    "tirex2": "TiRex-2",
}

PAPER_TASKS = 13265


# Verify complete evaluation

manifest = pd.read_csv(
    ROOT
    / "data"
    / "tasks"
    / "full"
    / "tasks.csv"
)

excluded = pd.read_csv(
    INPUT_DIR / "excluded_tasks.csv"
)

expected_tasks = (
    len(manifest) - len(excluded)
)

overall = pd.read_csv(
    INPUT_DIR / "overall_metrics.csv"
)

scenario = pd.read_csv(
    INPUT_DIR / "scenario_metrics.csv"
)

overall = overall.set_index("model")

for model in REFERENCE:

    assert (
        overall.loc[model, "n_tasks"]
        == expected_tasks
    )

    model_scenarios = scenario[
        scenario["model"] == model
    ]

    assert (
        model_scenarios["n_tasks"].sum()
        == expected_tasks
    )


# Build comparison table

results = []

for model, reference_scores in REFERENCE.items():

    for group, paper_score in (
        reference_scores.items()
    ):

        if group == "overall":

            local = overall.loc[model]

        else:

            local = scenario[
                (scenario["model"] == model)
                & (scenario["scenario"] == group)
            ].iloc[0]

        local_score = float(
            local["skill_wql_pct"]
        )

        results.append({
            "model": LABELS[model],
            "scenario": group,
            "paper_wql_skill_pct": paper_score,
            "replicated_wql_skill_pct": (
                local_score
            ),
            "difference_pp": (
                local_score - paper_score
            ),
            "replicated_group_tasks": int(
                local["n_tasks"]
            ),
            "paper_total_tasks": PAPER_TASKS,
            "paper_source": (
                "Appendix H - Table 17"
                if group == "overall"
                else "Appendix H - Figure 14"
            ),
        })


comparison = pd.DataFrame(results)

comparison.to_csv(
    OUTPUT_DIR / "appendix_h_comparison.csv",
    index=False,
)

print(
    comparison.round(3).to_string(
        index=False
    )
)


# Generate comparison figure

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14, 5),
    layout="constrained",
)

x = np.arange(3)

width = 0.35

for ax, group in zip(
    axes,
    ["overall", "replay", "novel"],
):

    subset = comparison[
        comparison["scenario"] == group
    ]

    paper_bars = ax.bar(
        x - width / 2,
        subset["paper_wql_skill_pct"],
        width,
        label="WhatIf-Bench",
        color="#999999",
    )

    local_bars = ax.bar(
        x + width / 2,
        subset["replicated_wql_skill_pct"],
        width,
        label="Our reproduction",
        color="#4477AA",
    )

    ax.bar_label(
        paper_bars,
        fmt="%.1f%%",
        padding=3,
    )

    ax.bar_label(
        local_bars,
        fmt="%.1f%%",
        padding=3,
    )

    ax.set_xticks(
        x,
        subset["model"],
    )

    ax.set_title(
        group.capitalize()
    )

    ax.set_ylabel(
        "wQL Skill (%)"
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.legend()

    ax.margins(y=0.15)

fig.suptitle(
    "Net1 - WhatIf-Bench Appendix H comparison"
)

fig.savefig(
    OUTPUT_DIR / "appendix_h_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT_DIR / "appendix_h_comparison.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("\nAppendix H comparison PASSED.")