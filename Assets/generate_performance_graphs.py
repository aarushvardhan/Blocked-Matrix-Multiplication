import os
from pathlib import Path

import matplotlib.pyplot as plt

# Benchmark data captured from README tables (times in seconds)
BENCHMARKS = {
    "medium_1000": {
        "title": "Medium Benchmark (1,000 matrix pairs)",
        "filename": "benchmark_medium_1000.png",
        "times": {
            "Blocked": 0.0134,
            "Parallel - 2 cores": 0.0868,
            "Parallel - 4 cores": 0.0803,
            "Parallel - 16 cores": 0.1051,
        },
    },
    "large_5000": {
        "title": "Large Benchmark (5,000 matrix pairs)",
        "filename": "benchmark_large_5000.png",
        "times": {
            "Blocked": 0.0693,
            "Parallel - 2 cores": 0.1250,
            "Parallel - 4 cores": 0.0887,
            "Parallel - 16 cores": 0.1286,
        },
    },
    "full_20000": {
        "title": "Full Benchmark (20,000 matrix pairs)",
        "filename": "benchmark_full_20000.png",
        "times": {
            "Blocked": 0.2971,
            "Parallel - 2 cores": 0.2863,
            "Parallel - 4 cores": 0.2262,
            "Parallel - 16 cores": 0.2773,
        },
    },
    "extreme_2500000": {
        "title": "Extreme Benchmark (2,500,000 matrix pairs)",
        "filename": "benchmark_extreme_2500000.png",
        "times": {
            "Blocked": 31.8305,
            "Parallel - 2 cores": 40.6775,
            "Parallel - 4 cores": 24.1566,
            "Parallel - 16 cores": 20.9243,
        },
    },
}

COLOUR_MAP = {
    "Blocked": "#1f77b4",
    "Parallel - 2 cores": "#ff7f0e",
    "Parallel - 4 cores": "#2ca02c",
    "Parallel - 16 cores": "#d62728",
}

MARKERS = {
    "Blocked": "o",
    "Parallel - 2 cores": "s",
    "Parallel - 4 cores": "^",
    "Parallel - 16 cores": "D",
}


def main() -> None:
    output_dir = Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    for benchmark_key, benchmark_data in BENCHMARKS.items():
        methods = list(benchmark_data["times"].keys())
        times = list(benchmark_data["times"].values())

        # Prepare plot
        fig, ax = plt.subplots(figsize=(8, 5))

        # Plot each method's time, keeping the x-axis as categorical positions
        ax.plot(
            methods,
            times,
            color="#444444",
            linewidth=1,
            marker="o",
            markersize=6,
            label="Execution Time",
        )

        # Highlight individual points with specific colours/markers
        for method, time in benchmark_data["times"].items():
            ax.scatter(
                method,
                time,
                color=COLOUR_MAP.get(method, "#444444"),
                marker=MARKERS.get(method, "o"),
                s=80,
                label=method if method != "Blocked" else None,
                zorder=3,
            )

        # Baseline dotted line at blocked time
        baseline_time = benchmark_data["times"]["Blocked"]
        ax.axhline(
            baseline_time,
            color=COLOUR_MAP["Blocked"],
            linestyle=(0, (5, 5)),
            linewidth=1.5,
            label="Blocked Baseline" if "Blocked Baseline" not in ax.get_legend_handles_labels()[1] else None,
        )

        ax.set_title(benchmark_data["title"], fontsize=14, fontweight="bold")
        ax.set_ylabel("Time (seconds)", fontsize=12)
        ax.set_xlabel("Implementation", fontsize=12)
        ax.grid(which="major", axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", rotation=20)

        # Build a clean legend without duplicates; choose location per-benchmark
        handles, labels = ax.get_legend_handles_labels()
        if handles and labels:
            # Remove duplicated labels
            seen = set()
            final_handles = []
            final_labels = []
            for handle, label in zip(handles, labels):
                if label and label not in seen:
                    final_handles.append(handle)
                    final_labels.append(label)
                    seen.add(label)
            # Choose legend location per-benchmark:
            # - medium_1000 and large_5000: lower-right
            # - full_20000: lower-left
            # - extreme_2500000: upper-right (dense plot)
            if benchmark_key in ("medium_1000", "large_5000"):
                legend_loc = "lower right"
            elif benchmark_key == "full_20000":
                legend_loc = "lower left"
            else:
                legend_loc = "upper right"
            ax.legend(final_handles, final_labels, loc=legend_loc, frameon=True)

        plt.tight_layout()
        output_path = output_dir / benchmark_data["filename"]
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        print(f"[INFO] Saved graph to {output_path}")


if __name__ == "__main__":
    main()
