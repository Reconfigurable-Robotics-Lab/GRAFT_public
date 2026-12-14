"""Regenerate the paper's aggregate simulation plots from included results."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=Path("figures"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    os.environ.setdefault("MPLBACKEND", "Agg")
    from analysis import experience_generation as generation
    from analysis import zero_shot_comparison as comparison

    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs_root = root / "results"
    statistics = comparison.compute_statistics(runs_root)
    comparison.print_statistics(statistics)
    comparison.save_figure(statistics, output / "zero_shot_comparison_graft", show=False)
    for mode in ["preh", "nonpreh"]:
        runs = [generation.load_run(runs_root / f"{mode}_dic_gen_40_rep{rep}") for rep in [2, 3, 4]]
        generation.validate_repetitions(runs)
        generation.create_figure(runs, output / f"dictionary_generation_{mode}.svg", uncertainty="sd", show=False, dpi=300)


if __name__ == "__main__":
    main()
