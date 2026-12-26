"""Report paired LR interactions from the term isolation suite."""

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("aggregate", type=Path)
    args = parser.parse_args()
    if args.aggregate.is_dir():
        rows = [json.loads(p.read_text()) for p in args.aggregate.glob("*/summary.json")]
    else:
        rows = json.loads(args.aggregate.read_text())["raw_runs"]
    scores = {
        (r["name"], r["seed"]): r["linear_test_accuracy"]
        for r in rows
        if r.get("status") == "completed" and r.get("linear_test_accuracy") is not None
    }
    seeds = sorted({r["seed"] for r in rows})
    for term in ("variance", "covariance", "both"):
        differences = {}
        for seed in seeds:
            keys = [
                (f"{name}-lr{lr}", seed) for lr in ("0.0003", "0.003") for name in (term, "plain")
            ]
            if all(k in scores for k in keys):
                low_reg, low_plain, high_reg, high_plain = (scores[k] for k in keys)
                differences[seed] = 100 * ((high_reg - high_plain) - (low_reg - low_plain))
        print(
            json.dumps(
                {
                    "term": term,
                    "interaction_pp_by_seed": differences,
                    "mean_pp": statistics.mean(differences.values()) if differences else None,
                    "sample_sd_pp": statistics.stdev(differences.values())
                    if len(differences) > 1
                    else None,
                    "complete_seeds": len(differences),
                }
            )
        )


if __name__ == "__main__":
    main()
