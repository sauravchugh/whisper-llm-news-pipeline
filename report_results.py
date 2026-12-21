"""Inspect the archived evaluation without model downloads or API use."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

def main():
    path = Path(__file__).resolve().parent / "results" / "historical_metrics.csv"
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["language"]].append((float(row["mean_segment_confidence"]), float(row["perplexity"])))
    print("Language    Clips     Mean confidence     Mean perplexity")
    for lang, values in groups.items():
        print(f"{lang:<12}{len(values):>3}{mean(v[0] for v in values):>19.4f}{mean(v[1] for v in values):>20.2f}")
    print("\nArchived research metrics; neither metric is an accuracy or factuality guarantee.")

if __name__ == "__main__":
    main()
