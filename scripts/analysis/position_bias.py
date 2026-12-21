"""From repo root: python scripts/analysis/position_bias.py results/v1

One CSV row per model/language/task/label. Only randomized runs are pooled.
Frequencies and accuracy include parse failures in the denominator. Uniform
expectation averages 1/n over trials offering the label (zero otherwise).
Consistency is the fraction of parsed cross-run pairs choosing the same
option content when the correct label moved. Blank means insufficient data.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def signature(row):
    return tuple(
        row.get(k) or ""
        for k in ("trial_id", "item_uid", "correct_label", "predicted_label")
    )


def report(root):
    groups = defaultdict(list)
    for path in sorted(root.rglob("metadata.json")):
        meta = json.loads(path.read_text())
        if meta.get("true_random_option_order") is not True:
            continue
        run = path.parent
        model = meta.get("model_label") or meta["model"]
        for task in meta["tasks"]:
            if (run / f"{task}.csv").exists():
                groups[model, meta.get("prompt_language", "en"), task].append(
                    (run, meta.get("run_seed") or str(run))
                )

    for (model, language, task), runs in groups.items():
        predictions, keys, expected = Counter(), Counter(), Counter()
        items = defaultdict(list)
        n = failed = correct = covered = 0
        for run, seed in runs:
            cache = run / "cache/responses.json"
            orders = defaultdict(set)
            if cache.exists():
                for entry in json.loads(cache.read_text()).values():
                    labels = tuple(entry.get("option_labels") or [])
                    options = tuple(map(str, entry.get("options") or []))
                    if labels and len(labels) == len(options):
                        orders[signature(entry)].add((labels, options))
            occurrences = Counter()
            with (run / f"{task}.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    trial, uid, key, pred = signature(row)
                    if not key:  # non-choice trials
                        continue
                    n += 1
                    keys[key] += 1
                    predictions[pred] += 1
                    failed += not pred
                    correct += pred == key
                    occurrences[trial, uid] += 1
                    matches = orders[signature(row)]
                    if len(matches) != 1:
                        continue
                    labels, options = next(iter(matches))
                    if key not in labels:
                        continue
                    covered += 1
                    for label in labels:
                        expected[label] += 1 / len(labels)
                    if pred in labels and len(set(options)) == len(options):
                        identity = (
                            trial,
                            uid,
                            occurrences[trial, uid],
                            tuple(sorted(options)),
                            options[labels.index(key)],
                        )
                        items[identity].append((seed, key, options[labels.index(pred)]))

        pairs = consistent = 0
        for answers in items.values():
            for (s1, k1, a1), (s2, k2, a2) in combinations(answers, 2):
                if s1 != s2 and k1 != k2:
                    pairs += 1
                    consistent += a1 == a2
        for label in sorted(
            (keys.keys() | predictions.keys() | expected.keys()) - {""}
        ):
            yield dict(
                model=model,
                language=language,
                task=task,
                runs=len(runs),
                trials=n,
                accuracy=correct / n,
                parse_failure_rate=failed / n,
                order_coverage=covered / n,
                moved_pairs=pairs,
                consistency=consistent / pairs if pairs else None,
                label=label,
                selected=predictions[label],
                selection_rate=predictions[label] / n,
                key_rate=keys[label] / n,
                uniform_rate=expected[label] / n if covered == n else None,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/v1"))
    rows = report(parser.parse_args().root)
    first = next(rows, None)
    if not first:
        parser.error("no randomized multiple-choice results found")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(first))
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
