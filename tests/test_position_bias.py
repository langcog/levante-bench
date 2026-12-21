import csv
import json

from scripts.analysis.position_bias import report


def test_position_bias_tracks_content_not_letters(tmp_path):
    for seed in range(3):
        run = tmp_path / str(seed)
        (run / "cache").mkdir(parents=True)
        meta = dict(
            model="test",
            tasks=["task"],
            run_seed=seed + 1,
            true_random_option_order=seed < 2,
        )
        (run / "metadata.json").write_text(json.dumps(meta))
        labels = ["A", "B"]
        key = labels[seed % 2]
        cache = {}
        with (run / "task.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["trial_id", "correct_label", "predicted_label"])
            for trial, pred in enumerate([key, "A", ""]):
                writer.writerow([trial, key, pred])
                cache[trial] = dict(
                    trial_id=str(trial),
                    correct_label=key,
                    predicted_label=pred,
                    option_labels=labels,
                    options=["cat", "dog"][:: -1 if seed else 1],
                )
        (run / "cache/responses.json").write_text(json.dumps(cache))

    a, b = report(tmp_path)
    assert a["trials"] == 6 and a["runs"] == 2
    assert a["selected"] == 3 and b["selected"] == 1
    assert a["parse_failure_rate"] == 2 / 6
    assert a["accuracy"] == a["uniform_rate"] == a["key_rate"] == 0.5
    assert a["moved_pairs"] == 2 and a["consistency"] == 0.5

    (tmp_path / "1/cache/responses.json").unlink()
    a, b = report(tmp_path)
    assert a["order_coverage"] == 0.5
    assert a["consistency"] is None and a["uniform_rate"] is None
