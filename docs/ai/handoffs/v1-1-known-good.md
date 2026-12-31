# Curated results/v1-1

Last updated 2026-12-31. Branch: `sds`. `results/` is git-ignored.

## Goal

Keep a local folder of results that can be checked, without changing
`results/v1`. Also make every published bucket object available locally.

## Status

On 2026-12-31 the public listing of `gs://levante-bench/results/` had 22,690
non-directory objects. Local `results/` was missing 107 of them: all of
`results/v1_sds/`, `results/v1_additional_models/v1/gemini25_pro_rerun/`, and
seven files under nested `results/v1` replicate folders. Those objects were
downloaded. A second listing found 0 missing objects and 0 size mismatches.
`gcloud` still asked for reauthentication; the download used the public
object URLs.

`results/v1-1/` now holds:

- 801 six-task folders copied from `results/v1`, excluding Qwen3.5 and the
  InternVL 3.5 2B German/Spanish runs with unreadable math answers.
- 68 math-fix folders from the published `v1_math_fix` set, excluding
  TinyLLaVA 2.4B. Those solo folders are true-random `0001` runs, not
  baselines.
- 61 completed Qwen thinking-fix runs for 0.8B and 2B, English, German and
  Spanish, stored under `results/v1-1/v1/` with the other model folders.
  Each run has 648 answers, thinking budget 512, batch size 1, and no
  cutoff sentence.

Qwen 4B English thinking-fix jobs were still submitting or queued. 9B and
27B had not been submitted yet. Job `57584844` wrote an extra `0002`;
`v1-1` keeps `0001`.

On 2026-12-31, after `gcloud` login succeeded, `results/v1-1/` was copied
to `gs://levante-bench/results/v1-1/` with `gcloud storage rsync --recursive`.
The bucket prefix then held 15,162 objects and 529,780,855 bytes, matching
the local folder. The Qwen thinking-fix folders were later moved from
`results/v1-1/qwen_fix/` into `results/v1-1/v1/`. A second rsync with
`--delete-unmatched-destination-objects` updated the bucket: 15,162
objects matched locally, and `results/v1-1/qwen_fix/` was gone.

### Post-paper runs moved out of `results/v1` (2026-12-31)

- 8,209 files added to `results/v1` since 2026-06-05 are now in `v1-1`, locally and
  in the bucket, with matching checksums. Most were already there. 47 more went to
  `results/v1-1/v1/`. All December Qwen3.5 German and Spanish runs went to
  `results/v1-1/qwen_thinking_bug/`; don't use them for new analyses.
- The local `results/v1` copies are deleted. **The bucket's `results/v1` copies are
  still there** until the dashboard change in `api/results-report.js` is deployed;
  the live version reads only `results/v1`.
- Left in `results/v1`: two partial runs made in May (`rtx3090-2026-05-*`) and 174
  later edits to paper-era folders, mostly `metadata.json`.
- `analyses.qmd`, `plot_accuracy_by_params.R`, `language_correlations.R` and
  `shared_errors.py` read `v1-1` first. `language_correlations.R` leaves out Qwen 9B
  and 27B until their thinking-fix runs arrive.
- Don't copy bucket `results/v1` back to a local folder before the bucket cleanup.

## Next

After the dashboard is deployed, delete the moved files from the bucket's
`results/v1`, checking each checksum against `results/v1-1` first. The list is in
the local `results/v1-1/moved_from_v1.json` (old path, new path, checksum).

Fetch and check later Qwen 4B/9B/27B thinking-fix jobs, then copy the
verified runs into `results/v1-1/v1/`. Leave `results/v1` unchanged.
