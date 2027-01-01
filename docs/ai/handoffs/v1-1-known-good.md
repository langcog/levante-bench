# Curated results/v1-1

Last updated 2027-01-01. Branch: `addendum`. `results/` is git-ignored.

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
  `results/v1-1/qwen_thinking_bug/`. That local folder was deleted on 2027-01-01.
- The `results/v1` copies are deleted, locally and in the bucket. The bucket keeps
  deleted objects for 7 days. The names and generations needed to restore them are
  in the local `results/v1-1/deleted_from_bucket_v1.txt`, and old and new paths in
  `results/v1-1/moved_from_v1.json`.
- The dashboard was deployed the same day and reads `v1-1` first. Qwen 4B German and
  Spanish are off it until their thinking-fix runs are in `results/v1-1/v1/`.
- The Vercel project is not connected to GitHub, so pushing does not deploy. Deploy
  with `vercel deploy --prod` from a clean export of `main`.
- Left in `results/v1`: two partial runs made in May (`rtx3090-2026-05-*`) and 174
  later edits to paper-era folders, mostly `metadata.json`.
- `analyses.qmd`, `plot_accuracy_by_params.R`, `language_correlations.R` and
  `shared_errors.py` read `v1-1` first. `language_correlations.R` leaves out Qwen 9B
  and 27B until their thinking-fix runs arrive.
- Other checkouts may still have the moved files in their local `results/v1`. Don't
  sync those folders back to the bucket.

### Math prompts

All `v1-1` math should use the new prompts, apart from the
[exceptions](../decisions.md). As of 2026-12-31, 4:20 PM, 49 folders in
`results/v1-1/v1/` are switched and uploaded; `MANIFEST.json` lists them under
`new_math_prompts`. Replaced math that isn't also in `results/v1` is in
`results/v1-1/old_math_prompts/`. `results/v1-1/v1_math_fix/` still has the earlier
new-prompt math, one run per model and language.

To switch a model, run this from the repo root, without `--apply` first to see the plan:
`python3 scripts/analysis/replace_math.py MODEL --new RUNS_DIR --apply`. Then upload the
model folder and compare checksums. The script checks items, language and option order, and
counts unreadable answers. Compare token limits and answer format yourself.

- **`gemini_pro` has called Gemini 3 Flash since 2026-05-04**
  ([details](../troubleshooting.md)). Flash's new math came from
  `results/math_fix_runs/v1/gemini_pro`, whose 512-token thinking budget was the default
  when the paper's Flash runs were made. `math_fix_runs/v1/gemini3_flash` used 128.
- The German and Spanish `gemini_pro` math runs are also Flash. David chose to let them
  finish and relabel them as Flash. `v1_math_fix/gemini_pro*` are Flash too.

- **Sherlock reruns:** 126 jobs, a baseline and a 10-run job per model and language. IDs
  are in the local `logs/submit_math_{10x,baseline}.log`. All 63 baselines are finished.
  Random runs still to come: Gemma 26B German, Gemma 31B (all languages), InternVL 38B
  English, and Qwen 4B, 9B and 27B (all languages). InternVL 38B Spanish is finished but
  not fetched.
- **Likely to run out of time:** the 10-run Qwen 4B and 9B jobs have 4 hours but need about
  4 to 7 or more. Qwen 27B has 10 hours and may need 9 to 13. Finished runs are kept, so
  submit only the missing ones, with a longer limit, once those jobs end. David approved
  this on 2026-12-31.
- **Restarted jobs** can hold an extra run from before the restart. For Gemma E2B English
  (`57592340`), `0001` was dropped and the ten runs after the restart were kept.
- Assembled runs are in the local `results/math_fix_runs/sherlock/MODEL/`. Gemini German and
  Spanish are in `results/math_fix_runs/v1/`. InternVL 2B is on decimate.
- The Qwen math reruns use the fixed thinking code, so the old-prompt math in the
  remaining thinking-fix jobs is not needed. Their other five tasks are.
- GPT 5.3, GPT 5.5, Molmo2 and the four TinyLLaVA 2.4B folders won't be rerun and keep
  old-prompt math.
- On 2027-01-01 the SDS-only `gemini_pro-flash-lite` folder was removed from
  `results/v1-1/v1/`. It was a July Gemini 3.1 Flash-Lite Preview run, not
  Gemini 3.5 Flash-Lite.
- On 2027-01-01 the Gemini 2.5 Pro folders `gemini_pro`, `gemini_pro-de` and
  `gemini_pro-es` were removed from `results/v1-1/v1/`. Flash stays in
  `gemini_3_flash_preview`: baseline and `0001`–`0009` have all six tasks,
  and `0010` is math only. The paper 2.5 Pro runs remain in `results/v1`.

## SDS pair matching

On 2026-12-31, English SDS jobs were submitted for models that did not yet
have a ten-order distinct-pair run. SDS has no separate fixed-order
baseline; each job is seed 0 with `orders: 10` and `distinct: true`.
IDs are in `logs/submit_sds_orders10.log`. Snapshot `run.aoMxlmgRI3`.
Jobs `57601964` through `57602460`. A job ID is not a finished run.

Skipped because a ten-order distinct file already exists: Gemma 4 E2B,
E4B and 31B, InternVL 3.5 1B, 2B and 4B, Ministral 3B and 8B, Qwen3.5
0.8B and 2B, TinyLLaVA 3.1B. Hosted Gemini and GPT were not submitted.

## Next

`scripts/analysis/publish_qwen_fix.py` fetches finished Qwen thinking-fix jobs into
`results/v1_qwen_fix/` only. It makes one pass; the copy that ran in a loop was stopped on
2026-12-31, 4:30 PM, because Sherlock forbids unattended polling. Check new runs there and copy them into
`results/v1-1/v1/`. Leave `results/v1` unchanged.

Added so far for Qwen 4B, 2026-12-31: 17 of 69 English runs, 1 German and 2 Spanish.
9B and 27B: none yet. Because analyses read a model from `v1-1` once its folder
exists, Qwen 4B results rest on these partial sets until the rest are copied.
Don't replace 0.8B German `0009`; `v1-1` keeps that job's first run on purpose.
