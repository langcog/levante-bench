# Preprint addendum

Last updated 2027-01-01. Branch: `addendum`, local only. The repo is public,
so pushing this branch publishes it; ask before pushing.

## Goal

Re-check the claims of the preprint (arXiv 2606.05497v1, sections 6.1 to 6.5
and Appendix B) on the corrected runs in `results/v1-1/v1`, add Same-Different
as a seventh task, and draft a document for coauthors.

Results, verdicts and wording are private. They live in `addendum/`, which is
git-ignored, and in the private notebook. Keep them out of this file.

## Status

The document builds end to end. Its verdicts are provisional: none of the
three gates below was met on 2026-12-31. It was built anyway so that it can be
re-rendered unchanged when the missing runs arrive. On 2027-01-01 the Gemini
2.5 Pro folders were removed from `results/v1-1/v1/`. The document has not
been re-rendered since then.

## Tracked changes

- `.gitignore`: `/addendum/`.
- `analyses.qmd`: params `results_dirs`, `out_dir`, `extra_models`,
  `distrib_dir` and `exclude`; `save_table()` writes each figure's table as CSV
  when `out_dir` is set; the model sheet falls back to `data/model_info.csv`;
  Same-Different result files are skipped. Defaults keep the old behaviour.

## Private files, in `addendum/`

- `render_sets.sh`: renders `analyses.qmd` once per data set into `tables/`.
- `bootstrap_claims.R`: one number per claim, with item-bootstrap intervals.
- `addendum.qmd`: the document. Every number is computed at render time.
- `extra_models.csv`: models newer than the preprint.

## Data sets

| Set | Read order | Models |
|---|---|---|
| `paper_check`, A | `results/v1` | the preprint's |
| Q | `results/v1_qwen_fix`, then `results/v1` | the preprint's |
| B, C (`BC`) | `results/v1-1/v1`, then `results/v1` | the preprint's; C adds newer ones |

## Gates

The coverage section of the document evaluates these on each render.

- **English:** new-prompt math with 1 fixed-order and 10 random-order runs for
  every paper model, and 10 or more fixed six-task runs in `results/v1-1/v1`
  for Qwen 3.5 4B, 9B and 27B. Exceptions: GPT 5.3 keeps the paper's math.
  Gemini 2.5 Pro is omitted from `v1-1`; Flash is `gemini_3_flash_preview`.
- **Same-Different:** a 30-board two-turn chat run in `results/analysis/` for
  every model in `configs/experiments/sherlock_sds_*_orders10.yaml`. The
  single-turn default prompt is the sensitivity check.
- **German and Spanish:** the English conditions, per model and language.

## Commands

All from the repo root.

```bash
bash addendum/render_sets.sh            # about ten minutes
Rscript addendum/bootstrap_claims.R     # under a minute
python scripts/analysis/sds_pairs.py compare
quarto render addendum/addendum.qmd     # writes addendum/addendum.html
```

R packages needed beyond the notebook's: `patchwork`, `ggrepel`, `Hmisc`.

## Tests

- Set A was compared with the preprint's figures; the differences are listed
  in the document's reproduction section.
- The document renders without error, its internal links resolve, and
  `git status` shows nothing under `addendum/`.
- Not verified: the default render of `analyses.qmd`. It needs the Google
  sheet and `data/assets/trog_type.csv`, which is missing locally.

## Fetch, 2027-01-01

Finished Sherlock jobs were fetched to `~/levante-sherlock-results/`. Nothing
was copied into `results/`, and the bucket was not updated. The document has
not been re-rendered.

Still running at the last check: math job `57594117` (Qwen 3.5 27B Spanish)
and six Qwen thinking-fix jobs, `57591011`, `57591034`, `57591140`,
`57591150`, `57591203` and `57591600`.

Fetched and checked for item counts:

- Math, ten random runs: Gemma 4 26B German; Gemma 4 31B, English, German and
  Spanish; InternVL 3.5 38B English and Spanish; Qwen 3.5 4B German and
  Spanish. The Qwen 3.5 27B English baseline `57595580` is also in.
- Math, timed out, complete runs kept: Qwen 3.5 4B English, 9B English,
  German and Spanish, and 27B English and German.
- Same-Different, 30 boards and 10 orders: the ten jobs that exited 0.
  `57602099` (Molmo2 7B) failed because environment `56563936` lacks
  `einops`. `57602208` (Qwen 3.5 27B) wrote 900 rows, then the job's own
  re-read of the CSV failed with `UnicodeDecodeError`. Neither was
  resubmitted.
- Qwen thinking fix: 129 jobs, each with one complete six-task run. 29 of
  those jobs also hold an extra run folder from a restart.

The fetched Same-Different model names end in `-max1024` or
`-think512-max1024`. The addendum treats those suffixes as a different
prompt, so the files cannot be copied into `results/analysis/` unchanged.

## Unresolved

- The three gates.
- `results/v1` holds some files written after the preprint (Same-Different
  results and local Gemini 3 Flash runs). The renders exclude them; nothing
  was moved.
- Table 1 (prompt sensitivity) and Figure 9 (sentence subtypes) cannot be
  re-checked from the files on this machine.
- The wording section carries a guard: if a verdict changes on a later
  render, a note at its top names the paragraphs to read again.

## Next steps

1. Fetch the seven jobs that were still running, once they finish.
   Math top-ups submitted 2027-01-01, snapshot `run.SA4TwLmCDZ`, environment
   `56563936`, profile `80gb`. IDs are in the local `logs/submit_math_topup.log`:
   `57637205` (4B English, 3 runs), `57637214` (9B English, 3),
   `57637219` (9B German, 7, 12-hour limit), `57637228` (9B Spanish, 4),
   `57637242` (27B English, 3), `57637250` (27B German, 3).
   A job ID is not a finished run.
2. Stage the fetched runs: math into `results/v1-1/v1` with
   `scripts/analysis/replace_math.py`, Qwen thinking-fix runs into
   `results/v1-1/v1`, and Same-Different files into `results/analysis/`
   under the names the existing ten-order files use. Then run
   `python scripts/analysis/sds_pairs.py compare`.
3. Rerun the four commands above and read the status box at the top.
4. When the gates are met, remove the provisional notice by re-rendering, and
   send the HTML to coauthors by a private channel.
