# Preprint addendum

Last updated 2026-12-31. Branch: `addendum`, local only. The repo is public,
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
re-rendered unchanged when the missing runs arrive.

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
  for Qwen 3.5 4B, 9B and 27B. Exceptions: GPT 5.3 keeps the paper's math;
  Gemini 2.5 Pro has no math in `v1-1`.
- **Same-Different:** a result in `results/analysis/` for every model in
  `configs/experiments/sherlock_sds_*_orders10.yaml`.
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

1. Fetch the finished math and Same-Different jobs (see
   [math-prompt-rerun.md](math-prompt-rerun.md) and
   [v1-1-known-good.md](v1-1-known-good.md)).
2. Rerun the four commands above and read the status box at the top.
3. When the gates are met, remove the provisional notice by re-rendering, and
   send the HTML to coauthors by a private channel.
