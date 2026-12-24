---
name: paper-notebook
description: Keep the private LEVANTE-bench paper-revision notebook (revision_notebook.qmd) up to date. Use when an analysis for the paper revision produces a finding, a number or a dead end worth keeping, or when the user asks to add to, check, render or summarize the notebook.
---

# Paper notebook

`revision_notebook.qmd` at the repo root records the analyses and results
behind the paper revision. It is git-ignored and exists only on this machine.

## Privacy

This repo is public. The notebook holds reviewer comments and unpublished
plans.

- Never `git add` the notebook, its HTML or `revision_notebook_files/`.
- Do not copy reviewer text or revision plans into tracked files, commit
  messages, pull requests or Slack.
- If the notebook is missing, say so and ask before starting a new one. Do not
  recreate it from memory.

## When to add a section

Add one when a question about the paper has been checked against data, whether
the answer is positive, negative or inconclusive. Skip plans that have not
been run; put those under "Open questions" at the end of the notebook.

## Section template

Append new sections above "Open questions", newest last.

````markdown
## YYYY-MM-DD: the question, in plain words

**Addresses:** reviewer point or paper section, or "own check".
**Inputs:** the result files read, and the script that produced them.

```{r}
# Compute every number quoted below from the files on disk.
```

**Finding.** What the output shows, in one or two sentences.

**Caveats.** What was not checked, and what would change the conclusion.
````

Rules for a section:

- Every number in the prose comes from a chunk in the same section. Do not
  type in numbers from chat.
- Chunks are R, like `analyses.qmd`, and read files with `here()`.
- Chunks only read. Code that produces results belongs in `scripts/analysis/`.
- When a later check overturns a section, keep it and add a dated
  "Superseded by" line that names the new section.

## Render

From the repo root:

```bash
quarto render revision_notebook.qmd
```

Render after each new section and fix any chunk that fails. Then compare the
rendered numbers with the prose before reporting the finding to the user.
