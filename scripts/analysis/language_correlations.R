# From repo root: Rscript scripts/analysis/language_correlations.R
# Extend analyses.qmd ("Other langs") with Pearson r across models.
# v1-1 has the newer runs; v1 has the paper's, for models not yet in v1-1.
roots <- c("results/v1-1/v1", "results/v1")
tasks <- c("egma-math", "matrix-reasoning", "mental-rotation",
           "theory-of-mind", "trog", "vocab")
previous <- c("gemini_pro", paste0("internvl35-", c(1, 2, 4, 8, 14), "B"),
              "qwen35-0.8B", "qwen35-2B", "smolvlm2-256M", "smolvlm2-500M",
              "smolvlm2-2.2B")
# Add qwen35-9B and qwen35-27B back once their thinking-fix runs are in v1-1.
december <- c("gemma4-26B-A4B-it", "gemma4-31B-it", "internvl35-38B")

read_runs <- function(model, lang) {
  folder <- if (lang == "en") model else paste0(model, "-", lang)
  path <- file.path(roots, folder)
  path <- path[dir.exists(path)][1]
  files <- list.files(path, pattern = "\\.csv$", recursive = TRUE)
  # Require a run directory; nested job/run paths are distinct replicates.
  files <- files[dirname(files) != "." & basename(files) %in% paste0(tasks, ".csv") &
                 !grepl("append_resampling|checkpoint|gemini-3-flash", files)]
  stopifnot(length(files) > 0)
  do.call(rbind, lapply(files, function(file) {
    d <- read.csv(file.path(path, file), colClasses = "character", quote = '"')
    d <- d[!grepl("synthetic", d$trial_id) & !grepl("^ha_", d$item_uid), ]
    correct <- as.logical(d$is_correct)
    if (!length(correct) || anyNA(correct)) stop(folder, "/", file)
    data.frame(model, lang, task = tools::file_path_sans_ext(basename(file)),
               run = dirname(file), n = length(correct), accuracy = mean(correct))
  }))
}

models <- c(previous, december)
runs <- do.call(rbind, lapply(models, function(m)
  do.call(rbind, lapply(c("en", "es", "de"), function(l) read_runs(m, l)))))
scores <- aggregate(accuracy ~ model + task + lang, runs, mean)
wide <- reshape(scores, idvar = c("model", "task"), timevar = "lang", direction = "wide")
stopifnot(nrow(wide) == length(models) * length(tasks), !anyNA(wide))

compare <- function(lang, task_name) {
  d <- if (task_name == "pooled") wide else wide[wide$task == task_name, ]
  x <- d$accuracy.en
  y <- d[[paste0("accuracy.", lang)]]
  old <- d$model %in% previous
  before <- cor(x[old], y[old])
  after <- cor(x, y)
  data.frame(lang, task = task_name, before, after, delta = after - before,
             old_gap_pp = 100 * mean((y - x)[old]), gap_pp = 100 * mean(y - x))
}
results <- do.call(rbind, lapply(c("es", "de"), function(l)
  do.call(rbind, lapply(c(tasks, "pooled"), function(t) compare(l, t)))))
print(results, digits = 4, row.names = FALSE)
