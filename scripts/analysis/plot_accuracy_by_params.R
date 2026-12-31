# From repo root: Rscript scripts/analysis/plot_accuracy_by_params.R
# Redraw preprint Figure 2 (analyses.qmd, "Accuracy") with Ministral 3B/8B/14B
# TinyLLaVA 2.4B and Gemma 4 31B added. Item filters and plot settings follow analyses.qmd.
suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
})
set.seed(1)

OUT <- here("results", "analysis", "accuracy_by_params_new_models")
NEW_MODELS <- c("ministral-3B", "ministral-8B", "ministral-14B", "tinyllava-2.4B",
                "gemma4-31B-it")
TASKS <- c(
  "vocab" = "Vocabulary",
  "egma-math" = "Math",
  "trog" = "Sentence understanding",
  "theory-of-mind" = "Theory of mind",
  "matrix-reasoning" = "Matrix reasoning",
  "mental-rotation" = "Mental rotation"
)
COLOURS <- c(
  "SmolVLM 2" = "#dbaa18",
  "Qwen 3.5" = "#acbf19",
  "TinyLLaVA" = "#19bf4e",
  "InternVL 3.5" = "#19bcbf",
  "Gemma 4" = "#2e65f0",
  "Ministral 3" = "#e8601c",
  "Gemini 2.5 Pro" = "#712ef0",
  "Gemini 3 Flash" = "#a62ef0",
  "GPT 5.3" = "#f02eea"
)

# Ministral is not in the model_info sheet yet; sizes are the nominal ones.
googlesheets4::gs4_deauth()
models <- googlesheets4::read_sheet(
  ss = "1T3DZzlBDuSFQrZwmby-IZ4Oi2s_7JBffQeoM1bwegJc", sheet = "model_info"
) |>
  filter(!str_detect(model, "^ministral"), !str_detect(model_class, "Molmo")) |>
  # The sheet's "gemma4-31B" does not match its results folder, so analyses.qmd drops it.
  mutate(model = ifelse(model == "gemma4-31B", "gemma4-31B-it", model)) |>
  bind_rows(tibble(
    model_class = "Ministral 3",
    model = c("ministral-3B", "ministral-8B", "ministral-14B"),
    model_name = c("Ministral 3 3B", "Ministral 3 8B", "Ministral 3 14B"),
    n_params = c("3B", "8B", "14B")
  )) |>
  mutate(n_params_num = as.numeric(str_sub(n_params, 1, -2)) *
           c(M = 1e6, B = 1e9, T = 1e12)[str_sub(n_params, -1)])

manifest <- read_csv(here("data", "assets", "manifest.csv"), show_col_types = FALSE) |>
  filter(task_id != "sds") |>
  mutate(item_uid = ifelse(between(row_number(), 241, 255),
                           str_c(item_uid, "b"), item_uid)) |>
  distinct(item_uid, chance_level)

read_task <- function(path, model, run_id, task) {
  df <- read_csv(path, show_col_types = FALSE,
                 col_types = cols(.default = col_character()))
  ns <- which(df$item_uid == "ns-num-comp-10")
  if (length(ns)) {
    late <- seq_len(nrow(df)) > ns[1]
    df$item_uid[late] <- str_c(df$item_uid[late], "b")
  }
  df |>
    filter(!str_detect(trial_id, "synthetic"), !str_detect(item_uid, "^ha_")) |>
    left_join(manifest, by = "item_uid", relationship = "many-to-one") |>
    summarise(accuracy = mean(as.logical(is_correct)),
              chance = mean(chance_level, na.rm = TRUE),
              forced = any(str_detect(parse_method, "forced"), na.rm = TRUE)) |>
    mutate(model = model, run_id = run_id, task = task)
}

# v1-1 has the newer runs; v1 has the paper's, for models not yet in v1-1.
runs <- models |>
  mutate(dir = here("results", "v1-1", "v1", model),
         dir = ifelse(dir.exists(dir), dir, here("results", "v1", model))) |>
  select(model, dir) |>
  pmap(\(model, dir) {
    files <- list.files(dir, pattern = "\\.csv$", recursive = TRUE)
    files <- files[dirname(files) != "." &
                     basename(files) %in% str_c(names(TASKS), ".csv") &
                     # gemini_pro/ also holds nested Gemini 3 Flash runs.
                     !str_detect(files, "append_resampling|checkpoint|gemini-3-flash")]
    map(files, \(f) read_task(file.path(dir, f), model, dirname(f),
                              str_remove(basename(f), "\\.csv$"))) |>
      list_rbind()
  }) |>
  list_rbind() |>
  # Published models are scored from generated answers, so drop the forced-choice
  # logit runs (Ministral baselines).
  filter(!forced) |>
  left_join(models, by = "model") |>
  mutate(task = factor(task, names(TASKS)))

stopifnot(!anyNA(runs$accuracy),
          all(NEW_MODELS %in% runs$model),
          all(count(distinct(runs, model, task), model)$n == length(TASKS)))

# Percentile bootstrap over runs, as in ggplot2::mean_cl_boot.
boot_ci <- function(x) {
  quantile(replicate(1000, mean(sample(x, length(x), replace = TRUE))),
           c(.025, .975), names = FALSE)
}
by_model <- runs |>
  group_by(task, model_class, model, model_name, n_params_num) |>
  summarise(n_runs = n(), lower = boot_ci(accuracy)[1], upper = boot_ci(accuracy)[2],
            accuracy = mean(accuracy), .groups = "drop")
write_csv(by_model, str_c(OUT, ".csv"))

p <- ggplot(by_model, aes(log10(n_params_num), accuracy)) +
  geom_smooth(aes(group = "none"), method = "glm", formula = y ~ x,
              method.args = list(family = "quasibinomial"),
              lty = "dashed", se = FALSE, col = "black") +
  geom_hline(aes(yintercept = chance), lty = "dotted", col = "grey54",
             data = summarise(runs, chance = mean(chance), .by = task)) +
  geom_line(aes(col = model_class)) +
  geom_linerange(aes(ymin = lower, ymax = upper, col = model_class)) +
  geom_point(aes(col = model_class), size = 1.3) +
  facet_wrap(~ task, labeller = as_labeller(TASKS)) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_colour_manual(values = COLOURS, limits = names(COLOURS)) +
  labs(x = "Log parameters", y = "Accuracy", col = "Model class") +
  theme_bw() +
  theme(panel.grid = element_blank())

ggsave(str_c(OUT, ".png"), p, width = 7.8, height = 4, units = "in", dpi = 300)
ggsave(str_c(OUT, ".pdf"), p, width = 7.8, height = 4, units = "in")

by_model |>
  mutate(accuracy = round(accuracy, 3)) |>
  select(model, n_runs, task, accuracy) |>
  pivot_wider(names_from = task, values_from = accuracy) |>
  arrange(model) |>
  print(n = Inf, width = Inf)
