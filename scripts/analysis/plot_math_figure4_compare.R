# From repo root: Rscript scripts/analysis/plot_math_figure4_compare.R
# Recalculate the Math panel of preprint Figure 4 (analyses.qmd, "Item parameters")
# and draw it beside the current baseline panel.

suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
  library(googlesheets4)
})
set.seed(1)

OUT <- here("results", "math_new_prompts", "math_figure4_compare")
MOD_CLS_SCALE <- c(
  "SmolVLM 2" = "#dbaa18",
  "Qwen 3.5" = "#acbf19",
  "TinyLLaVA" = "#19bf4e",
  "InternVL 3.5" = "#19bcbf",
  "Gemma 4" = "#2e65f0",
  "Gemini 2.5 Pro" = "#712ef0",
  "Gemini 3 Flash" = "#a62ef0",
  "GPT 5.3" = "#f02eea"
)

clean_uid <- function(item_uid) {
  item_uid <- str_replace(item_uid, "_word_", "__")
  recode(
    item_uid,
    math_fraction_14_24_34 = "math_fraction_14_24",
    math_fraction_13_23_1 = "math_fraction_13_23",
    math_fraction_16_13_12 = "math_fraction_16_13",
    math_fraction_17_314_514 = "math_fraction_17_314",
    math_fraction_512_16_712 = "math_fraction_512_16",
    math_fraction_39_13_23 = "math_fraction_39_13",
    math_fraction_48_18_38 = "math_fraction_48_18",
    math_fraction_710_25_310 = "math_fraction_710_25",
    math_fraction_13_17_421 = "math_fraction_13_17",
    math_fraction_512_16_14 = "math_fraction_512_16s",
    math_fraction_19_110_190 = "math_fraction_19_110",
    math_fraction_178_54_78 = "math_fraction_178_54",
    math_fraction_12_13_16 = "math_fraction_12_13",
    math_fraction_34_716_516 = "math_fraction_34_7_16",
    math_fraction_28_39_712 = "math_fraction_28_39",
    .default = item_uid
  )
}

gs4_deauth()
models <- read_sheet(
  "1T3DZzlBDuSFQrZwmby-IZ4Oi2s_7JBffQeoM1bwegJc",
  sheet = "model_info"
) |>
  mutate(model = ifelse(model == "gemma4-31B", "gemma4-31B-it", model)) |>
  mutate(n_params_num = as.numeric(str_sub(n_params, 1, -2)) *
           c(M = 1e6, B = 1e9, T = 1e12)[str_sub(n_params, -1)])

item_params <- read_csv(
  here("data", "responses", "v1", "irt_models", "egma-math_item_params.csv"),
  show_col_types = FALSE
) |>
  mutate(item_uid = clean_uid(item_uid)) |>
  distinct(item_uid, .keep_all = TRUE)

read_math <- function(path) {
  df <- read_csv(path, show_col_types = FALSE, col_types = cols(.default = col_character()))
  ns <- which(df$item_uid == "ns-num-comp-10")
  if (length(ns)) {
    late <- seq_len(nrow(df)) > ns[1]
    df$item_uid[late] <- str_c(df$item_uid[late], "b")
  }
  df |>
    filter(!str_detect(trial_id, "synthetic"), !str_detect(item_uid, "^ha_")) |>
    mutate(
      item_uid = clean_uid(item_uid),
      is_correct = as.numeric(as.logical(is_correct))
    ) |>
    left_join(item_params, by = "item_uid")
}

collect_runs <- function(root, version) {
  files <- list.files(root, pattern = "^egma-math\\.csv$", recursive = TRUE, full.names = TRUE)
  files <- files[
    !str_detect(files, "-de/|-es/|summary|by-type|checkpoint|gemini-3-flash") &
      str_detect(files, "/[0-9]{4}/egma-math\\.csv$")
  ]
  map(files, function(path) {
    rel <- str_remove(path, paste0("^", root, "/"))
    model <- str_remove(rel, "/.*")
    run_id <- str_extract(rel, "(?<=/)[^/]+(?=/egma-math\\.csv)")
    if (is.na(run_id)) run_id <- "single"
    read_math(path) |>
      mutate(model = model, run_id = run_id, version = version, filepath = rel)
  }) |>
    list_rbind()
}

score_runs <- function(df) {
  df |>
    left_join(models, by = "model") |>
    filter(
      !is.na(model_name),
      !str_detect(model_class, "Molmo"),
      model_name != "TinyLLaVA 2.4B"
    ) |>
    group_by(version, model, model_class, model_name, n_params_num, run_id) |>
    summarise(
      item_cor = cor(is_correct, difficulty, use = "pairwise.complete.obs"),
      n_items = sum(!is.na(difficulty) & !is.na(is_correct)),
      matched_acc = mean(is_correct[!is.na(difficulty)], na.rm = TRUE),
      .groups = "drop"
    )
}

boot_ci <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 2) return(c(lower = NA_real_, upper = NA_real_))
  qs <- quantile(replicate(1000, mean(sample(x, length(x), replace = TRUE))),
                 c(.025, .975), names = FALSE)
  c(lower = qs[[1]], upper = qs[[2]])
}

current <- collect_runs(here("results", "v1"), "Current") |>
  score_runs()
# The new Gemini 3 Flash run is stored as gemini3_flash; the sheet uses
# gemini_3_flash_preview. gemini_pro is Gemini 2.5 Pro on the sheet, but the
# new gemini_pro run served Gemini 3 Flash, so it is left off this panel.
new_raw <- collect_runs(here("results", "v1_math_fix"), "Math prompt fixes") |>
  mutate(model = ifelse(model == "gemini3_flash", "gemini_3_flash_preview", model)) |>
  filter(model != "gemini_pro")
new <- score_runs(new_raw)

runs <- bind_rows(current, new)
summary <- runs |>
  group_by(version, model, model_class, model_name, n_params_num) |>
  summarise(
    n_runs = n(),
    cor = mean(item_cor, na.rm = TRUE),
    lower = boot_ci(item_cor)[["lower"]],
    upper = boot_ci(item_cor)[["upper"]],
    n_items = mean(n_items),
    matched_acc = mean(matched_acc, na.rm = TRUE),
    .groups = "drop"
  )

write_csv(summary, paste0(OUT, ".csv"))

p <- ggplot(summary, aes(x = log10(n_params_num), y = cor)) +
  geom_hline(yintercept = 0, lty = "dotted", col = "grey54") +
  geom_smooth(aes(group = "none"), method = "lm", formula = y ~ x,
              data = filter(summary, is.finite(cor)),
              lty = "dashed", se = FALSE, col = "black") +
  geom_line(aes(col = model_class)) +
  geom_linerange(aes(ymin = lower, ymax = upper, col = model_class),
                 data = filter(summary, is.finite(lower))) +
  geom_point(aes(col = model_class), size = 1.8) +
  facet_wrap(~ version) +
  scale_colour_manual(values = MOD_CLS_SCALE,
                      limits = intersect(names(MOD_CLS_SCALE), summary$model_class)) +
  labs(title = "Math",
       x = "Log parameters",
       y = "Accuracy-item easiness correlation",
       col = "Model class") +
  theme_bw() +
  theme(panel.grid = element_blank())

ggsave(paste0(OUT, ".png"), p, width = 9.2, height = 4.2, units = "in", dpi = 160)
ggsave(paste0(OUT, ".pdf"), p, width = 9.2, height = 4.2, units = "in")

print(summary |>
        select(version, model_name, n_runs, n_items, matched_acc, cor, lower, upper) |>
        arrange(version, model_name),
      n = Inf)
