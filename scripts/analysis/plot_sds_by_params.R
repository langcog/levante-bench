# From repo root: Rscript scripts/analysis/plot_sds_by_params.R
# Same-different pair matching against model size, laid out like preprint Figure 2
# (analyses.qmd, "Accuracy"). Run `python scripts/analysis/sds_pairs.py compare` first.
suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
})
set.seed(1)

OUT <- here("results", "analysis", "sds_by_params")
PANELS <- c(first = "First pair", later = "Later pairs")
# Figure 2 colours, plus Ministral (as in plot_accuracy_by_params.R) and Gemini 3.5 Flash Lite.
COLOURS <- c(
  "Human" = "#fa2828",
  "Qwen 3.5" = "#acbf19",
  "TinyLLaVA" = "#19bf4e",
  "InternVL 3.5" = "#19bcbf",
  "Gemma 4" = "#2e65f0",
  "Ministral 3" = "#e8601c",
  "Gemini 3.5 Flash Lite" = "#a62ef0",
  "Gemini 4 Neon" = "#712ef0"
)

# Ministral is not in the model_info sheet yet; sizes are the nominal ones.
googlesheets4::gs4_deauth()
sizes <- googlesheets4::read_sheet(
  ss = "1T3DZzlBDuSFQrZwmby-IZ4Oi2s_7JBffQeoM1bwegJc", sheet = "model_info"
) |>
  filter(!str_detect(model, "^ministral")) |>
  select(model, model_class, n_params) |>
  bind_rows(tibble(model = c("ministral-3B", "ministral-8B"),
                   model_class = "Ministral 3", n_params = c("3B", "8B")),
            # Our estimate, not a published size.
            tibble(model = "gemini4_neon-high", model_class = "Gemini 4 Neon",
                   n_params = str_c(yaml::read_yaml(here("configs", "models", "gemini4_neon.yaml"))$params_b, "B"))) |>
  mutate(n_params_num = as.numeric(str_sub(n_params, 1, -2)) *
           c(M = 1e6, B = 1e9, T = 1e12)[str_sub(n_params, -1)])

# One score per board and panel, so every board counts the same.
boards <- read_csv(here("results", "analysis", "sds_pairs_boards.csv"), show_col_types = FALSE) |>
  filter(!str_detect(who, "-(clear|norepeat|notidentical|think|max)")) |>
  mutate(model = str_remove(who, "-distinct$"), distinct = str_detect(who, "-distinct$")) |>
  # Where a model has both, keep the run that cannot name one card twice.
  filter(distinct == any(distinct), .by = model) |>
  summarise(right = mean(right), .by = c(model, board, step)) |>
  mutate(panel = factor(ifelse(step == 1, "first", "later"), names(PANELS))) |>
  summarise(right = mean(right), .by = c(model, panel, board))

# Each model has one run, so the interval resamples boards, not runs as in Figure 2.
boot_ci <- function(x) {
  quantile(replicate(1000, mean(sample(x, length(x), replace = TRUE))),
           c(.025, .975), names = FALSE)
}
scores <- boards |>
  summarise(n_boards = n(), lower = boot_ci(right)[1], upper = boot_ci(right)[2],
            accuracy = mean(right), .by = c(model, panel)) |>
  left_join(sizes, by = "model")
write_csv(scores, str_c(OUT, ".csv"))

by_model <- filter(scores, !is.na(n_params_num))
# No size to plot against: children, and Gemini 3.5 Flash Lite, whose size is not published.
levels <- scores |>
  mutate(model_class = c("children" = "Human",
                         "gemini35_flash_lite-flash-lite" = "Gemini 3.5 Flash Lite")[model]) |>
  filter(!is.na(model_class))
stopifnot(setequal(scores$model, c(by_model$model, levels$model, "random")))

p <- ggplot(by_model, aes(log10(n_params_num), accuracy)) +
  geom_smooth(aes(group = "none"), method = "glm", formula = y ~ x,
              method.args = list(family = "quasibinomial"),
              lty = "dashed", se = FALSE, col = "black") +
  geom_hline(aes(yintercept = accuracy), lty = "dotted", col = "grey54",
             data = filter(scores, model == "random")) +
  geom_hline(aes(yintercept = accuracy, col = model_class), data = levels) +
  geom_line(aes(col = model_class)) +
  geom_linerange(aes(ymin = lower, ymax = upper, col = model_class)) +
  geom_point(aes(col = model_class), size = 1.3) +
  facet_wrap(~ panel, labeller = as_labeller(PANELS)) +
  # Figure 2's panel shape and x-axis range, a little wider on the right for Gemini 4 Neon.
  coord_cartesian(xlim = c(8.4, 12.55), ylim = c(0, 1)) +
  scale_colour_manual(values = COLOURS, limits = names(COLOURS)) +
  labs(x = "Log parameters", y = "Accuracy", col = "Model class") +
  theme_bw() +
  theme(panel.grid = element_blank(), aspect.ratio = 187 / 202)

ggsave(str_c(OUT, ".png"), p, width = 7, height = 3, units = "in", dpi = 300)
ggsave(str_c(OUT, ".pdf"), p, width = 7, height = 3, units = "in")

scores |>
  mutate(across(c(accuracy, lower, upper), \(x) round(x, 3))) |>
  select(model, panel, n_boards, accuracy, lower, upper, n_params) |>
  arrange(panel, accuracy) |>
  print(n = Inf, width = Inf)
