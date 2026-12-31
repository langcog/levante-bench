# From repo root: Rscript scripts/analysis/plot_sds_by_params.R
# Same-different pair matching against model size, laid out like preprint Figure 2
# (analyses.qmd, "Accuracy"). Run `python scripts/analysis/sds_pairs.py compare` first.
# The same compare command also writes sds_pairs_chat_boards.csv for the Gemma chat runs.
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
# Gemini sizes are our estimates, for plotting only.
googlesheets4::gs4_deauth()
sizes <- googlesheets4::read_sheet(
  ss = "1T3DZzlBDuSFQrZwmby-IZ4Oi2s_7JBffQeoM1bwegJc", sheet = "model_info"
) |>
  filter(!str_detect(model, "^ministral")) |>
  select(model, model_class, n_params) |>
  bind_rows(tibble(model = c("ministral-3B", "ministral-8B", "ministral-14B"),
                   model_class = "Ministral 3", n_params = c("3B", "8B", "14B")),
            # The sheet lists this size as gemma4-31B.
            tibble(model = "gemma4-31B-it", model_class = "Gemma 4", n_params = "31B"),
            tibble(model = c("gemini4_neon-high", "gemini35_flash_lite-flash-lite"),
                   model_class = c("Gemini 4 Neon", "Gemini 3.5 Flash Lite"),
                   n_params = str_c(c(
                     yaml::read_yaml(here("configs", "models", "gemini4_neon.yaml"))$params_b,
                     yaml::read_yaml(here("configs", "models", "gemini35_flash_lite.yaml"))$params_b
                   ), "B"))) |>
  mutate(n_params_num = as.numeric(str_sub(n_params, 1, -2)) *
           c(M = 1e6, B = 1e9, T = 1e12)[str_sub(n_params, -1)])

# Chat runs are full 30-board files kept under a _test name, so compare skips them.
# sds_pairs_chat_boards.csv is scored with the same right/repeat rule.
# Game-prompt runs are the chat overlay on this figure.
chat_boards <- read_csv(here("results", "analysis", "sds_pairs_chat_boards.csv"),
                        show_col_types = FALSE)

# One score per board and panel, so every board counts the same.
boards <- bind_rows(
  read_csv(here("results", "analysis", "sds_pairs_boards.csv"), show_col_types = FALSE),
  chat_boards
) |>
  filter(!str_detect(who, "-(clear|norepeat|notidentical|think|max|someway)")) |>
  filter(!str_detect(who, "chat") | str_detect(who, "game-(distinct-)?chat-norestate")) |>
  mutate(
    prompt = case_when(
      str_detect(who, "game-(distinct-)?chat-norestate") ~ "Game prompt, cards not shown again",
      str_detect(who, "chat-norestate") ~ "Chat, cards not shown again",
      str_detect(who, "-chat$") ~ "Chat, cards shown again",
      TRUE ~ "Standard"
    ),
    model = case_when(
      str_detect(who, "-game-(distinct-)?chat-norestate$") ~ str_c(str_remove(who, "-game-(distinct-)?chat-norestate$"), "-chat-norestate"),
      str_detect(who, "-distinct-chat-norestate$") ~ str_c(str_remove(who, "-distinct-chat-norestate$"), "-chat-norestate"),
      str_detect(who, "-chat-norestate$") ~ who,
      str_detect(who, "-distinct-chat$") ~ str_c(str_remove(who, "-distinct-chat$"), "-chat"),
      str_detect(who, "-chat$") ~ who,
      TRUE ~ str_remove(who, "-distinct$")
    ),
    distinct = str_detect(who, "-distinct")
  ) |>
  # Where a model has both, keep the run that cannot name one card twice.
  filter(distinct == any(distinct), .by = c(model, prompt)) |>
  summarise(right = mean(right), .by = c(model, prompt, board, step)) |>
  mutate(panel = factor(ifelse(step == 1, "first", "later"), names(PANELS))) |>
  summarise(right = mean(right), .by = c(model, prompt, panel, board))

# Each model has one run, so the interval resamples boards, not runs as in Figure 2.
boot_ci <- function(x) {
  quantile(replicate(1000, mean(sample(x, length(x), replace = TRUE))),
           c(.025, .975), names = FALSE)
}
scores <- boards |>
  summarise(n_boards = n(), lower = boot_ci(right)[1], upper = boot_ci(right)[2],
            accuracy = mean(right), .by = c(model, prompt, panel)) |>
  mutate(base = str_remove(model, "-chat(-norestate)?$")) |>
  left_join(sizes, by = c(base = "model")) |>
  select(-base)
write_csv(scores, str_c(OUT, ".csv"))

standard <- filter(scores, prompt == "Standard")
by_model <- filter(standard, !is.na(n_params_num))
chat <- filter(scores, prompt != "Standard", !is.na(n_params_num))
# No size to plot against: children.
levels <- scores |>
  filter(prompt == "Standard") |>
  mutate(model_class = c("children" = "Human")[model]) |>
  filter(!is.na(model_class))
stopifnot(setequal(standard$model, c(by_model$model, levels$model, "random")))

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
  geom_linerange(aes(ymin = lower, ymax = upper, col = model_class, shape = prompt),
                 data = chat, show.legend = FALSE) +
  geom_point(aes(col = model_class, shape = prompt), data = chat, size = 1.8) +
  facet_wrap(~ panel, labeller = as_labeller(PANELS)) +
  # Figure 2's panel shape and x-axis range, a little wider on the right for Gemini 4 Neon.
  coord_cartesian(xlim = c(8.4, 12.55), ylim = c(0, 1)) +
  scale_colour_manual(values = COLOURS, limits = names(COLOURS)) +
  scale_shape_manual(values = c("Game prompt, cards not shown again" = 17, "Chat, cards shown again" = 1, "Chat, cards not shown again" = 17)) +
  labs(x = "Log parameters", y = "Accuracy", col = "Model class", shape = "Prompt") +
  theme_bw() +
  theme(panel.grid = element_blank(), aspect.ratio = 187 / 202)

ggsave(str_c(OUT, ".png"), p, width = 7, height = 3, units = "in", dpi = 300)
ggsave(str_c(OUT, ".pdf"), p, width = 7, height = 3, units = "in")

scores |>
  mutate(across(c(accuracy, lower, upper), \(x) round(x, 3))) |>
  select(model, prompt, panel, n_boards, accuracy, lower, upper, n_params) |>
  arrange(panel, accuracy) |>
  print(n = Inf, width = Inf)
