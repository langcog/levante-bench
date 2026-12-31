# From repo root: Rscript scripts/analysis/plot_sds_chat_norestate.R
# Same-different pair matching for the game-prompt chat runs that do not show the cards again.
# Reads results/analysis/sds_by_params.csv from plot_sds_by_params.R.
# The overall panel averages every step on a board, then averages boards.
suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
})
set.seed(1)

OUT <- here("results", "analysis", "sds_chat_norestate")
PANELS <- c(first = "First pair", later = "Later pairs", overall = "Overall")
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

scores <- read_csv(here("results", "analysis", "sds_by_params.csv"), show_col_types = FALSE)
chat_scores <- scores |>
  filter(prompt == "Game prompt, cards not shown again", !is.na(n_params_num))

boot_ci <- function(x) {
  quantile(replicate(1000, mean(sample(x, length(x), replace = TRUE))),
           c(.025, .975), names = FALSE)
}
# Same board files as the Figure 2 script. Chat _test runs are in the chat boards file.
overall_boards <- bind_rows(
  read_csv(here("results", "analysis", "sds_pairs_boards.csv"), show_col_types = FALSE),
  read_csv(here("results", "analysis", "sds_pairs_chat_boards.csv"), show_col_types = FALSE)
) |>
  filter(!str_detect(who, "-(clear|norepeat|notidentical|think|max|someway)")) |>
  filter(who %in% c("children", "random") | str_detect(who, "game-(distinct-)?chat-norestate")) |>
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
  filter(distinct == any(distinct), .by = c(model, prompt)) |>
  summarise(right = mean(right), .by = c(model, prompt, board, step)) |>
  summarise(right = mean(right), .by = c(model, prompt, board))

overall <- overall_boards |>
  summarise(n_boards = n(), lower = boot_ci(right)[1], upper = boot_ci(right)[2],
            accuracy = mean(right), .by = c(model, prompt)) |>
  mutate(panel = factor("overall", names(PANELS))) |>
  left_join(
    scores |> distinct(model, model_class, n_params, n_params_num),
    by = "model"
  )

chat <- bind_rows(
  chat_scores,
  filter(overall, prompt == "Game prompt, cards not shown again", !is.na(n_params_num))
) |>
  mutate(panel = factor(panel, names(PANELS)))
children <- bind_rows(
  filter(scores, model == "children"),
  filter(overall, model == "children")
) |>
  mutate(model_class = "Human", panel = factor(panel, names(PANELS)))
random <- bind_rows(
  filter(scores, model == "random"),
  filter(overall, model == "random")
) |>
  mutate(panel = factor(panel, names(PANELS)))
stopifnot(nrow(chat_scores) > 0, nrow(children) == 3, nrow(random) == 3)

p <- ggplot(chat, aes(log10(n_params_num), accuracy)) +
  geom_smooth(aes(group = "none"), method = "glm", formula = y ~ x,
              method.args = list(family = "quasibinomial"),
              lty = "dashed", se = FALSE, col = "black") +
  geom_hline(aes(yintercept = accuracy), lty = "dotted", col = "grey54", data = random) +
  geom_hline(aes(yintercept = accuracy, col = model_class), data = children) +
  geom_line(aes(col = model_class)) +
  geom_linerange(aes(ymin = lower, ymax = upper, col = model_class)) +
  geom_point(aes(col = model_class), size = 1.6) +
  facet_wrap(~ panel, labeller = as_labeller(PANELS)) +
  coord_cartesian(xlim = c(8.4, 12.55), ylim = c(0, 1)) +
  scale_colour_manual(values = COLOURS, limits = names(COLOURS)) +
  labs(x = "Log parameters", y = "Accuracy", col = "Model class") +
  theme_bw() +
  theme(panel.grid = element_blank(), aspect.ratio = 187 / 202)

ggsave(str_c(OUT, ".png"), p, width = 10, height = 3, units = "in", dpi = 300)
ggsave(str_c(OUT, ".pdf"), p, width = 10, height = 3, units = "in")
write_csv(
  bind_rows(chat, children) |>
    select(model, panel, n_boards, accuracy, lower, upper, n_params),
  str_c(OUT, ".csv")
)

chat |>
  mutate(across(c(accuracy, lower, upper), \(x) round(x, 3))) |>
  select(model, panel, n_boards, accuracy, lower, upper, n_params) |>
  arrange(panel, accuracy) |>
  print(n = Inf, width = Inf)
