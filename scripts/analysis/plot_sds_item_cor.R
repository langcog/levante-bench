# From repo root: Rscript scripts/analysis/plot_sds_item_cor.R
# Figure 4 analog for SDS pair matching: correlation between model accuracy
# and children's item easiness. SDS has no IRT difficulty, so easiness is the
# proportion of children who got that board and step right.
# Uses the game-prompt chat runs that do not show the cards again.
suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
})
set.seed(1)

OUT <- here("results", "analysis", "sds_item_cor")
COLOURS <- c(
  "Qwen 3.5" = "#acbf19",
  "TinyLLaVA" = "#19bf4e",
  "InternVL 3.5" = "#19bcbf",
  "Gemma 4" = "#2e65f0",
  "Ministral 3" = "#e8601c",
  "Gemini 3.5 Flash Lite" = "#a62ef0",
  "Gemini 4 Neon" = "#712ef0"
)

scores <- read_csv(here("results", "analysis", "sds_by_params.csv"), show_col_types = FALSE)
meta <- scores |>
  filter(prompt == "Game prompt, cards not shown again") |>
  distinct(model, model_class, n_params, n_params_num)

boards <- bind_rows(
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
  summarise(right = mean(right), .by = c(model, prompt, board, step))

easiness <- boards |>
  filter(model == "children") |>
  transmute(board, step, easiness = right)

items <- boards |>
  filter(prompt == "Game prompt, cards not shown again") |>
  inner_join(easiness, by = c("board", "step")) |>
  inner_join(meta, by = "model")

item_cor <- function(d) {
  if (sd(d$right) == 0 || sd(d$easiness) == 0) return(NA_real_)
  cor(d$right, d$easiness)
}
# Resample boards, keeping every step of a drawn board.
boot_ci <- function(d) {
  split_board <- split(d, d$board)
  boards <- names(split_board)
  cors <- replicate(1000, {
    picked <- sample(boards, length(boards), replace = TRUE)
    item_cor(bind_rows(split_board[picked]))
  })
  quantile(cors, c(.025, .975), na.rm = TRUE, names = FALSE)
}

cors <- items |>
  group_by(model, model_class, n_params, n_params_num) |>
  group_modify(\(d, key) {
    tibble(
      n_items = nrow(d),
      cor = item_cor(d),
      lower = boot_ci(d)[1],
      upper = boot_ci(d)[2]
    )
  }) |>
  ungroup()
write_csv(cors, str_c(OUT, ".csv"))

p <- ggplot(cors, aes(log10(n_params_num), cor)) +
  geom_hline(yintercept = 0, lty = "dotted", col = "grey54") +
  geom_smooth(method = "lm", formula = y ~ x, lty = "dashed", se = FALSE, col = "black") +
  geom_line(aes(col = model_class)) +
  geom_linerange(aes(ymin = lower, ymax = upper, col = model_class)) +
  geom_point(aes(col = model_class), size = 1.6) +
  coord_cartesian(xlim = c(8.4, 12.55)) +
  scale_colour_manual(values = COLOURS, limits = names(COLOURS)) +
  labs(x = "Log parameters", y = "Accuracy-item easiness correlation", col = "Model class") +
  theme_bw() +
  theme(panel.grid = element_blank())

ggsave(str_c(OUT, ".png"), p, width = 7, height = 3.2, units = "in", dpi = 300)
ggsave(str_c(OUT, ".pdf"), p, width = 7, height = 3.2, units = "in")

cors |>
  mutate(across(c(cor, lower, upper), \(x) round(x, 3))) |>
  arrange(cor) |>
  print(n = Inf, width = Inf)
