# From repo root: Rscript scripts/analysis/plot_math_figure2_rerun.R
# Recreate the Math panel of preprint Figure 2 (analyses.qmd, "Accuracy")
# with the math-prompt reruns. Each model has one new run, so there is no
# bootstrap interval across runs.

suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
})

OUT <- here("results", "math_new_prompts", "math_figure2")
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

# Paper sizes from the model_info sheet. gemini_pro is plotted as Gemini 3 Flash
# because the current config serves gemini-3-flash-preview.
SIZES <- tribble(
  ~model, ~model_class, ~model_name, ~n_params,
  "smolvlm2-256M", "SmolVLM 2", "SmolVLM 2 256M", "256M",
  "smolvlm2-500M", "SmolVLM 2", "SmolVLM 2 500M", "500M",
  "smolvlm2-2.2B", "SmolVLM 2", "SmolVLM 2 2.2B", "2.2B",
  "qwen35-0.8B", "Qwen 3.5", "Qwen 3.5 0.8B", "0.8B",
  "qwen35-2B", "Qwen 3.5", "Qwen 3.5 2B", "2B",
  "qwen35-4B", "Qwen 3.5", "Qwen 3.5 4B", "4B",
  "qwen35-9B", "Qwen 3.5", "Qwen 3.5 9B", "9B",
  "qwen35-27B", "Qwen 3.5", "Qwen 3.5 27B", "27B",
  "tinyllava-3.1B", "TinyLLaVA", "TinyLLaVA 3.1B", "3.1B",
  "internvl35-1B", "InternVL 3.5", "InternVL 3.5 1B", "1B",
  "internvl35-2B", "InternVL 3.5", "InternVL 3.5 2B", "2B",
  "internvl35-4B", "InternVL 3.5", "InternVL 3.5 4B", "4B",
  "internvl35-8B", "InternVL 3.5", "InternVL 3.5 8B", "8B",
  "internvl35-14B", "InternVL 3.5", "InternVL 3.5 14B", "14B",
  "internvl35-38B", "InternVL 3.5", "InternVL 3.5 38B", "38B",
  "gemma4-E2B-it", "Gemma 4", "Gemma 4 E2B", "5.1B",
  "gemma4-E4B-it", "Gemma 4", "Gemma 4 E4B", "8B",
  "gemma4-26B-A4B-it", "Gemma 4", "Gemma 4 A4B", "26B",
  "gemma4-31B-it", "Gemma 4", "Gemma 4 31B", "31B",
  "gemini_pro", "Gemini 3 Flash", "Gemini 3 Flash", "1.9T"
) |>
  mutate(n_params_num = as.numeric(str_sub(n_params, 1, -2)) *
           c(M = 1e6, B = 1e9, T = 1e12)[str_sub(n_params, -1)])

manifest <- read_csv(here("data", "assets", "manifest.csv"), show_col_types = FALSE) |>
  filter(task_id != "sds") |>
  mutate(item_uid = ifelse(between(row_number(), 241, 255),
                           str_c(item_uid, "b"), item_uid)) |>
  distinct(item_uid, chance_level)

cmp <- read_csv(here("results", "math_new_prompts", "comparison.csv"),
                show_col_types = FALSE) |>
  filter(language == "en", model %in% SIZES$model) |>
  mutate(accuracy = as.numeric(new_accuracy)) |>
  select(model, accuracy, new_path)

scores <- SIZES |>
  inner_join(cmp, by = "model")

chance_src <- scores$new_path[[1]] |>
  str_replace("summary\\.csv$", "egma-math.csv")
chance <- read_csv(chance_src, show_col_types = FALSE) |>
  filter(!str_detect(trial_id, "synthetic"), !str_detect(item_uid, "^ha_")) |>
  left_join(manifest, by = "item_uid") |>
  summarise(chance = mean(chance_level, na.rm = TRUE)) |>
  pull(chance)

p <- ggplot(scores, aes(x = log10(n_params_num), y = accuracy)) +
  geom_smooth(aes(group = "none"),
              method = "glm", formula = y ~ x,
              method.args = list(family = "binomial"),
              lty = "dashed", se = FALSE, col = "black") +
  geom_hline(yintercept = chance, lty = "dotted", col = "grey54") +
  geom_line(aes(col = model_class)) +
  geom_point(aes(col = model_class), size = 1.8) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_colour_manual(values = MOD_CLS_SCALE,
                      limits = intersect(names(MOD_CLS_SCALE), scores$model_class)) +
  labs(title = "Math",
       x = "Log parameters",
       y = "Accuracy",
       col = "Model class") +
  theme_bw() +
  theme(panel.grid = element_blank())

dir.create(dirname(OUT), recursive = TRUE, showWarnings = FALSE)
ggsave(paste0(OUT, ".png"), p, width = 6.2, height = 4.2, units = "in", dpi = 160)
ggsave(paste0(OUT, ".pdf"), p, width = 6.2, height = 4.2, units = "in")
write_csv(scores |> select(model, model_class, model_name, n_params, n_params_num, accuracy),
          paste0(OUT, ".csv"))
cat("chance", round(chance, 4), "models", nrow(scores), "\n")
print(scores |> arrange(n_params_num) |> select(model_name, accuracy))
