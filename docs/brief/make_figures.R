# Build the brief's figures: an architecture diagram, print-sized result charts redrawn from
# docs/results/metrics.json, and copies of the two figures that need per-engine arrays.
# Run from the repository root:  Rscript docs/brief/make_figures.R

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
HERE <- if (length(script)) dirname(normalizePath(script)) else getwd()
source(file.path(HERE, "theme_brief.R"))
FIG <- file.path(HERE, "figures")
RES <- file.path(dirname(HERE), "results")
dir.create(FIG, showWarnings = FALSE)

# ---- Pipeline (canvas units are inches) -----------------------------------------
architecture <- function() {
  nodes <- data.frame(
    id = c("data", "prep", "models", "conf", "eval", "maint"),
    x  = c(0.67, 2.09, 3.51, 4.93, 2.34, 4.47),
    y  = c(1.935, 1.935, 1.935, 1.935, 0.44, 0.44),
    w  = c(1.22, 1.22, 1.22, 1.22, 1.72, 2.14),
    h  = c(0.97, 0.97, 0.97, 0.97, 0.82, 0.82),
    label = "",
    kind = c("plain", "plain", "main", "accent", "plain", "accent")
  )
  title <- c("C-MAPSS data", "Preprocess", "Models", "Conformal", "Evaluate (official test sets)",
             "Maintenance decision")
  body <- c("FD001-FD004\nrun-to-failure train\ntruncated test + RUL\nRUL capped at 125",
            "engine-level split\n75% fit / 25% calibrate\n(15% of fit engines\nfor early stopping)\nper-condition z-score",
            "LightGBM, XGBoost\n(window features)\n1D-CNN, LSTM\n(3 training seeds)\nWeibull AFT survival",
            "split conformal\nCQR on LightGBM\nquantiles (5%, 95%)\ntarget: 90% coverage",
            "RMSE + bootstrap CI, NASA score\ncoverage and width per subset\none prediction per test engine",
            "schedule at predicted RUL - margin\nfailure = 10x planned visit\nmargin tuned on calibration engines\nvs. conformal lower bound")
  txt <- data.frame(x = nodes$x, ytop = nodes$y + nodes$h / 2, title = title, body = body)
  seg <- function(x, y, xend, yend) data.frame(x = x, y = y, xend = xend, yend = yend)
  # Point predictions feed both evaluation and the margin policy, and conformal intervals feed
  # both coverage/width evaluation and the lower-bound policies (pipeline._evaluate_seed).
  arrows <- rbind(seg(1.28, 1.935, 1.48, 1.935), seg(2.70, 1.935, 2.90, 1.935),
                  seg(4.12, 1.935, 4.32, 1.935),
                  seg(3.05, 1.45, 3.05, 0.85), seg(3.75, 1.45, 3.75, 0.85),
                  seg(4.55, 1.45, 3.15, 0.85), seg(5.20, 1.45, 5.20, 0.85))
  p <- diagram_brief(nodes, xlim = c(0, 5.6), ylim = c(0, 2.44)) +
    geom_text(data = txt, aes(x = x, y = ytop - 0.07, label = title), family = BRIEF_FONT,
              fontface = "bold", colour = BRIEF_INK, size = 2.85, vjust = 1) +
    geom_text(data = txt, aes(x = x, y = ytop - 0.23, label = body), family = BRIEF_FONT,
              colour = "#444444", size = 2.45, vjust = 1, lineheight = 0.98) +
    geom_segment(data = arrows, aes(x = x, y = y, xend = xend, yend = yend),
                 colour = "#555555", linewidth = 0.45,
                 arrow = arrow(length = unit(0.11, "cm"), type = "closed"))
  save_brief(p, file.path(FIG, "architecture.png"), width = 5.6, height = 2.52)
}

# ---- Coverage and width of each interval method ----------------------------------
coverage_width <- function(payload) {
  subs <- names(payload$subsets)
  methods <- c("QR-LightGBM (uncalibrated)", "CQR-LightGBM", "SC-LightGBM", "SC-LSTM")
  labels <- c("Raw quantiles", "CQR, LightGBM", "SC, LightGBM", "SC, LSTM")
  cols <- setNames(c(BRIEF_BASE, BRIEF_PAL[["navy"]], BRIEF_PAL[["teal"]], BRIEF_PAL[["ochre"]]), labels)
  panels <- c("Empirical coverage", "Mean width (cycles)")
  bw <- 0.8 / length(methods)
  df <- do.call(rbind, lapply(seq_along(methods), function(i) do.call(rbind, lapply(seq_along(subs),
    function(j) {
      iv <- payload$subsets[[subs[j]]]$intervals[[methods[i]]]
      xc <- j + (i - 1) * bw - 0.4 + bw / 2
      data.frame(method = labels[i], xmin = xc - bw / 2, xmax = xc + bw / 2,
                 panel = panels, ymin = c(0.5, 0), ymax = c(iv$coverage_mean, iv$width_mean))
    }))))
  df$method <- factor(df$method, levels = labels)
  df$panel <- factor(df$panel, levels = panels)
  target <- data.frame(panel = factor(panels[1], levels = panels), y = 1 - payload$config$alpha)
  lims <- data.frame(panel = factor(panels, levels = panels), x = 1, y = c(1.0, 0))
  p <- ggplot(df) +
    geom_rect(aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = method)) +
    geom_hline(data = target, aes(yintercept = y), colour = BRIEF_INK, linewidth = 0.4,
               linetype = "dashed") +
    geom_blank(data = lims, aes(x = x, y = y)) +
    facet_wrap(~panel, scales = "free_y") +
    scale_fill_manual(values = cols) +
    scale_x_continuous(breaks = seq_along(subs), labels = subs) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.03))) +
    labs(x = NULL, y = NULL) +
    theme_brief(base_size = 9) +
    theme(legend.key.size = unit(0.65, "lines"), legend.text = element_text(size = 7.6))
  save_brief(p, file.path(FIG, "coverage_width.png"), width = 5.1, height = 2.05)
}

# ---- RMSE by model (kept in the figures folder, not cited in the brief) ---------
rmse_by_model <- function(payload) {
  subs <- names(payload$subsets)
  models <- names(payload$subsets[[1]]$models)
  df <- do.call(rbind, lapply(subs, function(s) do.call(rbind, lapply(models, function(m) {
    r <- payload$subsets[[s]]$models[[m]]
    data.frame(subset = s, model = m, mean = r$rmse_mean, sd = r$rmse_sd)
  }))))
  df$model <- factor(df$model, levels = models)
  dodge <- position_dodge(width = 0.82)
  p <- ggplot(df, aes(subset, mean, fill = model)) +
    geom_col(position = dodge, width = 0.78) +
    geom_errorbar(aes(ymin = mean - sd, ymax = mean + sd), position = dodge, width = 0.25,
                  linewidth = 0.35, colour = "#444444") +
    scale_fill_manual(values = unname(BRIEF_PAL[c("navy", "teal", "ochre", "plum", "slate")])) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
    labs(x = NULL, y = "Test RMSE (cycles), mean and SD") +
    theme_brief(base_size = 9) +
    guides(fill = guide_legend(nrow = 1))
  save_brief(p, file.path(FIG, "rmse_by_model.png"), width = 6.3, height = 2.6)
}

architecture()
metrics <- fromJSON(file.path(RES, "metrics.json"), simplifyVector = FALSE)
coverage_width(metrics)
rmse_by_model(metrics)
# These two need per-engine arrays that metrics.json does not store, so they are copied from
# the run's own output.
for (name in c("intervals_FD001.png", "cost_vs_margin.png"))
  file.copy(file.path(RES, name), file.path(FIG, name), overwrite = TRUE)
