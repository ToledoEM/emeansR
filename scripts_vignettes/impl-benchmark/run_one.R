# Fit ONE configuration with an R implementation, in a fresh R process inside its pixi environment.
# Usage: Rscript run_one.R <out_dir> <run_id> <impl> <n> <k> <seed> <precision> [gemm]
#   impl: emeansr | cran | coatless
# Writes <out>/labels/<run_id>.bin (int32, 1-based), <out>/centers/<run_id>.bin (float64, k x d
# row-major) and <out>/meta/<run_id>.json (timings, memory, recipe, reported objective).
args <- commandArgs(TRUE)
out <- args[1]; run_id <- args[2]; impl <- args[3]
n <- as.integer(args[4]); k <- as.integer(args[5]); seed <- as.integer(args[6]); precision <- args[7]
gemm <- if (length(args) >= 8) args[8] else "builtin"  # emeansR only
d <- 784L
nepochs <- 5

x <- matrix(readBin(sprintf("data/n%d_f64.bin", n), "double", n * d, size = 8), n, d, byrow = TRUE)
pkg <- if (impl == "emeansr") "emeansR" else "emeans"
suppressPackageStartupMessages(library(pkg, character.only = TRUE))
invisible(gc())
rss_mb <- function() as.numeric(system(sprintf("ps -o rss= -p %d", Sys.getpid()), intern = TRUE)) / 1024
rss_before_mb <- rss_mb()

t0 <- proc.time()
fit <- switch(impl,
  emeansr = emeansR::emeans(x, k, nepochs = nepochs, seed = seed, n_threads = 1, precision = precision,
                            gemm = gemm),
  cran = { set.seed(seed); emeans::emeans(x, centers = k, epochs = nepochs, nstart = 1, threads = 1) },
  coatless = { set.seed(seed); emeans::emeans(x, k, nepochs = nepochs, threads = 1) },
  stop("unknown impl ", impl)
)
pt <- proc.time() - t0

recipe <- switch(impl,
  emeansr = list(batch_size = fit$recipe$batch_size, alpha0 = fit$recipe$alpha0,
                 total_steps = fit$recipe$total_steps),
  cran = list(batch_size = fit$batch_size, alpha0 = fit$step, total_steps = NA),
  coatless = list(batch_size = fit$recipe$batch_size, alpha0 = fit$recipe$alpha0,
                  total_steps = if (is.null(fit$recipe$total_steps)) NA else fit$recipe$total_steps)
)
for (dd in c("labels", "centers", "meta")) dir.create(file.path(out, dd), showWarnings = FALSE, recursive = TRUE)
writeBin(as.integer(fit$cluster), file.path(out, "labels", paste0(run_id, ".bin")), size = 4)
writeBin(as.vector(t(unname(as.matrix(fit$centers)))), file.path(out, "centers", paste0(run_id, ".bin")), size = 8)
meta <- list(
  run_id = run_id, impl = impl, package = pkg, version = as.character(utils::packageVersion(pkg)),
  language = "R", r = R.version.string, blas = basename(extSoftVersion()[["BLAS"]]),
  n = n, d = d, k = k, seed = seed, precision = precision, gemm = if (impl == "emeansr") gemm else NA, nepochs = nepochs,
  fit_s = pt[["elapsed"]], assign_s = 0, total_s = pt[["elapsed"]],
  user_s = pt[["user.self"]], sys_s = pt[["sys.self"]], rss_before_mb = rss_before_mb,
  reported_obj = fit$tot.withinss / n,
  batch_size = recipe$batch_size, alpha0 = recipe$alpha0, total_steps = recipe$total_steps,
  n_centers = nrow(fit$centers)
)
jsonlite::write_json(meta, file.path(out, "meta", paste0(run_id, ".json")), auto_unbox = TRUE,
                     digits = NA, na = "null")
