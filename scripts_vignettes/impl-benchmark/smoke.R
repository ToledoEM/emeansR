# Smoke test: k = 10 on 1,000 random rows in the active pixi environment.
env <- Sys.getenv("PIXI_ENVIRONMENT_NAME")
set.seed(1)
x <- matrix(runif(1000 * 784), 1000)
t0 <- proc.time()[["elapsed"]]
fit <- switch(env,
  emeansr = emeansR::emeans(x, 10, nepochs = 5, seed = 1L, n_threads = 1),
  cran = emeans::emeans(x, centers = 10, epochs = 5, nstart = 1, threads = 1),
  coatless = emeans::emeans(x, 10, nepochs = 5, threads = 1),
  stop("unknown environment ", env)
)
pkg <- if (env == "emeansr") "emeansR" else "emeans"
cat(sprintf("%s %s: %.2f s, %d clusters, tot.withinss %.1f, names: %s\n", env,
            utils::packageVersion(pkg), proc.time()[["elapsed"]] - t0, length(unique(fit$cluster)),
            fit$tot.withinss, paste(names(fit), collapse = " ")))
