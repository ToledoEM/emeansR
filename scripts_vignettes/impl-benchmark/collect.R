# Compute every statistic from the saved labels and centroids, the same way for every implementation.
# Usage (from scripts_vignettes/impl-benchmark): pixi run -e collect Rscript collect.R [--smoke] [--out <dir>]
# Writes <out>/runs.csv, agreement.csv, precision.csv, recipe.csv, pointdist_k<k>_s1.rds.
argv <- commandArgs(TRUE)
smoke <- "--smoke" %in% argv
out <- if ("--out" %in% argv) argv[which(argv == "--out") + 1] else if (smoke) "out-smoke" else "out"
raw <- read.csv(file.path(out, "runs_raw.csv"))
raw <- raw[!duplicated(raw$run_id, fromLast = TRUE), ]
ok <- raw[raw$status == "ok", ]
n <- ok$n[1]
d <- 784L
x <- matrix(readBin(sprintf("data/n%d_f64.bin", n), "double", n * d, size = 8), n, d, byrow = TRUE)
truth <- readRDS(sprintf("data/labels_n%d.rds", n))
x2 <- rowSums(x^2)

read_labels <- function(id) readBin(file.path(out, "labels", paste0(id, ".bin")), "integer", n, size = 4)
read_centers <- function(id, k) {
  v <- readBin(file.path(out, "centers", paste0(id, ".bin")), "double", k * d, size = 8)
  matrix(v, length(v) / d, d, byrow = TRUE)
}
# Squared distance of each row to a given centroid matrix row, by direct differences (no expansion)
point_dist <- function(cent, cl) {
  r <- x - cent[cl, , drop = FALSE]
  rowSums(r^2)
}
label_means <- function(cl) {
  s <- rowsum(x, cl)
  s / tabulate(cl)[as.integer(rownames(s))]
}

# Per-run statistics
fits <- list()
rows <- lapply(seq_len(nrow(ok)), function(i) {
  r <- ok[i, ]
  meta <- jsonlite::read_json(file.path(out, "meta", paste0(r$run_id, ".json")), simplifyVector = TRUE)
  cl <- read_labels(r$run_id)
  cent <- read_centers(r$run_id, r$k)
  own <- point_dist(cent, cl)
  m <- label_means(cl)
  lm <- point_dist(m[as.character(seq_len(max(cl))), , drop = FALSE], cl)
  sizes <- tabulate(cl, nbins = r$k)
  tab <- table(cl, truth)
  fits[[r$run_id]] <<- list(cl = cl, cent = cent, own = own)
  data.frame(
    r[, c("run_id", "variant", "impl", "precision", "n", "k", "seed")],
    package = meta$package, version = meta$version, language = meta$language,
    fit_s = meta$fit_s, assign_s = meta$assign_s, total_s = meta$total_s,
    user_s = meta$user_s, sys_s = meta$sys_s, cpu_util = (meta$user_s + meta$sys_s) / meta$total_s,
    process_wall_s = r$process_wall_s, rss_before_mb = meta$rss_before_mb, max_rss_mb = r$max_rss_mb,
    inertia = mean(lm), objective_own = mean(own), reported_obj = meta$reported_obj,
    ari = aricode::ARI(cl, truth), nmi = aricode::NMI(cl, truth), ami = aricode::AMI(cl, truth),
    purity = sum(apply(tab, 1, max)) / n,
    n_clusters_found = sum(sizes > 0), empty_clusters = sum(sizes == 0),
    min_cluster_size = min(sizes[sizes > 0]), max_cluster_size = max(sizes),
    batch_size = if (is.null(meta$batch_size)) NA else meta$batch_size,
    alpha0 = if (is.null(meta$alpha0)) NA else meta$alpha0,
    total_steps = if (is.null(meta$total_steps)) NA else meta$total_steps,
    status = "ok"
  )
})
runs <- do.call(rbind, rows)
not_ok <- raw[raw$status != "ok", c("run_id", "variant", "impl", "precision", "n", "k", "seed", "status")]
runs_all <- merge(runs, not_ok, all = TRUE)
write.csv(runs_all, file.path(out, "runs.csv"), row.names = FALSE)

# Precision: own-centroid objective recomputed in f64 vs the value each package reports
precision <- transform(runs[, c("run_id", "variant", "k", "seed", "objective_own", "reported_obj", "inertia")],
                       reported_rel = reported_obj / objective_own - 1,
                       own_vs_labelmeans_rel = objective_own / inertia - 1)
write.csv(precision, file.path(out, "precision.csv"), row.names = FALSE)

# Recipe each implementation resolved
write.csv(unique(runs[, c("variant", "n", "k", "batch_size", "alpha0", "total_steps")]),
          file.path(out, "recipe.csv"), row.names = FALSE)

# Pairwise agreement between every two runs with the same k
match_centers <- function(a, b) {
  # One-to-one pairing of the centroids of a and b with the smallest total squared distance
  # (Hungarian algorithm, clue::solve_LSAP); distances of the matched pairs by direct differences.
  dab <- pmax(outer(rowSums(a^2), rowSums(b^2), "+") - 2 * a %*% t(b), 0)
  j <- as.integer(clue::solve_LSAP(dab))
  dist <- sqrt(rowSums((a - b[j, , drop = FALSE])^2))
  list(mean_dist = mean(dist), r = stats::cor(as.vector(a), as.vector(b[j, , drop = FALSE])),
       matched_is_nearest = mean(j == max.col(-dab, ties.method = "first")))
}
agreement <- list()
for (kk in sort(unique(runs$k))) {
  ids <- runs$run_id[runs$k == kk]
  if (length(ids) < 2) next
  for (p in utils::combn(ids, 2, simplify = FALSE)) {
    fa <- fits[[p[1]]]
    fb <- fits[[p[2]]]
    mab <- match_centers(fa$cent, fb$cent)
    agreement[[length(agreement) + 1]] <- data.frame(
      run_a = p[1], run_b = p[2], k = kk,
      variant_a = runs$variant[runs$run_id == p[1]], variant_b = runs$variant[runs$run_id == p[2]],
      seed_a = runs$seed[runs$run_id == p[1]], seed_b = runs$seed[runs$run_id == p[2]],
      ari = aricode::ARI(fa$cl, fb$cl), nmi = aricode::NMI(fa$cl, fb$cl),
      centroid_dist = mab$mean_dist, centroid_r = mab$r, matched_is_nearest = mab$matched_is_nearest,
      pointdist_pearson = stats::cor(fa$own, fb$own),
      pointdist_spearman = stats::cor(fa$own, fb$own, method = "spearman")
    )
  }
}
write.csv(do.call(rbind, agreement), file.path(out, "agreement.csv"), row.names = FALSE)

# Per-point distances of seed-1 runs, for scatter plots in the article
for (kk in sort(unique(runs$k))) {
  ids <- runs$run_id[runs$k == kk & runs$seed == 1]
  pd <- as.data.frame(lapply(stats::setNames(ids, runs$variant[match(ids, runs$run_id)]),
                             function(id) fits[[id]]$own))
  saveRDS(pd, file.path(out, sprintf("pointdist_k%d_s1.rds", kk)))
}
message(sprintf("runs %d ok / %d total; agreement pairs %d", nrow(runs), nrow(raw), length(agreement)))
