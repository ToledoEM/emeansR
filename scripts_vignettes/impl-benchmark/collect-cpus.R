# Combine the runs of two CPUs and measure how the same run differs between them.
# Usage (from scripts_vignettes/impl-benchmark): pixi run -e collect Rscript collect-cpus.R
# Reads out/ (Apple M2) and out-linux/ (Intel i7-7560U, the Docker run), each written by driver.R + collect.R.
# Writes out-cpus/runs_cpu.csv, agreement_cpu.csv, precision_cpu.csv, cpu_pairs.csv, env_cpu.rds.
dirs <- c("Apple M2 (macOS)" = "out", "Intel i7-7560U (Linux)" = "out-linux")
dest <- "out-cpus"
dir.create(dest, showWarnings = FALSE)
d <- 784L
n <- 70000L
x <- matrix(readBin(sprintf("data/n%d_f64.bin", n), "double", n * d, size = 8), n, d, byrow = TRUE)

stack <- function(file) {
  do.call(rbind, lapply(names(dirs), function(cpu) cbind(cpu = cpu, read.csv(file.path(dirs[[cpu]], file)))))
}
runs <- stack("runs.csv")
write.csv(runs, file.path(dest, "runs_cpu.csv"), row.names = FALSE)
write.csv(stack("agreement.csv"), file.path(dest, "agreement_cpu.csv"), row.names = FALSE)
write.csv(stack("precision.csv"), file.path(dest, "precision_cpu.csv"), row.names = FALSE)
saveRDS(lapply(dirs, function(o) readRDS(file.path(o, "env.rds"))), file.path(dest, "env_cpu.rds"))

read_labels <- function(dir, id) readBin(file.path(dir, "labels", paste0(id, ".bin")), "integer", n, size = 4)
read_centers <- function(dir, id, k) {
  v <- readBin(file.path(dir, "centers", paste0(id, ".bin")), "double", k * d, size = 8)
  matrix(v, length(v) / d, d, byrow = TRUE)
}
point_dist <- function(cent, cl) rowSums((x - cent[cl, , drop = FALSE])^2)
match_centers <- function(a, b) {
  # One-to-one pairing with the smallest total squared distance (Hungarian algorithm)
  dab <- pmax(outer(rowSums(a^2), rowSums(b^2), "+") - 2 * a %*% t(b), 0)
  j <- as.integer(clue::solve_LSAP(dab))
  list(mean_dist = mean(sqrt(rowSums((a - b[j, , drop = FALSE])^2))),
       r = stats::cor(as.vector(a), as.vector(b[j, , drop = FALSE])))
}

# The same configuration (variant, k, seed) on the two CPUs
a_cpu <- names(dirs)[1]
b_cpu <- names(dirs)[2]
ra <- runs[runs$cpu == a_cpu & runs$status == "ok", ]
rb <- runs[runs$cpu == b_cpu & runs$status == "ok", ]
pairs <- merge(ra, rb, by = c("run_id", "variant", "k", "seed"), suffixes = c("_a", "_b"))
cpu_pairs <- do.call(rbind, lapply(seq_len(nrow(pairs)), function(i) {
  p <- pairs[i, ]
  la <- read_labels(dirs[[a_cpu]], p$run_id)
  lb <- read_labels(dirs[[b_cpu]], p$run_id)
  ca <- read_centers(dirs[[a_cpu]], p$run_id, p$k)
  cb <- read_centers(dirs[[b_cpu]], p$run_id, p$k)
  m <- match_centers(ca, cb)
  data.frame(
    run_id = p$run_id, variant = p$variant, k = p$k, seed = p$seed, cpu_a = a_cpu, cpu_b = b_cpu,
    time_a = p$total_s_a, time_b = p$total_s_b, time_ratio = p$total_s_b / p$total_s_a,
    inertia_a = p$inertia_a, inertia_b = p$inertia_b, inertia_diff = p$inertia_b / p$inertia_a - 1,
    identical_labels = identical(la, lb), share_same_label = mean(la == lb),
    ari = aricode::ARI(la, lb), nmi = aricode::NMI(la, lb),
    centroid_dist = m$mean_dist, centroid_r = m$r,
    max_abs_centroid_diff = max(abs(ca - cb)),
    pointdist_pearson = stats::cor(point_dist(ca, la), point_dist(cb, lb))
  )
}))
write.csv(cpu_pairs, file.path(dest, "cpu_pairs.csv"), row.names = FALSE)
message(sprintf("runs %d; cpu pairs %d; identical label vectors %d", nrow(runs), nrow(cpu_pairs),
                sum(cpu_pairs$identical_labels)))
