# Export MNIST (from the existing MNIST benchmark) as row-major binaries that R and Python both read.
# Usage (from scripts_vignettes/impl-benchmark, after ../mnist-benchmark/prepare.R): Rscript prepare.R
# Writes data/n<n>_f64.bin, data/n<n>_f32.bin, data/labels_n<n>.rds for n = 1000 (smoke) and 70000.
src <- "../mnist-benchmark/out/data"
mnist <- readRDS(file.path(src, "mnist.rds"))
subsets <- readRDS(file.path(src, "subsets.rds"))
dir.create("data", showWarnings = FALSE)
for (n in c(1000, 70000)) {
  idx <- if (n == nrow(mnist$x)) seq_len(n) else subsets[[as.character(n)]]
  x <- mnist$x[idx, , drop = FALSE]
  stopifnot(nrow(x) == n, ncol(x) == 784, !anyNA(x))
  v <- as.vector(t(x))  # row-major
  writeBin(v, sprintf("data/n%d_f64.bin", n), size = 8)
  writeBin(v, sprintf("data/n%d_f32.bin", n), size = 4)
  saveRDS(as.integer(mnist$label[idx]), sprintf("data/labels_n%d.rds", n))
  saveRDS(idx, sprintf("data/rows_n%d.rds", n))
}
message("done: ", paste(list.files("data"), collapse = " "))
