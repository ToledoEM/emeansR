# emeansR 0.2.0

- 0.1.0 submitted to CRAN on 2026-11-11.
- The development version needs rustc 1.100 or later. CRAN's build machines
  run older compilers (1.91 to 1.99 on most flavours, as of 2026-12-10), so
  this version is distributed only through GitHub until CRAN's toolchains
  catch up. The CRAN release, 0.1.0, still builds with rustc 1.71.
- New argument `gemm` in `emeans()`, `predict()` and `emeans_stream()`
  (option `emeansR.gemm`). `gemm = "fast"` computes distances with Apple's
  Accelerate on macOS and the `gemm` crate elsewhere: on 70,000 MNIST
  digits with 1,000 clusters and one thread on an Apple M2, a fit takes
  1.7 s in single precision (7.8 s before) and 3.2 s in double (14.9 s).
  Results can differ between machines in near ties, so the default,
  `"builtin"`, keeps the current kernel, which gives the same output on
  every CPU.
- `emeans()` reuses its training copy of the data for the final
  assignment, and copies R matrices to row-major order in cache-sized
  tiles. Results are unchanged.
- In single precision the nearest-centroid search compares scores in
  float32. This is faster, but rows whose two nearest centroids are almost
  equally far can get a different label than before.
- Windows builds link `-lsynchronization`, which the Rust 1.100 standard
  library needs (`WaitOnAddress`, `WakeByAddressSingle`). CI runs rustc
  1.100.0 in place of the earlier 1.92.0 pin.

# emeansR 0.1.0

First release.

- `emeans()` fits e-means (Bessa et al., 2026, arXiv:2611.09501): mini-batch
  k-means with exponential moving average centroid updates. The batch size
  and initial step come from the scaling laws of the reference library,
  `faiss/contrib/e_means`, and match it exactly for the same data size,
  number of clusters, dimension and epoch budget.
- The result also inherits from `kmeans`, so `cluster`, `centers`, `size`,
  `withinss` and `tot.withinss` work as usual. `predict()` labels new rows.
- `emeans_stream()` and its companions train on data supplied in chunks,
  for data that do not fit in memory.
- `spherical = TRUE` clusters unit vectors by cosine similarity;
  `precision = "single"` computes distances in single precision;
  `max_points_per_centroid` trains on a random subset.
- `emeans_recipe()` shows the batch size and step the scaling laws choose.
- The compute core is written in Rust and runs on several threads. All Rust
  dependencies are bundled, so installation needs no network access. Needs
  rustc 1.71 or later.
- The pkgdown site has two articles: a port of the authors' CPU demo, and a
  benchmark against `kmeans()`, `hclust()` and `Mclust()`.
