# e-means implementations compared on MNIST

e-means (Bessa et al., 2026) was released as Python code in faiss, under
`contrib/e_means`, and several ports have appeared since. This article
runs five of them on the same data: emeansR, the faiss original, the
`emeans` package on CRAN, the `emeans` package from the coatless-rpkg
GitHub organisation, and a Rust library with Python bindings. The data
are all 70,000 MNIST digits (LeCun et al., 1998) as raw pixels, with 10,
100 and 1,000 clusters. The comparison covers the inertia each one
reaches, how much their partitions and centroids agree, and how long
they take, on two CPUs: an Apple M2 laptop and an older Intel laptop
running Linux.

The runs are not repeated when the site is built. The [scripts in
`scripts_vignettes/impl-benchmark`](https://github.com/ToledoEM/emeansR/tree/main/scripts_vignettes/impl-benchmark)
install each implementation in its own [pixi](https://pixi.sh)
environment (natively on the Mac, in a Docker image on Linux), run each
configuration once in a fresh process and save labels, centroids and
timings to disk; the chunks below only read those files.

``` r

library(tidyverse)
library(patchwork)
library(scales)
```

``` r

out <- file.path(base, "out")
cpus <- file.path(base, "out-cpus")
envs <- readRDS(file.path(cpus, "env_cpu.rds"))
runs <- read_csv(file.path(cpus, "runs_cpu.csv"), show_col_types = FALSE)
agreement <- read_csv(file.path(cpus, "agreement_cpu.csv"), show_col_types = FALSE)
precision <- read_csv(file.path(cpus, "precision_cpu.csv"), show_col_types = FALSE)
cpu_pairs <- read_csv(file.path(cpus, "cpu_pairs.csv"), show_col_types = FALSE)
recipe <- read_csv(file.path(out, "recipe.csv"), show_col_types = FALSE)
digit <- readRDS(file.path(base, "data", "labels_n70000.rds"))
read_labels <- function(id) readBin(file.path(out, "labels", paste0(id, ".bin")), "integer", 70000, size = 4)
read_centers <- function(id) {
  v <- readBin(file.path(out, "centers", paste0(id, ".bin")), "double", 1000 * 784, size = 8)
  matrix(v, length(v) / 784, 784, byrow = TRUE)
}
```

``` r

variant_key <- c(
  emeansr_single = "emeansR (single)", emeansr_double = "emeansR (double)",
  emeansr_single_fast = "emeansR fast (single)", emeansr_double_fast = "emeansR fast (double)",
  faiss = "faiss e_means (Python)", rust = "emeans (Rust)",
  coatless = "emeans (coatless-rpkg)", cran = "emeans (CRAN)"
)
# ColorBrewer Set1 without its yellow, which is hard to see on white
set1 <- c("#E41A1C", "#377EB8", "#F781BF", "#00BFC4", "#4DAF4A", "#984EA3", "#FF7F00", "#A65628")
pal <- set_names(set1, variant_key)
cpu_levels <- names(envs)
pal_cpu <- set_names(c("#377EB8", "#E41A1C"), cpu_levels)
theme_set(theme_bw(base_size = 12) +
            theme(panel.grid.minor = element_blank(), legend.position = "bottom",
                  panel.spacing = unit(1.2, "lines"),
                  strip.background = element_rect(fill = "grey90", colour = "grey40"),
                  strip.text = element_text(face = "bold"),
                  panel.border = element_rect(colour = "grey40")))
lab_variant <- function(v) factor(variant_key[v], levels = variant_key)
runs <- mutate(runs, variant = lab_variant(variant), cpu = factor(cpu, cpu_levels))
agreement <- mutate(agreement, cpu = factor(cpu, cpu_levels))
cpu_pairs <- mutate(cpu_pairs, variant = lab_variant(variant))
ok <- filter(runs, status == "ok")
mac <- cpu_levels[1]
xps <- cpu_levels[2]
```

## Setup

| Item | Apple M2 (macOS) | Intel i7-7560U (Linux) |
|:---|:---|:---|
| CPU | Apple M2 | Intel(R) Core(TM) i7-7560U CPU @ 2.40GHz |
| Cores | 8 physical cores | 2 physical cores |
| Memory | 16 GB | 15 GB |
| OS | macOS 27.2.1 | Debian GNU/Linux 12 (bookworm) |
| Runs in | native | Docker image emeans-bench:0.1 pinned to one CPU |
| Load average at start | not recorded | 3.20, 2.32, 1.43 |

On both machines every run used one thread (OMP, vecLib, OpenBLAS, Rayon
and MKL set to 1), runs went one at a time, with `nepochs = 5`, seeds 1,
2 and 3, and a 15-minute limit per run. Both used the same pixi lock
file: R 4.5.3 and Python 3.12 from conda-forge, with Accelerate as the R
BLAS on the Mac and OpenBLAS on Linux.

| Implementation | Source | Core | Call | Distances in |
|----|----|----|----|----|
| emeansR | this package, commit 765a14e | Rust | `emeans(x, k, nepochs = 5, seed = s, n_threads = 1, precision = "single"/"double")` | float32 or float64 |
| faiss `e_means` | `faiss/contrib/e_means` (Python), with faiss-cpu for the nearest-centroid search | Python, faiss C++ | `NumpyEmeans(d, k, nepochs = 5, seed = s)`, then `train()` and [`assign()`](https://rdrr.io/r/base/assign.html) | float32 |
| emeans (Rust) | [samhvw8/emeans](https://github.com/samhvw8/emeans), commit 3ddab0e, Python binding | Rust | `emeans.train(x, k, seed = s, nepochs = 5)`, then `emeans.assign()` | float32 |
| emeans (coatless-rpkg) | [coatless-rpkg/emeans](https://github.com/coatless-rpkg/emeans), commit a67ceee | C++ (RcppArmadillo) | `set.seed(s); emeans(x, k, nepochs = 5, threads = 1)` | float64 |
| emeans (CRAN) | [CRAN `emeans`](https://cran.r-project.org/package=emeans) | C++ (Rcpp) | `set.seed(s); emeans(x, centers = k, epochs = 5, nstart = 1, threads = 1)` | float64 |

The CRAN package has its own defaults (`epochs = 3`, `nstart = 10`,
which keeps the best of ten fits). It ran with five epochs and one start
so that every implementation does the same amount of work.

| Implementation         | Package               | Version | Called from |
|:-----------------------|:----------------------|:--------|:------------|
| emeansR (single)       | emeansR               | 0.2.0   | R           |
| emeansR (double)       | emeansR               | 0.2.0   | R           |
| emeansR fast (single)  | emeansR               | 0.2.0   | R           |
| emeansR fast (double)  | emeansR               | 0.2.0   | R           |
| faiss e_means (Python) | faiss contrib/e_means | 1.14.3  | Python      |
| emeans (Rust)          | emeans (Rust)         | 0.1.0   | Python      |
| emeans (coatless-rpkg) | emeans                | 0.1.0   | R           |
| emeans (CRAN)          | emeans                | 0.1.0   | R           |

The R packages return labels with their final assignment of every row
included in the call. The two Python libraries train first and assign
afterwards, so their time below is `train()` plus
[`assign()`](https://rdrr.io/r/base/assign.html). Inertia and every
other statistic are recomputed from the saved labels and centroids, the
same way for all, in double precision and by direct squared differences.

## The recipe

e-means sets the batch size and the starting step `alpha0` from `n`,
`k`, `d` and the number of epochs. Those that report it:

|    k | Implementation         | Batch size |   alpha0 | Steps |
|-----:|:-----------------------|-----------:|---------:|------:|
|   10 | emeansR (single)       |       4096 | 1.000000 |    90 |
|   10 | emeansR (double)       |       4096 | 1.000000 |    90 |
|   10 | emeansR fast (single)  |       4096 | 1.000000 |    90 |
|   10 | emeansR fast (double)  |       4096 | 1.000000 |    90 |
|   10 | faiss e_means (Python) |       4096 | 1.000000 |    90 |
|   10 | emeans (coatless-rpkg) |       4096 | 1.000000 |    90 |
|   10 | emeans (CRAN)          |       4096 | 1.000000 |    NA |
|  100 | emeansR (single)       |       4096 | 0.981159 |    90 |
|  100 | emeansR (double)       |       4096 | 0.981159 |    90 |
|  100 | emeansR fast (single)  |       4096 | 0.981159 |    90 |
|  100 | emeansR fast (double)  |       4096 | 0.981159 |    90 |
|  100 | faiss e_means (Python) |       4096 | 0.981159 |    90 |
|  100 | emeans (coatless-rpkg) |       4096 | 0.981159 |    90 |
|  100 | emeans (CRAN)          |       4096 | 0.976946 |    NA |
| 1000 | emeansR (single)       |       8192 | 0.632494 |    45 |
| 1000 | emeansR (double)       |       8192 | 0.632494 |    45 |
| 1000 | emeansR fast (single)  |       8192 | 0.632494 |    45 |
| 1000 | emeansR fast (double)  |       8192 | 0.632494 |    45 |
| 1000 | faiss e_means (Python) |       8192 | 0.632494 |    45 |
| 1000 | emeans (coatless-rpkg) |       8192 | 0.632494 |    45 |
| 1000 | emeans (CRAN)          |       8192 | 0.632117 |    NA |

emeansR, faiss and the coatless-rpkg package resolve the same batch size
and alpha0 at every k. The CRAN package uses the same batch size with a
slightly different `alpha0`. The Rust library does not report its
recipe.

## Run time

Show code

``` r

ggplot(ok, aes(k, total_s, colour = variant)) +
  stat_summary(fun = median, geom = "line", linewidth = 0.9) +
  geom_point(alpha = 0.6, size = 2) +
  facet_wrap(~cpu) +
  scale_x_log10(breaks = c(10, 100, 1000)) +
  scale_y_log10(breaks = c(0.5, 1, 2, 5, 10, 20, 50, 100, 200), labels = label_number(accuracy = 0.1, suffix = " s")) +
  scale_colour_manual(values = pal) +
  labs(x = "k (log scale)", y = "Elapsed time (log scale)", colour = NULL) +
  guides(colour = guide_legend(nrow = 2))
```

![Time against the number of clusters, 70,000 images, one thread, on
each CPU. Line: median of 3 seeds; dots:
seeds.](impl-benchmark-figs/time-plot-1.png)

Time against the number of clusters, 70,000 images, one thread, on each
CPU. Line: median of 3 seeds; dots: seeds.

At `k = 1000` on the M2, emeansR in single precision took 7.9 seconds
with the default `gemm = "builtin"` and 1.8 with `gemm = "fast"`, the
faiss original 2.7, the Rust library 1.2, the coatless-rpkg package 6.6
and the CRAN package 30.3. On the Intel laptop the same fits took 17.7
(fast: 11.5), 11.7, 8.7, 31.6 and 259.3 seconds.

Dividing by the time of emeansR in single precision on the same CPU puts
both machines on one scale:

Show code

``` r

p_cpu <- ggplot(speed, aes(k, ratio, colour = variant)) +
  geom_hline(yintercept = 1, colour = "grey50") +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2) +
  facet_wrap(~cpu) +
  scale_x_log10(breaks = c(10, 100, 1000)) +
  scale_y_log10(breaks = c(0.1, 0.2, 0.5, 1, 2, 5, 10)) +
  scale_colour_manual(values = pal) +
  labs(x = NULL, y = "Time / emeansR (single)", colour = NULL)
p_pool <- ggplot(speed, aes(k, ratio, colour = variant, linetype = cpu)) +
  geom_hline(yintercept = 1, colour = "grey50") +
  geom_line(linewidth = 0.8) +
  geom_point(size = 1.6) +
  facet_wrap(~"Both CPUs") +
  scale_x_log10(breaks = c(10, 100, 1000)) +
  scale_y_log10(breaks = c(0.1, 0.2, 0.5, 1, 2, 5, 10)) +
  scale_colour_manual(values = pal, guide = "none") +
  scale_linetype_manual(values = c("solid", "dashed")) +
  labs(x = "k (log scale)", y = "Time / emeansR (single)", linetype = NULL)
(p_cpu / p_pool) + plot_layout(heights = c(1, 1.1))
```

![Median time divided by the median time of emeansR (single) on the same
CPU and k. Top: one panel per CPU. Bottom: both CPUs together (solid:
M2, dashed: Intel).](impl-benchmark-figs/speed-plot-1.png)

Median time divided by the median time of emeansR (single) on the same
CPU and k. Top: one panel per CPU. Bottom: both CPUs together (solid:
M2, dashed: Intel).

On the M2 at `k = 1000`, faiss took 0.3 and the Rust library 0.2 times
the time of emeansR (single). On the Intel CPU the ratios rose to 0.7
and 0.5. On the Mac both libraries hand their float32 distance products
to Apple’s Accelerate, which runs them on the M2’s matrix coprocessor.
On Linux faiss calls OpenBLAS and the Rust library its own `gemm`
kernel, and their lead over emeansR shrinks.

| CPU                    | Median CPU time / elapsed | Smallest | Largest |
|:-----------------------|--------------------------:|---------:|--------:|
| Apple M2 (macOS)       |                         1 |     0.97 |    1.01 |
| Intel i7-7560U (Linux) |                         1 |     0.99 |    1.00 |

A ratio of CPU time to elapsed time near 1 confirms each run stayed on
one core.

## Memory

Peak memory is the maximum resident set size of the process reported by
`/usr/bin/time`, minus its size after loading the data. The R packages
read the input as a double matrix (439 MB); the Python ones as float32
(220 MB).

Show code

``` r

ok |>
  mutate(mem = max_rss_mb - rss_before_mb) |>
  group_by(cpu, variant, k) |>
  summarise(mem = median(mem), .groups = "drop") |>
  ggplot(aes(k, mem, colour = variant)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2) +
  facet_wrap(~cpu) +
  scale_x_log10(breaks = c(10, 100, 1000)) +
  scale_y_continuous(labels = label_number(suffix = " MB", big.mark = ",")) +
  scale_colour_manual(values = pal) +
  labs(x = "k (log scale)", y = "Peak memory above baseline", colour = NULL) +
  guides(colour = guide_legend(nrow = 2))
```

![Peak memory above the size of the process after loading the data,
median of seeds, on each CPU.](impl-benchmark-figs/memory-1.png)

Peak memory above the size of the process after loading the data, median
of seeds, on each CPU.

## Inertia

The inertia is the mean squared distance from each image to the mean of
its cluster, lower being better. Each value is divided by the median
inertia of emeansR (double) on the same CPU and `k`, so the two machines
share one scale.

Show code

``` r

ref_in <- ok |>
  filter(variant == "emeansR (double)") |>
  group_by(cpu, k) |>
  summarise(ref = median(inertia), .groups = "drop")
inertia_rel <- ok |>
  inner_join(ref_in, by = c("cpu", "k")) |>
  mutate(rel = inertia / ref - 1)
inertia_med <- inertia_rel |>
  group_by(cpu, variant, k) |>
  summarise(rel = median(rel), .groups = "drop")
ggplot(inertia_rel, aes(k, rel, colour = cpu)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_line(data = inertia_med, aes(linetype = cpu), linewidth = 0.9) +
  geom_point(alpha = 0.6, size = 2, position = position_dodge(width = 0.12)) +
  facet_wrap(~variant, nrow = 2) +
  scale_x_log10(breaks = c(10, 100, 1000)) +
  scale_y_continuous(labels = label_percent(0.1)) +
  scale_colour_manual(values = pal_cpu) +
  scale_linetype_manual(values = c("solid", "dashed")) +
  labs(x = "k (log scale)", y = "Inertia relative to emeansR (double)", colour = NULL, linetype = NULL)
```

![Inertia relative to the median of emeansR (double) on the same CPU and
k. One panel per implementation; line: median of 3 seeds on each CPU;
dots: seeds.](impl-benchmark-figs/inertia-1.png)

Inertia relative to the median of emeansR (double) on the same CPU and
k. One panel per implementation; line: median of 3 seeds on each CPU;
dots: seeds.

| Implementation         | CPU                    | k = 10 | k = 100 | k = 1000 |
|:-----------------------|:-----------------------|-------:|--------:|---------:|
| emeansR (single)       | Apple M2 (macOS)       | 39.393 |  27.977 |   20.252 |
| emeansR (single)       | Intel i7-7560U (Linux) | 39.393 |  27.977 |   20.252 |
| emeansR (double)       | Apple M2 (macOS)       | 39.393 |  27.977 |   20.246 |
| emeansR (double)       | Intel i7-7560U (Linux) | 39.393 |  27.977 |   20.246 |
| emeansR fast (single)  | Apple M2 (macOS)       | 39.393 |  27.977 |   20.238 |
| emeansR fast (single)  | Intel i7-7560U (Linux) | 39.393 |  27.977 |   20.244 |
| emeansR fast (double)  | Apple M2 (macOS)       | 39.393 |  27.977 |   20.246 |
| emeansR fast (double)  | Intel i7-7560U (Linux) | 39.393 |  27.977 |   20.246 |
| faiss e_means (Python) | Apple M2 (macOS)       | 39.340 |  27.989 |   20.243 |
| faiss e_means (Python) | Intel i7-7560U (Linux) | 39.340 |  27.983 |   20.247 |
| emeans (Rust)          | Apple M2 (macOS)       | 39.340 |  27.988 |   20.238 |
| emeans (Rust)          | Intel i7-7560U (Linux) | 39.340 |  27.988 |   20.238 |
| emeans (coatless-rpkg) | Apple M2 (macOS)       | 39.212 |  27.961 |   20.221 |
| emeans (coatless-rpkg) | Intel i7-7560U (Linux) | 39.212 |  27.961 |   20.221 |
| emeans (CRAN)          | Apple M2 (macOS)       | 39.212 |  27.987 |   20.255 |
| emeans (CRAN)          | Intel i7-7560U (Linux) | 39.212 |  27.987 |   20.255 |

Median inertia over three seeds {.table}

### Single and double precision

emeansR in single and double precision start from the same seed and draw
the same batches, so they can be compared run by run. Their inertia
differs by at most 0.031% on either CPU. With `k = 10` they return the
same partition for every seed. With more clusters, a few images whose
two nearest centroids are almost equally far get a different label in
float32, the centroids move apart from there, and the ARI between the
two partitions drops to 0.64–0.72 at `k = 1000`, still well above the
ARI between two seeds.

Each implementation also reports its own objective. The table compares
it with the mean squared distance to the returned centroids, recomputed
in double precision; the float32 libraries lose a little in the last
digits.

| Implementation | Largest \|reported / recomputed - 1\|, Apple M2 (macOS) | Largest \|reported / recomputed - 1\|, Intel i7-7560U (Linux) |
|:---|---:|---:|
| emeansR (single) | 0.0e+00 | 0.0e+00 |
| emeansR (double) | 0.0e+00 | 0.0e+00 |
| emeansR fast (single) | 0.0e+00 | 0.0e+00 |
| emeansR fast (double) | 0.0e+00 | 0.0e+00 |
| faiss e_means (Python) | 1.9e-07 | 3.1e-07 |
| emeans (Rust) | 9.7e-07 | 9.7e-07 |
| emeans (coatless-rpkg) | 0.0e+00 | 0.0e+00 |
| emeans (CRAN) | 0.0e+00 | 0.0e+00 |

## Do the outputs agree?

Each implementation draws its random numbers its own way, so two of them
do not give the same partition for the same seed number. The yardstick
is how much one implementation disagrees with itself across seeds. In
the matrix below, the diagonal is the median ARI between the three seeds
of one implementation, and each other cell is the median over all nine
seed pairs of two implementations.

``` r

agree <- agreement |>
  mutate(a = lab_variant(variant_a), b = lab_variant(variant_b))
agree_sym <- bind_rows(agree, rename(agree, a = b, b = a, seed_a = seed_b, seed_b = seed_a)) |>
  filter(!(a == b & seed_a == seed_b))
agree_med <- agree_sym |>
  group_by(cpu, k, a, b) |>
  summarise(across(c(ari, nmi, centroid_r, pointdist_pearson, matched_is_nearest), median), .groups = "drop")
```

Show code

``` r

ggplot(agree_med, aes(a, fct_rev(b), fill = ari)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = label_number(0.01)(ari)), size = 2.4) +
  facet_grid(cpu ~ k, labeller = labeller(k = label_both)) +
  scale_fill_distiller(palette = "Blues", direction = 1, limits = c(0, 1)) +
  coord_equal() +
  labs(x = NULL, y = NULL, fill = "ARI") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1), panel.grid = element_blank(),
        legend.position = "right")
```

![Median ARI between partitions on each CPU (rows) and k (columns).
Diagonal: between seeds of the same
implementation.](impl-benchmark-figs/ari-matrix-1.png)

Median ARI between partitions on each CPU (rows) and k (columns).
Diagonal: between seeds of the same implementation.

Across implementations the median ARI, over both CPUs, is 0.70, 0.51 and
0.32 for 10, 100 and 1,000 clusters; between two seeds of the same
implementation it is 0.72, 0.52 and 0.32. The implementations differ
from each other about as much as a change of seed does.

The faiss original and the Rust library are the exception. With the same
seed they return the same partition at `k = 10`, so the Rust port draws
the same initial centroids and batches as faiss. On the M2 at `k = 100`
and `1000` the ARI between them falls to 0.81–0.97 and 0.67–0.69: both
compute distances in float32, but with different kernels, and the same
drift as between emeansR’s two precisions sets in.

The two R packages from CRAN and coatless-rpkg come close too: with the
same seed their `k = 10` partitions have an ARI of 0.98–0.99. Both take
their random numbers from R’s generator after
[`set.seed()`](https://rdrr.io/r/base/Random.html). With ten clusters
the fits also fall into a few distinct solutions: two seeds give either
nearly the same partition or one with an ARI around 0.7, which is why
some cells of the `k = 10` matrix stand out.

Comparing pairs of the same implementation with pairs of different ones,
for several measures:

Show code

``` r

agree |>
  filter(!(variant_a %in% c("faiss", "rust") & variant_b %in% c("faiss", "rust") & seed_a == seed_b)) |>
  filter(!(startsWith(variant_a, "emeansr") & startsWith(variant_b, "emeansr") & seed_a == seed_b)) |>
  mutate(pair = if_else(variant_a == variant_b, "Same implementation", "Different implementations")) |>
  select(cpu, k, pair, ARI = ari, `Centroid correlation` = centroid_r,
         `Per-image distance correlation` = pointdist_pearson) |>
  pivot_longer(-c(cpu, k, pair), names_to = "measure") |>
  # Rows: one per k, the two kinds of pair side by side vertically; values are not moved
  mutate(row = as.integer(factor(k)) + if_else(pair == "Same implementation", 0.18, -0.18)) |>
  ggplot(aes(value, row, colour = pair)) +
  geom_point(position = position_jitter(width = 0, height = 0.08, seed = 1), alpha = 0.5, size = 1.4) +
  facet_grid(cpu ~ measure, scales = "free_x") +
  scale_y_continuous(breaks = 1:3, labels = c(10, 100, 1000)) +
  scale_colour_manual(values = set1[1:2]) +
  labs(x = NULL, y = "k", colour = NULL)
```

![Agreement between two runs on each CPU. Same implementation: two seeds
of one implementation; different: any two implementations (same-seed
pairs of faiss and Rust, and of emeansR single and double, left
out).](impl-benchmark-figs/agreement-dist-1.png)

Agreement between two runs on each CPU. Same implementation: two seeds
of one implementation; different: any two implementations (same-seed
pairs of faiss and Rust, and of emeansR single and double, left out).

The centroid correlation pairs the centroids of the two runs one to one,
choosing the pairing with the smallest total squared distance (the
Hungarian algorithm, `clue::solve_LSAP()`; Hornik, 2005), and correlates
the pixels of the matched pairs. The per-image distance correlation
compares, image by image, the squared distance to its own centroid in
each run.

## Same code, two CPUs

Every configuration (implementation, `k` and seed) ran on both machines,
so each run can be compared with its twin on the other CPU.

### Speed

Show code

``` r

ggplot(cpu_pairs, aes(k, time_ratio, colour = variant)) +
  geom_hline(yintercept = 1, colour = "grey50") +
  stat_summary(fun = median, geom = "line", linewidth = 0.9) +
  geom_point(alpha = 0.6, size = 2) +
  scale_x_log10(breaks = c(10, 100, 1000)) +
  scale_y_log10(breaks = c(1, 1.5, 2, 3, 5, 8, 10)) +
  scale_colour_manual(values = pal) +
  labs(x = "k (log scale)", y = "Time Intel / time M2 (log scale)", colour = NULL) +
  guides(colour = guide_legend(nrow = 2))
```

![Time on the Intel i7-7560U divided by the time on the Apple M2, same
implementation, k and seed. Line: median of seeds; dots:
seeds.](impl-benchmark-figs/cpu-speed-1.png)

Time on the Intel i7-7560U divided by the time on the Apple M2, same
implementation, k and seed. Line: median of seeds; dots: seeds.

Every implementation ran slower on the Intel laptop. At `k = 1000`
emeansR slowed the least: it took 1.4 times as long in double precision
and 2.3 in single. With `gemm = "fast"` it took 6.5 and 6.4 times as
long, because the M2 runs the fast mode’s products on Accelerate. faiss
took 4.4 times as long, the coatless-rpkg package 4.8, the Rust library
7.2 and the CRAN package 8.6. The matrix coprocessor can account for
part of the loss of faiss and the Rust library. The CRAN package does
not call Accelerate and still lost the most, so these two machines
cannot separate the effect of the BLAS from that of the CPU itself.

### Results

Show code

``` r

cpu_long <- cpu_pairs |>
  select(variant, k, seed, `Same label` = share_same_label, ARI = ari, `Centroid correlation` = centroid_r) |>
  pivot_longer(-c(variant, k, seed), names_to = "measure") |>
  mutate(measure = factor(measure, c("Same label", "ARI", "Centroid correlation")))
ggplot(cpu_long, aes(value, fct_rev(variant), colour = variant)) +
  geom_vline(xintercept = 1, colour = "grey50") +
  geom_point(size = 2.2, alpha = 0.7, position = position_jitter(width = 0, height = 0.15, seed = 1)) +
  facet_grid(k ~ measure, labeller = labeller(k = label_both), scales = "free_x") +
  scale_colour_manual(values = pal, guide = "none") +
  labs(x = NULL, y = NULL)
```

![The same run on the two CPUs. Left: share of images with the same
label. Middle: ARI between the two partitions. Right: correlation of the
Hungarian-matched centroids. Dots:
seeds.](impl-benchmark-figs/cpu-results-1.png)

The same run on the two CPUs. Left: share of images with the same label.
Middle: ARI between the two partitions. Right: correlation of the
Hungarian-matched centroids. Dots: seeds.

59 of the 72 runs returned the same labels and bit-identical centroids
on both CPUs. The other 13 are all emeansR fast (single) and faiss
e_means (Python) runs. faiss differs for every seed at `k = 100` and
`1000` and for one seed at `k = 10`; emeansR fast (single) for every
seed at `k = 1000`, two of three at `k = 100` and one at `k = 10`. Where
they differ at `k = 10`, at least 99.75% of the labels still match. At
`k = 1000` the two CPUs agree on the label of as few as 73% of the
images (ARI 0.62). Both compute their float32 distance products through
Accelerate on the Mac and through another library on Linux (OpenBLAS for
faiss, the `gemm` crate for emeansR), and the libraries sum the products
in a different order. In float32 that is enough to move an image that is
almost equally far from two centroids, and the centroids drift apart
from there. The Rust library also switches from Accelerate to its own
kernel, yet its results matched to the bit. emeansR with the default
`gemm = "builtin"`, in either precision, emeansR fast in double
precision, and the two float64 R packages gave the same output on both
machines.

Show code

``` r

ggplot(cpu_pairs, aes(k, inertia_diff, colour = variant)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_point(size = 2.2, alpha = 0.7, position = position_dodge(width = 0.15)) +
  scale_x_log10(breaks = c(10, 100, 1000)) +
  scale_y_continuous(labels = label_percent(0.001)) +
  scale_colour_manual(values = pal) +
  labs(x = "k (log scale)", y = "Inertia Intel / inertia M2 - 1", colour = NULL) +
  guides(colour = guide_legend(nrow = 2))
```

![Inertia on the Intel CPU relative to the same run on the
M2.](impl-benchmark-figs/cpu-inertia-1.png)

Inertia on the Intel CPU relative to the same run on the M2.

When faiss diverges, its inertia changes by at most 0.060%, so it lands
on a different partition of about the same quality, as a new seed would.

## Centroids for ten clusters

The ten centroids each implementation returned with seed 1 on the M2
(identical on the Intel CPU), ordered by the digit most of their images
show:

Show code

``` r

digit_tiles <- function(m) {
  as_tibble(m, .name_repair = ~ as.character(seq_along(.x))) |>
    mutate(id = row_number()) |>
    pivot_longer(-id, names_to = "pixel", values_to = "value") |>
    mutate(pixel = as.integer(pixel) - 1L, row = pixel %/% 28L, col = pixel %% 28L)
}
majority <- function(cl) vapply(seq_len(max(cl)), \(j) {
  t <- table(digit[cl == j])
  if (length(t)) as.integer(names(which.max(t))) else NA_integer_
}, integer(1))
ok |>
  filter(cpu == mac, k == 10, seed == 1) |>
  arrange(variant) |>
  mutate(tiles = map(run_id, \(id) {
    maj <- majority(read_labels(id))
    ord <- order(maj, seq_along(maj))
    digit_tiles(read_centers(id)[ord, ]) |> mutate(major = maj[ord][id])
  })) |>
  select(variant, tiles) |>
  unnest(tiles) |>
  ggplot(aes(col, -row, fill = value)) +
  geom_raster() +
  geom_text(aes(x = 2, y = -2, label = major), data = \(d) distinct(d, variant, id, major),
            inherit.aes = FALSE, size = 2.6, colour = "grey40", hjust = 0, vjust = 1) +
  facet_grid(variant ~ id, switch = "y") +
  scale_fill_gradient(low = "white", high = "black") +
  coord_equal() +
  theme_void() +
  theme(legend.position = "none", strip.text.x = element_blank(),
        strip.text.y.left = element_text(angle = 0, hjust = 1, face = "bold"),
        plot.margin = margin(5, 5, 5, 20))
```

![Centroids for k = 10, seed 1, ordered by majority digit (number in the
top left).](impl-benchmark-figs/centroids-1.png)

Centroids for k = 10, seed 1, ordered by majority digit (number in the
top left).

## Agreement with the digits

With ten clusters the partitions can also be scored against the ten
digits. At `k = 10` the two CPUs gave the same partitions, apart from
one faiss run that differs in a few labels, so the values from the M2
are shown.

Show code

``` r

ok |>
  filter(cpu == mac, k == 10) |>
  select(variant, seed, ARI = ari, NMI = nmi, AMI = ami, Purity = purity) |>
  pivot_longer(ARI:Purity, names_to = "metric") |>
  ggplot(aes(value, fct_rev(variant), colour = variant)) +
  stat_summary(fun = median, geom = "point", shape = "|", size = 6) +
  geom_point(alpha = 0.6, size = 2) +
  facet_wrap(~metric, nrow = 1, scales = "free_x") +
  scale_colour_manual(values = pal, guide = "none") +
  labs(x = NULL, y = NULL)
```

![Agreement with the digit labels, k = 10. Dots: seeds; bar:
median.](impl-benchmark-figs/digits-1.png)

Agreement with the digit labels, k = 10. Dots: seeds; bar: median.

## Caveats

- Two laptops, one run per seed, three seeds. On the M2 the efficiency
  cores are slower and the operating system decides which core a process
  lands on. The Intel laptop is a home server with other services
  running (load average in the setup table); the benchmark container was
  pinned to one CPU, but shared caches and memory bandwidth with them.
- Every implementation ran on one thread. Most of them can use more.
- faiss and the Rust library compute distances with Accelerate’s float32
  matrix product on the Mac; faiss with OpenBLAS and the Rust library
  with its own kernel on Linux. emeansR uses its own blocked Rust kernel
  on both.
- The Python libraries take float32 input; the R packages take a double
  matrix. Memory and time include those differences.
- The CRAN package ran with `nstart = 1` and five epochs, not its
  defaults.
- The R timings include the final assignment of every row, done inside
  [`emeans()`](https://toledoem.github.io/emeansR/reference/emeans.md);
  for the Python libraries it is a separate
  [`assign()`](https://rdrr.io/r/base/assign.html) call, added to the
  time.

## References

Bessa, S., Mazaré, P.-E., Szilvasy, G., Touvron, H., Picard, D., Douze,
M. and Jégou, H. (2026). e-means: outperforming k-means (in one-tenth
the epochs). *arXiv*:2611.09501.
<https://doi.org/10.48550/arXiv.2611.09501>

Hornik, K. (2005). A CLUE for CLUster Ensembles. *Journal of Statistical
Software*, 14(12). <https://doi.org/10.18637/jss.v014.i12>

Hubert, L. and Arabie, P. (1985). Comparing partitions. *Journal of
Classification*, 2(1), 193–218. <https://doi.org/10.1007/BF01908075>

LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998). Gradient-based
learning applied to document recognition. *Proceedings of the IEEE*,
86(11), 2278–2324. <https://doi.org/10.1109/5.726791>. Data used here:
the Hugging Face copy <https://huggingface.co/datasets/ylecun/mnist>.

Vinh, N. X., Epps, J. and Bailey, J. (2010). Information theoretic
measures for clusterings comparison: variants, properties, normalization
and correction for chance. *Journal of Machine Learning Research*, 11,
2837–2854.

## Session info

The session that knitted this article (the versions used for the runs
are in the tables above):

    #> ─ Session info ───────────────────────────────────────────────────────────────
    #>  setting  value
    #>  version  R version 4.6.2 (2026-10-29)
    #>  os       macOS Golden Gate 27.2.1
    #>  system   aarch64, darwin23
    #>  ui       X11
    #>  language (EN)
    #>  collate  C.UTF-8
    #>  ctype    C.UTF-8
    #>  tz       Europe/London
    #>  date     2026-12-13
    #>  pandoc   3.14 @ /opt/homebrew/bin/pandoc
    #>  quarto   1.11.9 @ /usr/local/bin/quarto
    #> 
    #> ─ Packages ───────────────────────────────────────────────────────────────────
    #>  package   * version date (UTC) lib source
    #>  dplyr     * 1.2.1   2026-04-03 [1] CRAN (R 4.6.0)
    #>  forcats   * 1.0.1   2025-09-25 [1] CRAN (R 4.6.0)
    #>  ggplot2   * 4.0.5   2026-12-03 [1] CRAN (R 4.6.1)
    #>  lubridate * 1.9.5   2026-02-04 [1] CRAN (R 4.6.0)
    #>  patchwork * 1.3.2   2025-08-25 [1] CRAN (R 4.6.0)
    #>  purrr     * 1.2.2   2026-04-10 [1] CRAN (R 4.6.0)
    #>  readr     * 2.2.0   2026-02-19 [1] CRAN (R 4.6.0)
    #>  scales    * 1.4.0   2025-04-24 [1] CRAN (R 4.6.0)
    #>  stringr   * 1.6.0   2025-11-04 [1] CRAN (R 4.6.0)
    #>  tibble    * 3.3.1   2026-01-11 [1] CRAN (R 4.6.0)
    #>  tidyr     * 1.3.2   2025-12-19 [1] CRAN (R 4.6.0)
    #>  tidyverse * 2.0.0   2023-02-22 [1] CRAN (R 4.6.0)
    #> 
    #>  [1] /Library/Frameworks/R.framework/Versions/4.6/Resources/library
    #>  * ── Packages attached to the search path.
    #> 
    #> ──────────────────────────────────────────────────────────────────────────────
