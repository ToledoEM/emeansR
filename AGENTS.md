# AGENTS.md

## Project overview

emeansR is an R package implementing e-means (Bessa et al., 2026,
arXiv:2611.09501): mini-batch k-means with exponential-moving-average
centroid updates, and batch size and step size set by fitted scaling
laws. CPU only. The compute core is Rust (extendr), and the R layer
handles the recipe, input validation and S3 methods.

The reference implementation is `faiss/contrib/e_means` (Python). For
the same `n`, `k`, `d` and `nepochs`,
[`emeans_recipe()`](https://toledoem.github.io/emeansR/reference/emeans_recipe.md)
must give exactly the batch size and `alpha0` that faiss gives.

## Layout

- `R/recipe.R`: scaling laws
  ([`emeans_recipe()`](https://toledoem.github.io/emeansR/reference/emeans_recipe.md)),
  constants copied from faiss `base.py`.
- `R/emeans.R`:
  [`emeans()`](https://toledoem.github.io/emeansR/reference/emeans.md),
  `print`/`predict`/`fitted` methods, `gemm_backend()` (resolves the
  `gemm` mode).
- `R/stream.R`: caller-driven streaming API
  ([`emeans_stream()`](https://toledoem.github.io/emeansR/reference/emeans_stream.md),
  [`emeans_accumulate()`](https://toledoem.github.io/emeansR/reference/emeans_stream.md),
  [`emeans_update()`](https://toledoem.github.io/emeansR/reference/emeans_stream.md),
  [`emeans_end_epoch()`](https://toledoem.github.io/emeansR/reference/emeans_stream.md),
  [`emeans_finalize()`](https://toledoem.github.io/emeansR/reference/emeans_stream.md)).
  Preconditions are checked in R so users get R errors, not Rust panics.
- `R/extendr-wrappers.R`: generated, do not edit by hand (see below).
- `src/rust/src/`: `kernel.rs` (blocked GEMM + fused argmin, f32/f64;
  the builtin matrixmultiply path and the fast path, Accelerate on macOS
  and the `gemm` crate elsewhere), `state.rs` (EMA update, cosine
  schedule, revival, finalize), `rng.rs` (xoshiro256\*\*), `lib.rs`
  (extendr glue, `em_*` functions; `em_assign_data` assigns from the
  training copy already in Rust, `em_assign` from an R matrix).
- `src/rust/vendor.tar.xz`: vendored crates for offline builds.
  `inst/AUTHORS` lists their authors and licenses.
- `configure`, `configure.win`, `tools/config.sh`: find cargo/rustc,
  check the minimum version, write `src/Makevars[.win]` from
  `src/Makevars[.win].in`. `cleanup` removes the generated Makevars.
- `vignettes/`: `emeans-vs-lloyd.Rmd` runs when pkgdown builds it.
  `vignettes/articles/*.Rmd` are pre-knitted and read saved results;
  building the site does not re-run them. `.github/workflows/`: CI.
- `scripts_vignettes/`: scripts that produce the saved article data
  (MNIST benchmark driver and methods, single-cell runs and timing).
- `_pkgdown.yml`: the navbar is written out by hand, so a new article or
  page (Changelog included) needs its own entry.

## Build and test commands

``` sh
# Install into a library and run tests
R CMD INSTALL .
Rscript -e 'testthat::test_local(".")'

# Full check, as CRAN would run it
R CMD build . && R CMD check --as-cran --no-manual emeansR_*.tar.gz

# Docs and NAMESPACE (roxygen2 owns both)
Rscript -e 'roxygen2::roxygenise()'

# Site
Rscript -e 'pkgdown::build_site()'

# Rust only
cd src/rust && cargo clippy --release
```

After changing an `#[extendr]` signature, regenerate the wrappers from
the installed library (rextendr is not required):

``` sh
Rscript -e 'dyn.load(system.file("libs", "emeansR.so", package = "emeansR")); cat(.Call("wrap__make_emeansR_wrappers", use_symbols = TRUE, package_name = "emeansR", PACKAGE = "emeansR"))' > R/extendr-wrappers.R
```

## Rust and CRAN rules

- The build must work offline: `cargo build --offline --locked` against
  the vendored crates. Never add a dependency without re-vendoring.
- Minimum Rust is 1.100 (`rust-version` in `Cargo.toml`,
  `SystemRequirements` in DESCRIPTION, `tools/config.sh`), above what
  CRAN’s machines run, so the development version is GitHub-only (see
  NEWS.md). CRAN release 0.1.0 needs 1.71. `cargo clippy` warns about
  std APIs newer than the minimum through `incompatible_msrv`. Windows
  links `-lsynchronization` (Rust \>= 1.100 std). Resolve new
  dependencies with
  `CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback`.
- Builds use `-j 2` and a `CARGO_HOME` inside `src/`, never `~/.cargo`.
- `rust_clean` in the Makevars deletes the static library after linking.
  That keeps R’s compiled-code check from flagging `abort` in Rust std.
- No printing from Rust, and no `R_CheckUserInterrupt` (longjmp across
  Rust frames).
  [`emeans()`](https://toledoem.github.io/emeansR/reference/emeans.md)
  returns to R between chunks of steps so interrupts work.

## GEMM modes

- [`emeans()`](https://toledoem.github.io/emeansR/reference/emeans.md),
  [`predict()`](https://rdrr.io/r/stats/predict.html) and
  [`emeans_stream()`](https://toledoem.github.io/emeansR/reference/emeans_stream.md)
  take `gemm`: argument, then `options(emeansR.gemm)`, then `"builtin"`.
  The fit stores its mode in `fit$gemm` and
  [`predict()`](https://rdrr.io/r/stats/predict.html) reuses it.
- `"builtin"` (default) is matrixmultiply plus the fused argmin and
  gives the same output on every CPU. `"fast"` calls Accelerate
  `cblas_sgemm`/`cblas_dgemm` on macOS and the `gemm` crate (pinned
  `=0.19.0`, non-macOS target dependency) elsewhere.
- In double precision both modes return the same results and fast is
  identical across CPUs. In single precision the fast mode can label
  near-tied points differently from builtin and from one CPU to another,
  as faiss does; this is documented, not a bug.
- `test-emeans.R` compares fast with builtin, checks the option and its
  validation, subsets and the streaming path.

## Code style

- R: lintr defaults with 120-character lines (`.github/.lintr`). CI
  fails on any lint, so
  [`lintr::lint_package()`](https://lintr.r-lib.org/reference/lint.html)
  must report none; run it with the current build installed, or it flags
  new Rust entry points as undefined. Reinstall from the working tree
  before any test, lint or benchmark run; an older installed copy
  silently tests old code. Paths in the `.lintr` exclusions are relative
  to `.github/`. Base R only at runtime; Imports are `parallel`,
  `stats`, `utils`.
- Rust: `cargo clippy` clean except style lints. With
  `precision = "single"` the training data are stored and distances
  computed in f32; batch statistics, centroids and masses accumulate in
  f64. Reported distances (`withinss`, `predict(distance = TRUE)`) are
  direct squared differences, never the expanded `‖x‖² + ‖c‖² − 2x·c`,
  which cancels on data far from the origin. Single-precision assignment
  still degrades on uncentred data, as in faiss’s FP32 path; this is
  documented, not fixed.
- The package never touches R’s RNG. All randomness comes from `seed`
  through `rng.rs`.
- Labels are 0-based in Rust and 1-based in R.

## Testing instructions

- `tests/testthat/helper-reference.R` holds a slow pure-R e-means (no
  revival) used as an oracle. The streaming test compares it to the Rust
  path with tolerance 1e-10. Keep that test passing after any change to
  `state.rs`. It also covers the `alpha == 1` replace path. Revival has
  only a smoke test: an exact oracle would need the xoshiro256\*\*
  stream in R.
- `test-recipe.R` pins values produced by faiss `_resolve_recipe`. Do
  not edit those numbers to make a test pass. If the recipe changes,
  re-derive them from faiss.
- Tests and examples must use `n_threads = 1` or `2`.

## Commits and pull requests

- `git config core.hooksPath .githooks` enables the commit-msg hook
  (`.githooks/commit-lint.sh`): Conventional Commits
  `type(scope): imperative summary`, at most 72 characters, no trailing
  period, body at most 5 lines and 150 characters.

## Security considerations

- Installation must not download anything. Do not add `build.rs` scripts
  or crates that fetch at build time.
- `unsafe` is limited to the GEMM calls in `kernel.rs` (matrixmultiply,
  Accelerate, the `gemm` crate). Slice bounds are fixed by the caller,
  so any change there needs matching shape checks.
