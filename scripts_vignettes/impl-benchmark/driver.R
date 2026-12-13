# Run every implementation x k x seed on MNIST, one configuration per fresh process in its pixi
# environment, under /usr/bin/time (peak RSS) and timeout (15-minute cap). Runs are serial.
# Works on macOS (BSD time -l, gtimeout) and Linux (GNU time -v, timeout).
# Skip rule: after a timeout/oom, the remaining seeds of that (variant, k) are "skipped".
# Resumes: run_ids already in runs_raw.csv (any status but error) are not rerun.
# Usage (from scripts_vignettes/impl-benchmark, after sh fetch-sources.sh, `pixi install --all`,
# `pixi run -e <env> install` for each environment, and prepare.R):
#   caffeinate -ims Rscript driver.R [--smoke] [--out <dir>]
argv <- commandArgs(TRUE)
smoke <- "--smoke" %in% argv
out <- if ("--out" %in% argv) argv[which(argv == "--out") + 1] else if (smoke) "out-smoke" else "out"
is_mac <- Sys.info()[["sysname"]] == "Darwin"
dir.create(file.path(out, "tmp"), recursive = TRUE, showWarnings = FALSE)
timeout_s <- 900
n <- if (smoke) 1000L else 70000L
ks <- if (smoke) c(10L, 100L) else c(10L, 100L, 1000L)
seeds <- if (smoke) 1L else 1:3

log_file <- file.path(out, "driver.log")
log <- function(...) {
  line <- paste0(format(Sys.time(), "%Y-%m-%d %H:%M:%S "), sprintf(...))
  message(line)
  cat(line, "\n", file = log_file, append = TRUE, sep = "")
}
Sys.setenv(OMP_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
           RAYON_NUM_THREADS = "1", MKL_NUM_THREADS = "1")

# Variants: implementation, pixi environment, precision of the distance computations
variants <- data.frame(
  variant = c("emeansr_double", "emeansr_single", "emeansr_double_fast", "emeansr_single_fast",
              "cran", "coatless", "faiss", "rust"),
  impl = c("emeansr", "emeansr", "emeansr", "emeansr", "cran", "coatless", "faiss", "rust"),
  precision = c("double", "single", "double", "single", "double", "double", "single", "single"),
  gemm = c("builtin", "builtin", "fast", "fast", "", "", "", ""),
  lang = c("R", "R", "R", "R", "R", "R", "py", "py")
)
grid <- merge(variants, expand.grid(k = ks, seed = seeds))
grid$n <- n
grid$run_id <- with(grid, sprintf("%s_n%d_k%d_s%d", variant, n, k, seed))
grid <- grid[order(grid$k, grid$seed, grid$variant), ]
rownames(grid) <- grid$run_id
write.csv(grid, file.path(out, "grid.csv"), row.names = FALSE)

# Environment record (once)
env_file <- file.path(out, "env.rds")
if (!file.exists(env_file)) {
  sh <- function(cmd) suppressWarnings(tryCatch(system(cmd, intern = TRUE), error = function(e) NA_character_))
  # Commit from the environment (set in the Docker image) or from git
  commit <- function(var, dir = ".") {
    v <- Sys.getenv(var)
    if (nzchar(v)) v else sh(sprintf("git -C %s rev-parse --short HEAD", dir))
  }
  hw <- if (is_mac) {
    list(cpu = sh("sysctl -n machdep.cpu.brand_string"),
         cores_physical = as.integer(sh("sysctl -n hw.physicalcpu")),
         ram_gb = as.numeric(sh("sysctl -n hw.memsize")) / 2^30,
         os = paste(sh("sw_vers -productName"), sh("sw_vers -productVersion")))
  } else {
    cpuinfo <- readLines("/proc/cpuinfo")
    meminfo <- readLines("/proc/meminfo")
    osr <- readLines("/etc/os-release")
    list(cpu = trimws(sub(".*:", "", grep("^model name", cpuinfo, value = TRUE)[1])),
         cores_physical = length(unique(grep("^core id", cpuinfo, value = TRUE))),
         ram_gb = as.numeric(gsub("\\D", "", grep("^MemTotal", meminfo, value = TRUE))) / 2^20,
         os = gsub('"', "", sub("^PRETTY_NAME=", "", grep("^PRETTY_NAME=", osr, value = TRUE))),
         kernel = sh("uname -r"), cpus_allowed = sh("nproc"),
         container = file.exists("/.dockerenv"), image = Sys.getenv("BENCH_IMAGE"))
  }
  env <- c(hw, list(
    arch = Sys.info()[["machine"]],
    load_avg_start = sh("uptime"),
    pixi = sh("pixi --version"),
    pixi_lock_md5 = unname(tools::md5sum("pixi.lock")),
    emeansR_git = commit("EMEANSR_GIT"),
    coatless_git = commit("COATLESS_GIT", "src/coatless-emeans"),
    rust_git = commit("RUST_GIT", "src/rust-emeans"),
    faiss_e_means = commit("FAISS_GIT", "src/faiss"),
    thread_env = Sys.getenv(c("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                              "RAYON_NUM_THREADS", "MKL_NUM_THREADS")),
    input = "MNIST, 70,000 x 784 raw pixels scaled 0-1", n = n, nepochs = 5, threads = 1L,
    timeout_s = timeout_s, started = Sys.time()
  ))
  saveRDS(env, env_file)
  capture.output(str(env), file = file.path(out, "env.txt"))
}

append_csv <- function(df, file) {
  write.table(df, file, sep = ",", row.names = FALSE, qmethod = "double",
              col.names = !file.exists(file), append = file.exists(file))
}
raw_file <- file.path(out, "runs_raw.csv")
prev <- if (file.exists(raw_file)) read.csv(raw_file) else NULL
done <- unique(prev$run_id[prev$status != "error"])
failed <- unique(paste(prev$variant, prev$k)[prev$status %in% c("timeout", "oom")])
todo <- setdiff(grid$run_id, done)
log("grid %d runs, %d done, %d to run", nrow(grid), length(done), length(todo))

for (id in todo) {
  cfg <- grid[id, ]
  row <- data.frame(run_id = id, variant = cfg$variant, impl = cfg$impl, precision = cfg$precision,
                    n = cfg$n, k = cfg$k, seed = cfg$seed)
  if (paste(cfg$variant, cfg$k) %in% failed) {
    append_csv(cbind(row, process_wall_s = NA, max_rss_mb = NA, status = "skipped",
                     error_msg = "earlier timeout/oom for this variant and k"), raw_file)
    log("%-32s skipped", id)
    next
  }
  bin <- file.path(".pixi", "envs", cfg$impl, "bin")
  cmd <- if (cfg$lang == "R") c(file.path(bin, "Rscript"), "run_one.R")
         else c(file.path(bin, "python"), "-I", "run_one.py")
  args <- c(cmd, out, id, cfg$impl, cfg$n, cfg$k, cfg$seed, cfg$precision, if (nzchar(cfg$gemm)) cfg$gemm)
  time_file <- file.path(out, "tmp", paste0(id, ".time"))
  t0 <- Sys.time()
  timer <- if (is_mac) c("-l", "gtimeout") else c("-v", "timeout")
  status <- system2("/usr/bin/time", c(timer, "-k", "30", timeout_s, args),
                    stdout = time_file, stderr = time_file)
  wall <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  txt <- readLines(time_file, warn = FALSE)
  # BSD time: "<bytes>  maximum resident set size"; GNU time: "Maximum resident set size (kbytes): <kB>"
  max_rss_mb <- if (is_mac) {
    rss_line <- grep("maximum resident set size", txt, value = TRUE)
    if (length(rss_line)) as.numeric(sub("^\\s*(\\d+).*", "\\1", rss_line[1])) / 2^20 else NA
  } else {
    rss_line <- grep("Maximum resident set size", txt, value = TRUE)
    if (length(rss_line)) as.numeric(sub(".*:\\s*(\\d+).*", "\\1", rss_line[1])) / 2^10 else NA
  }
  meta_ok <- file.exists(file.path(out, "meta", paste0(id, ".json")))
  st <- if (status == 0 && meta_ok) "ok"
        else if (status %in% c(124, 137) && wall >= timeout_s) "timeout"
        else if (status == 137 || any(grepl("cannot allocate|MemoryError", txt))) "oom"
        else "error"
  err <- if (st == "ok") "" else gsub("[\r\n,]", " ", paste(tail(txt[!grepl("^\\s+\\d", txt)], 3), collapse = " "))
  if (st %in% c("timeout", "oom")) failed <- c(failed, paste(cfg$variant, cfg$k))
  append_csv(cbind(row, process_wall_s = wall, max_rss_mb = max_rss_mb, status = st, error_msg = err), raw_file)
  log("%-32s %-7s %8.1f s  rss %6.0f MB", id, st, wall, max_rss_mb)
}
env <- readRDS(env_file)
env$finished <- Sys.time()
saveRDS(env, env_file)
log("finished")
