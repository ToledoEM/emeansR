#!/bin/sh
# Fill the Docker build context: the emeansR source tarball, the benchmark scripts and the MNIST data.
# Usage (from the repository root, after scripts_vignettes/mnist-benchmark/prepare.R):
#   sh scripts_vignettes/impl-benchmark/docker/build-context.sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
mkdir -p "$here/ctx/impl" "$here/data"
tmp=$(mktemp -d)
(cd "$tmp" && R CMD build --no-build-vignettes --no-manual "$root" >/dev/null && cp emeansR_*.tar.gz "$here/ctx/emeansR.tar.gz")
for f in pixi.toml pixi.lock fetch-sources.sh prepare.R run_one.R run_one.py driver.R collect.R smoke.R smoke.py; do
  cp "$root/scripts_vignettes/impl-benchmark/$f" "$here/ctx/impl/"
done
cp "$root/scripts_vignettes/mnist-benchmark/out/data/mnist.rds" "$root/scripts_vignettes/mnist-benchmark/out/data/subsets.rds" "$here/data/"
echo "EMEANSR_GIT=$(git -C "$root" rev-parse --short HEAD)" > "$here/.env"
echo "context ready in $here/ctx and $here/data"
