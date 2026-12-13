#!/bin/sh
# Clone the other e-means implementations at the commits the article used, into src/.
# Usage (from scripts_vignettes/impl-benchmark): sh fetch-sources.sh
set -eu
COATLESS_REF=${COATLESS_REF:-a67ceee6a8d7dc620eab03047fe6265bdf6ea0a5}
RUST_REF=${RUST_REF:-3ddab0edd56ec895e6a1806b35f652a832d88f18}
FAISS_REF=${FAISS_REF:-fc1095a9314f892938bf83f59e7ac966b5095def}
mkdir -p src
clone() {  # clone <url> <dir> <ref>
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q origin "$3"
  git -C "$2" checkout -q "$3"
}
clone https://github.com/coatless-rpkg/emeans src/coatless-emeans "$COATLESS_REF"
clone https://github.com/samhvw8/emeans src/rust-emeans "$RUST_REF"
# faiss: only contrib/e_means is needed (run_one.py adds src/faiss/contrib to sys.path)
if [ ! -d src/faiss/.git ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/facebookresearch/faiss src/faiss
  git -C src/faiss sparse-checkout set contrib/e_means
fi
git -C src/faiss checkout -q "$FAISS_REF"
echo "sources ready in src/"
