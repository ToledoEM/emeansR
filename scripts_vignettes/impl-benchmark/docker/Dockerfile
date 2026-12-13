# All five e-means implementations in pixi environments, plus the benchmark driver and collector.
# Build context: scripts_vignettes/impl-benchmark/docker after `sh build-context.sh` (see compose.yaml).
FROM ghcr.io/prefix-dev/pixi:0.86.0-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends time procps git ca-certificates xz-utils \
 && apt-get clean && rm -rf /var/lib/apt/lists/*

ARG EMEANSR_GIT=unknown
ARG COATLESS_REF=a67ceee6a8d7dc620eab03047fe6265bdf6ea0a5
ARG RUST_REF=3ddab0edd56ec895e6a1806b35f652a832d88f18
ARG BENCH_IMAGE=emeans-bench:0.1
ENV EMEANSR_GIT=${EMEANSR_GIT} BENCH_IMAGE=${BENCH_IMAGE}

# Same layout as the repository, so the scripts and pixi tasks run unchanged:
#   /work = emeansR source, /work/scripts_vignettes/impl-benchmark = benchmark
COPY ctx/emeansR.tar.gz /tmp/emeansR.tar.gz
RUN mkdir -p /work && tar -xzf /tmp/emeansR.tar.gz -C /work --strip-components=1 && rm /tmp/emeansR.tar.gz
COPY ctx/impl /work/scripts_vignettes/impl-benchmark
WORKDIR /work/scripts_vignettes/impl-benchmark

ARG FAISS_REF=fc1095a9314f892938bf83f59e7ac966b5095def
RUN COATLESS_REF=${COATLESS_REF} RUST_REF=${RUST_REF} FAISS_REF=${FAISS_REF} sh fetch-sources.sh
ENV COATLESS_GIT=${COATLESS_REF} RUST_GIT=${RUST_REF} FAISS_GIT=${FAISS_REF}

RUN pixi install --locked --all
RUN for e in emeansr cran coatless faiss rust collect; do pixi run --frozen -e $e install || exit 1; done
RUN for e in emeansr cran coatless faiss rust; do pixi run --frozen -e $e smoke || exit 1; done

COPY run-all.sh /usr/local/bin/run-all.sh
ENTRYPOINT ["/usr/local/bin/run-all.sh"]
