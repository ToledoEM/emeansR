"""Fit ONE configuration with a Python implementation, in a fresh process inside its pixi environment.

Usage: python -I run_one.py <out_dir> <run_id> <impl> <n> <k> <seed> <precision>
  impl: faiss | rust   (both train in float32)
Writes the same files as run_one.R: labels (int32, 1-based), centers (float64, k x d row-major), meta JSON.
"""
import json
import os
import platform
import resource
import sys
import time

import numpy as np

out, run_id, impl = sys.argv[1], sys.argv[2], sys.argv[3]
n, k, seed = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
precision = sys.argv[7]
d = 784
nepochs = 5
here = os.path.dirname(os.path.abspath(__file__))

x = np.fromfile(os.path.join(here, "data", f"n{n}_f32.bin"), dtype=np.float32).reshape(n, d)
if impl == "faiss":
    sys.path.insert(0, os.path.join(here, "src", "faiss", "contrib"))
    import faiss
    from e_means import NumpyEmeans
    version = faiss.__version__
elif impl == "rust":
    import importlib.metadata
    import emeans
    version = importlib.metadata.version("emeans")
else:
    raise SystemExit("unknown impl " + impl)


def rss_mb():
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux
    scale = 2**20 if sys.platform == "darwin" else 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


rss_before_mb = rss_mb()
r0 = resource.getrusage(resource.RUSAGE_SELF)
t0 = time.perf_counter()
if impl == "faiss":
    em = NumpyEmeans(d, k, nepochs=nepochs, seed=seed)
    centroids, _ = em.train(x)
    t1 = time.perf_counter()
    dist, labels = em.assign(x)
    rec = em.recipe
    recipe = dict(batch_size=rec.get("batch_size"), alpha0=rec.get("alpha0"), total_steps=rec.get("total_steps"))
else:
    tr = emeans.train(x, k, seed=seed, nepochs=nepochs, backend="cpu")
    centroids = tr.centroids.numpy()
    t1 = time.perf_counter()
    a = emeans.assign(x, centroids, backend="cpu")
    labels, dist = a.labels.numpy(), a.scores.numpy()
    recipe = dict(batch_size=None, alpha0=None, total_steps=None)
t2 = time.perf_counter()
r1 = resource.getrusage(resource.RUSAGE_SELF)

labels = np.asarray(labels).reshape(-1).astype(np.int32) + 1
centroids = np.asarray(centroids, dtype=np.float64).reshape(-1, d)
for dd in ("labels", "centers", "meta"):
    os.makedirs(os.path.join(out, dd), exist_ok=True)
labels.tofile(os.path.join(out, "labels", run_id + ".bin"))
centroids.tofile(os.path.join(out, "centers", run_id + ".bin"))
meta = dict(
    run_id=run_id, impl=impl, package="faiss contrib/e_means" if impl == "faiss" else "emeans (Rust)",
    version=version, language="Python", python=platform.python_version(), numpy=np.__version__,
    n=n, d=d, k=k, seed=seed, precision=precision, nepochs=nepochs,
    fit_s=t1 - t0, assign_s=t2 - t1, total_s=t2 - t0,
    user_s=r1.ru_utime - r0.ru_utime, sys_s=r1.ru_stime - r0.ru_stime, rss_before_mb=rss_before_mb,
    reported_obj=float(np.mean(np.asarray(dist, dtype=np.float64))),
    n_centers=int(centroids.shape[0]), **recipe,
)
with open(os.path.join(out, "meta", run_id + ".json"), "w") as f:
    json.dump(meta, f, default=lambda o: o.item())
