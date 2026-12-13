"""Smoke test: k = 10 on 1,000 random rows in the active pixi environment."""
import os
import sys
import time

import numpy as np

env = os.environ["PIXI_ENVIRONMENT_NAME"]
x = np.random.default_rng(1).random((1000, 784), dtype=np.float32)
t0 = time.perf_counter()
if env == "faiss":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "faiss", "contrib"))
    from e_means import NumpyEmeans
    em = NumpyEmeans(784, 10, nepochs=5, seed=1)
    c, _ = em.train(x)
    dist, labels = em.assign(x)
elif env == "rust":
    import emeans
    t = emeans.train(x, 10, seed=1, nepochs=5)
    a = emeans.assign(x, t.centroids)
    labels, dist = a.labels.numpy(), a.scores.numpy()
else:
    raise SystemExit("unknown environment " + env)
labels = np.asarray(labels).ravel()
print(f"{env}: {time.perf_counter() - t0:.2f} s, {len(np.unique(labels))} clusters, "
      f"mean dist {float(np.mean(dist)):.3f}")
