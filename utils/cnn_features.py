"""Features for refitting a small classification layer on each original CNN."""

import numpy as np


def cnn_features(probs, pooled):
    """Keep spatially pooled features and the network's evidence for each dish."""
    pooled = np.sqrt(np.maximum(pooled, 0))
    pooled = pooled / np.maximum(1e-10, np.linalg.norm(pooled, axis=-1, keepdims=True))
    return np.concatenate([pooled, np.sqrt(probs), np.log(np.maximum(probs, 1e-12))], axis=-1)
