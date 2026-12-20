"""FRN · E10 weighted mixture index, in its own module so data-loader worker processes can pickle it.

01.12.2026: defined inside train_frn_jax.py it lived in `__main__`, which runpy replaces with openpi's
train.py, so pickling failed ("attribute lookup _WeightedIndex on __main__ failed").
"""

import numpy as np
import torch


class WeightedIndex(torch.utils.data.Dataset):
    """A fixed, seeded index list over a ConcatDataset that follows the given weights."""

    def __init__(self, concat, sizes, weights, length, seed=0):
        rng = np.random.default_rng(seed)
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        counts = np.floor(np.asarray(weights) / sum(weights) * length).astype(int)
        parts = [offsets[i] + rng.integers(0, sizes[i], counts[i]) for i in range(len(sizes))]
        self.idx = rng.permutation(np.concatenate(parts))
        self.concat = concat

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.concat[int(self.idx[i])]
