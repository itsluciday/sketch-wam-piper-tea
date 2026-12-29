"""Operational loading controls that preserve the original sampled batches."""
from itertools import islice

from torch.utils.data import BatchSampler


class ResumableBatchSampler(BatchSampler):
    """Skip checkpointed indices before any sample I/O, keeping full epoch length."""

    skip_batches = 0

    def __init__(self, sampler, batch_size, drop_last, accumulation_steps=1):
        super().__init__(sampler, batch_size, drop_last)
        self.accumulation_steps = int(accumulation_steps)

    def __len__(self):
        length = super().__len__()
        return length // self.accumulation_steps * self.accumulation_steps

    def __iter__(self):
        return islice(super().__iter__(), self.skip_batches, len(self))
