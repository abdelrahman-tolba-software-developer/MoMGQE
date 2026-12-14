"""Packed-window dataset and batch iterator for MoMGQE (docs/03 §4).

:class:`PackedDataset` turns a flat token stream into ``[N, T]`` input/target window tensors
once, then serves batches. The batch order for each epoch is seeded from
``(run_seed, epoch)`` via :func:`momgqe.utils.seeding.sampler_seed` so that (docs/03 §4.4):

* each epoch shuffles differently;
* the order is IDENTICAL across variants A/B/C for the same run seed (the comparison is
  confounded if the variants see different data order);
* a resumed run reproduces the remaining order by replaying the epoch counter.

Batches are returned as CPU ``long`` tensors; :meth:`momgqe.training.loop.Trainer.training_step`
moves them to the training device. The default ``drop_last=True`` keeps every batch exactly
``B`` sequences so the global token batch stays constant, matching the token-budget analysis of
docs/07 §12.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import torch
from torch import Tensor

from momgqe.data.packing import make_windows
from momgqe.utils.seeding import sampler_seed

__all__ = ["PackedDataset"]


class PackedDataset:
    """Causal next-token windows over a packed token stream."""

    def __init__(self, stream: np.ndarray, seq_len: int) -> None:
        """Build the window tensors from a flat token stream.

        Args:
            stream: 1-D token id array, e.g. loaded by
                :func:`momgqe.data.packing.load_token_array`.
            seq_len: Context length ``T``.

        Raises:
            ValueError: If ``seq_len`` is not positive or the stream yields zero windows.
        """
        if seq_len <= 0:
            raise ValueError(f"seq_len MUST be positive, got {seq_len}")
        inputs, targets = make_windows(np.asarray(stream), seq_len)
        if inputs.shape[0] == 0:
            raise ValueError(
                f"the stream is too short to fill one window of T+1={seq_len + 1} tokens "
                f"(got {int(np.asarray(stream).shape[0])} tokens)"
            )
        self.seq_len = int(seq_len)
        self.num_windows = int(inputs.shape[0])
        self.inputs = torch.from_numpy(inputs).to(torch.long)
        self.targets = torch.from_numpy(targets).to(torch.long)

    def __len__(self) -> int:
        """Return the number of available windows.

        Returns:
            ``N``, the window count.
        """
        return self.num_windows

    def batch(self, indices: Tensor) -> Tuple[Tensor, Tensor]:
        """Gather one batch by window indices.

        Args:
            indices: Long tensor of window indices ``[B]``.

        Returns:
            ``(inputs, targets)``, each ``[B, T]``.
        """
        return self.inputs[indices], self.targets[indices]

    def iter_batches(
        self,
        batch_size: int,
        run_seed: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        max_batches: int | None = None,
    ) -> Iterator[Tuple[Tensor, Tensor]]:
        """Yield ``(inputs, targets)`` batches, reshuffling each epoch (infinite by default).

        Args:
            batch_size: Sequences per micro-batch ``B``.
            run_seed: The run seed combined with the epoch index for the sampler order.
            shuffle: Whether to shuffle windows each epoch (sequential when ``False``).
            drop_last: Whether to drop a trailing partial batch.
            max_batches: Optional cap on total batches yielded (else the iterator is infinite
                across epochs).

        Yields:
            ``(inputs, targets)`` CPU long tensors of shape ``[B, T]``.

        Raises:
            ValueError: If ``batch_size`` is not positive.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size MUST be positive, got {batch_size}")
        emitted = 0
        epoch = 0
        generator = torch.Generator()
        while max_batches is None or emitted < max_batches:
            if shuffle:
                seed = sampler_seed(run_seed, epoch)
                generator.manual_seed(seed % (2**63 - 1))
                order = torch.randperm(self.num_windows, generator=generator)
            else:
                order = torch.arange(self.num_windows)
            for start in range(0, self.num_windows, batch_size):
                idx = order[start : start + batch_size]
                if drop_last and idx.numel() < batch_size:
                    continue
                yield self.inputs[idx], self.targets[idx]
                emitted += 1
                if max_batches is not None and emitted >= max_batches:
                    return
            epoch += 1
