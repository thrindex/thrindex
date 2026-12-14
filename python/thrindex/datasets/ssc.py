"""Spiking Speech Commands.

Google Speech Commands v0.02 passed through the same 700-channel cochlea model
as SHD (Cramer et al. 2020, doi:10.1109/TNNLS.2020.3044364). 35 words, and the
publisher's three partitions: 75,466 train, 9,981 valid, and 20,382 test
recordings, cut by Speech Commands' own hashing function. Every recording lies
within 1 s. The files are released by the Zenke lab under CC BY 4.0.

A train split binned at T = 100 would be about 21 GB of float32, so
:func:`open_ssc` reads one recording at a time; :func:`load_ssc` stacks a split
for code that wants a tensor and has the memory for it.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from thrindex.datasets.shd import bin_shd_units
from thrindex.datasets.types import SpikeDataset

__all__ = ["SSC_SPLITS", "HeidelbergSplit", "ensure_ssc", "load_ssc", "open_ssc"]

SSC_SPLITS = ("train", "valid", "test")
_BASE = "https://zenkelab.org/datasets/ssc/"
# The publisher's md5sums.txt, for the .h5.gz files.
SSC_MD5 = {
    "train": "cc61f72a5a5b6d564a3cfdbc75dadcc5",
    "valid": "555645b13e15fe270fbfe39cb763f805",
    "test": "e3cf5aa4524459b8e5141b9b34a9e759",
}
SSC_URLS = {split: f"{_BASE}ssc_{split}.h5.gz" for split in SSC_SPLITS}
_N_UNITS = 700
_MAX_TIME_S = 1.0
_HDF5 = b"\x89HDF\r\n\x1a\n"


class HeidelbergSplit:
    """One partition of a Heidelberg spike file, read one recording at a time.

    ``at`` returns ``([T, n_units], label)``. The file stays open until
    :meth:`close`; nothing here stacks the split.
    """

    def __init__(
        self, path: str | Path, *, timesteps: int, n_units: int, max_time_s: float
    ) -> None:
        if timesteps < 1:
            raise ValueError(f"timesteps={timesteps} must be at least 1")
        try:
            import h5py  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise ImportError(
                "h5py is required to read SSC. Install it with: pip install 'thrindex[datasets]'"
            ) from exc
        self._handle: Any = h5py.File(path, "r")
        self._times = self._handle["spikes"]["times"]
        self._units = self._handle["spikes"]["units"]
        self._labels = self._handle["labels"]
        self.timesteps = timesteps
        self.n_units = n_units
        self.max_time_s = max_time_s

    def __len__(self) -> int:
        return int(self._labels.shape[0])

    def at(self, index: int) -> tuple[Tensor, int]:
        frame = bin_shd_units(
            torch.as_tensor(self._times[index], dtype=torch.float32),
            torch.as_tensor(self._units[index], dtype=torch.long),
            timesteps=self.timesteps,
            n_units=self.n_units,
            max_time_s=self.max_time_s,
        )
        return frame, int(self._labels[index])

    def event_count(self, index: int) -> int:
        """Spikes in recording ``index`` before binning; independent of T."""
        return int(len(self._times[index]))

    def class_names(self) -> list[str]:
        """``extra/keys``: the word for each label id, or an empty list when the file has none."""
        try:
            keys = self._handle["extra"]["keys"][()]
        except KeyError:
            return []
        return [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in keys]

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> HeidelbergSplit:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def open_ssc(
    root: str | Path,
    split: str = "train",
    *,
    timesteps: int = 100,
    max_time_s: float = _MAX_TIME_S,
    n_units: int = _N_UNITS,
) -> HeidelbergSplit:
    """Open one official SSC partition without stacking it.

    Parameters
    ----------
    root:
        Directory for the ``.h5`` files. A missing file is downloaded and
        checked against the publisher's MD5.
    split:
        ``"train"``, ``"valid"``, or ``"test"``.
    timesteps:
        Number of bins across ``max_time_s`` (1 s).
    """
    _check_split(split)
    return HeidelbergSplit(
        ensure_ssc(root, split), timesteps=timesteps, n_units=n_units, max_time_s=max_time_s
    )


def load_ssc(
    root: str | Path,
    split: str = "train",
    *,
    timesteps: int = 100,
    max_time_s: float = _MAX_TIME_S,
    n_units: int = _N_UNITS,
) -> SpikeDataset:
    """Load one official SSC partition as one tensor ``[N, T, 700]``.

    The train partition at T = 100 needs about 21 GB; use :func:`open_ssc`
    to read it one recording at a time.
    """
    with open_ssc(root, split, timesteps=timesteps, max_time_s=max_time_s, n_units=n_units) as view:
        frames = torch.zeros(len(view), timesteps, n_units)
        labels = torch.zeros(len(view), dtype=torch.long)
        for index in range(len(view)):
            frames[index], labels[index] = view.at(index)
    return SpikeDataset(
        spikes=frames, labels=labels, split=split, timesteps=timesteps, source="ssc"
    )


def ensure_ssc(root: str | Path, split: str) -> Path:
    """The path of ``ssc_<split>.h5`` under ``root``, downloading and verifying it when absent."""
    _check_split(split)
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ssc_{split}.h5"
    if _is_hdf5(path):
        return path
    gz_path = directory / f"ssc_{split}.h5.gz"
    partial = gz_path.with_name(gz_path.name + ".partial")
    urllib.request.urlretrieve(SSC_URLS[split], partial)  # noqa: S310 — the URL is a fixed table
    if _md5(partial) != SSC_MD5[split]:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"ssc_{split}.h5.gz does not match the publisher's MD5; the download was discarded."
        )
    os.replace(partial, gz_path)
    unpack_h5_gz(gz_path, path)
    return path


def unpack_h5_gz(gz_path: Path, h5_path: Path) -> None:
    """Stream a ``.h5.gz`` to ``.h5`` without holding it in memory, then delete the archive."""
    partial = h5_path.with_name(h5_path.name + ".partial")
    try:
        with gzip.open(gz_path, "rb") as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if not _is_hdf5(partial):
            raise RuntimeError(f"{gz_path.name} did not unpack to an HDF5 file.")
        os.replace(partial, h5_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    gz_path.unlink(missing_ok=True)


def _check_split(split: str) -> None:
    if split not in SSC_SPLITS:
        raise ValueError(f"split={split!r} is not an SSC split; use 'train', 'valid', or 'test'")


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_hdf5(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return handle.read(8) == _HDF5
