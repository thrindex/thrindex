"""Spike datasets.

Loaders return tensors. They do not train. SHD and SSC are read from the
Heidelberg ``.h5`` files; SSC is also opened one recording at a time, because
its train split does not fit in memory as one tensor. The event-camera sets are
read through ``tonic``. Both need an optional install::

    pip install "thrindex[datasets]"

The base ``pip install thrindex`` stays limited to PyTorch.
"""

from thrindex.datasets.events import load_cifar10_dvs, load_dvs_gesture, load_nmnist
from thrindex.datasets.shd import bin_shd_units, load_shd
from thrindex.datasets.ssc import SSC_SPLITS, HeidelbergSplit, load_ssc, open_ssc
from thrindex.datasets.types import SpikeDataset

__all__ = [
    "SSC_SPLITS",
    "HeidelbergSplit",
    "SpikeDataset",
    "bin_shd_units",
    "load_cifar10_dvs",
    "load_dvs_gesture",
    "load_nmnist",
    "load_shd",
    "load_ssc",
    "open_ssc",
]
