"""Event-camera datasets via tonic.

N-MNIST and DVS Gesture have a published train/test cut. CIFAR10-DVS does not:
tonic ships the whole set, and :func:`load_cifar10_dvs` only accepts
``split="all"``. Frames are ``[N, T, C, H, W]`` so a convolution can read them.
A dense model flattens the last three axes.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from thrindex.datasets.types import SpikeDataset

__all__ = ["load_cifar10_dvs", "load_dvs_gesture", "load_nmnist"]


def load_nmnist(
    root: str | Path,
    split: str = "train",
    *,
    timesteps: int = 20,
) -> SpikeDataset:
    """N-MNIST, Orchard et al. 2015. Sensor ``(34, 34, 2)``."""
    return _materialize("nmnist", root, split, timesteps=timesteps)


def load_dvs_gesture(
    root: str | Path,
    split: str = "train",
    *,
    timesteps: int = 20,
) -> SpikeDataset:
    """DVS Gesture, Amir et al. 2017. Sensor ``(128, 128, 2)``."""
    return _materialize("dvs_gesture", root, split, timesteps=timesteps)


def load_cifar10_dvs(
    root: str | Path,
    split: str = "all",
    *,
    timesteps: int = 20,
) -> SpikeDataset:
    """CIFAR10-DVS, Li et al. 2017. Sensor ``(128, 128, 2)``.

    There is no official train/test split in the tonic distribution.
    ``split`` must be ``"all"``.
    """
    if split != "all":
        raise ValueError(
            f"split={split!r} is not a CIFAR10-DVS split. "
            "The published files have no train/test cut; use split='all' and "
            "hold out rows yourself."
        )
    return _materialize("cifar10_dvs", root, split, timesteps=timesteps)


def tonic_frame_to_torch(sample: Tensor) -> Tensor:
    """Turn a tonic ``ToFrame`` array into ``[T, C, H, W]``.

    ``ToFrame`` documents its layout as ``(time, polarity, x, y)``.
    ``sensor_size`` is ``(x, y, p)``. ``snn.Conv2d`` reads ``(batch, channel, height, width)``,
    so x and y are swapped here. Values above 1 are clamped: several events in
    one bin are one spike, which is what the event-camera template trained with.
    """
    if sample.ndim != 4:
        raise RuntimeError(
            f"tonic frame has shape {tuple(sample.shape)}; expected [T, C, W, H]"
        )
    return sample.clamp(0.0, 1.0).permute(0, 1, 3, 2).contiguous()


class EventCameraSplit:
    """One tonic split, read one recording at a time.

    ``at`` returns ``([T, C, H, W], label)``. Nothing here stacks the split.
    """

    def __init__(self, dataset: Any, *, timesteps: int) -> None:
        self._dataset = dataset
        self.timesteps = timesteps

    def __len__(self) -> int:
        return len(self._dataset)

    def at(self, index: int) -> tuple[Tensor, int]:
        sample, label = self._dataset[index]
        frame = tonic_frame_to_torch(torch.as_tensor(sample, dtype=torch.float32))
        return frame, int(label)

    def close(self) -> None:
        return None


_CAMERA = {
    "nmnist": "NMNIST",
    "dvs_gesture": "DVSGesture",
    "cifar10_dvs": "CIFAR10DVS",
}


def open_event_camera(
    kind: str,
    root: str | Path,
    split: str,
    *,
    timesteps: int,
) -> EventCameraSplit:
    """Open one event-camera split without stacking its frames."""
    class_name = _CAMERA.get(kind)
    if class_name is None:
        raise ValueError(f"kind={kind!r} is not an event-camera dataset")
    if timesteps < 1:
        raise ValueError(f"timesteps={timesteps} must be at least 1")
    try:
        import tonic.datasets as datasets  # pyright: ignore[reportMissingImports]
        import tonic.transforms as transforms  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "tonic is required for event-camera datasets. "
            "Install it with: pip install 'thrindex[datasets]'"
        ) from exc

    dataset_cls = getattr(datasets, class_name)
    sensor = tuple(dataset_cls.sensor_size)
    frame = transforms.ToFrame(sensor_size=sensor, n_time_bins=timesteps)
    kwargs: dict[str, Any] = {"save_to": str(root), "transform": frame}
    if "train" in inspect.signature(dataset_cls.__init__).parameters:
        if split not in ("train", "test"):
            raise ValueError(f"split={split!r} must be 'train' or 'test' for {class_name}")
        kwargs["train"] = split == "train"
    elif split != "all":
        raise ValueError(f"split={split!r} is not a split of {class_name}; use 'all'")
    return EventCameraSplit(dataset_cls(**kwargs), timesteps=timesteps)


def _materialize(kind: str, root: str | Path, split: str, *, timesteps: int) -> SpikeDataset:
    view = open_event_camera(kind, root, split, timesteps=timesteps)
    if len(view) == 0:
        dataset_cls_name = _CAMERA[kind]
        import tonic.datasets as datasets  # pyright: ignore[reportMissingImports]

        sensor = tuple(getattr(datasets, dataset_cls_name).sensor_size)
        spikes = torch.zeros(0, timesteps, sensor[2], sensor[1], sensor[0])
        labels: Tensor = torch.zeros(0, dtype=torch.long)
    else:
        frames = []
        label_values = []
        for index in range(len(view)):
            frame, label = view.at(index)
            frames.append(frame)
            label_values.append(label)
        spikes = torch.stack(frames, dim=0)
        labels = torch.tensor(label_values, dtype=torch.long)
    return SpikeDataset(
        spikes=spikes,
        labels=labels,
        split=split,
        timesteps=timesteps,
        source=kind,
    )
