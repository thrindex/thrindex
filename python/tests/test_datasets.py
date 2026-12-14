"""Binning that does not download a dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from thrindex.datasets import bin_shd_units, load_shd
from thrindex.datasets.events import load_cifar10_dvs, tonic_frame_to_torch


def test_shd_bin_places_a_spike_in_the_right_channel() -> None:
    # 1.4 s across 10 bins → bin width 0.14 s. t=0.14 is the start of bin 1.
    frame = bin_shd_units(
        torch.tensor([0.14]),
        torch.tensor([3]),
        timesteps=10,
        n_units=8,
        max_time_s=1.4,
    )
    assert frame.shape == (10, 8)
    assert frame[1, 3].item() == 1.0
    assert frame.sum().item() == 1.0


def test_shd_bin_clips_a_spike_past_the_window() -> None:
    frame = bin_shd_units(
        torch.tensor([5.0]),
        torch.tensor([0]),
        timesteps=4,
        n_units=2,
    )
    assert frame[3, 0].item() == 1.0


def test_load_shd_reads_the_hdf5_layout(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    import numpy as np  # pyright: ignore[reportMissingImports]

    path = tmp_path / "shd_train.h5"
    times = [np.array([0.0, 0.14], dtype=np.float32), np.array([], dtype=np.float32)]
    units = [np.array([3, 3], dtype=np.int64), np.array([], dtype=np.int64)]
    with h5py.File(path, "w") as handle:
        time_type = h5py.vlen_dtype(np.float32)
        unit_type = h5py.vlen_dtype(np.int64)
        handle.create_dataset("spikes/times", data=times, dtype=time_type)
        handle.create_dataset("spikes/units", data=units, dtype=unit_type)
        handle.create_dataset("labels", data=np.array([4, 1], dtype=np.int64))

    loaded = load_shd(tmp_path, "train", timesteps=10, n_units=8, max_time_s=1.4)
    assert loaded.split == "train"
    assert loaded.labels.tolist() == [4, 1]
    assert loaded.spikes.shape == (2, 10, 8)
    assert loaded.spikes[0, 0, 3].item() == 1.0
    assert loaded.spikes[0, 1, 3].item() == 1.0
    assert loaded.spikes[1].sum().item() == 0.0


def _heidelberg_file(
    path: Path,
    times: list[list[float]],
    units: list[list[int]],
    labels: list[int],
    keys: list[bytes] | None = None,
) -> None:
    h5py = pytest.importorskip("h5py")
    import numpy as np  # pyright: ignore[reportMissingImports]

    def ragged(rows: list[list[float]] | list[list[int]], dtype: Any) -> Any:
        out = np.empty(len(rows), dtype=object)
        for i, row in enumerate(rows):
            out[i] = np.asarray(row, dtype=dtype)
        return out

    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "spikes/times", data=ragged(times, np.float16), dtype=h5py.vlen_dtype(np.float16)
        )
        handle.create_dataset(
            "spikes/units", data=ragged(units, np.uint16), dtype=h5py.vlen_dtype(np.uint16)
        )
        handle.create_dataset("labels", data=np.array(labels, dtype=np.uint16))
        if keys is not None:
            handle.create_dataset("extra/keys", data=np.array(keys, dtype="S8"))


def test_open_ssc_reads_one_recording_at_a_time_over_one_second(tmp_path: Path) -> None:
    from thrindex.datasets import open_ssc

    # The published files store float16 times and uint16 units; the window is 1 s.
    _heidelberg_file(
        tmp_path / "ssc_valid.h5",
        times=[[0.0, 0.5, 0.999], []],
        units=[[3, 3, 7], []],
        labels=[34, 0],
        keys=[b"zero", b"one"],
    )
    with open_ssc(tmp_path, "valid", timesteps=10, n_units=8) as view:
        assert len(view) == 2
        frame, label = view.at(0)
        assert label == 34
        assert frame.shape == (10, 8)
        # 0.5 s of a 1 s window in 10 bins is bin 5; 0.999 s is the last bin.
        assert frame[0, 3].item() == 1.0 and frame[5, 3].item() == 1.0 and frame[9, 7].item() == 1.0
        assert frame.sum().item() == 3.0
        assert view.at(1)[0].sum().item() == 0.0
        assert view.class_names() == ["zero", "one"]
        assert (view.event_count(0), view.event_count(1)) == (3, 0)


def test_load_ssc_stacks_a_split_and_names_it(tmp_path: Path) -> None:
    from thrindex.datasets import load_ssc

    _heidelberg_file(
        tmp_path / "ssc_test.h5", times=[[0.25], [0.75]], units=[[1], [2]], labels=[5, 6]
    )
    loaded = load_ssc(tmp_path, "test", timesteps=4, n_units=4)
    assert loaded.split == "test" and loaded.source == "ssc"
    assert loaded.spikes.shape == (2, 4, 4)
    assert loaded.labels.tolist() == [5, 6]
    assert loaded.spikes[0, 1, 1].item() == 1.0 and loaded.spikes[1, 3, 2].item() == 1.0


def test_ssc_refuses_a_split_the_publisher_does_not_ship(tmp_path: Path) -> None:
    from thrindex.datasets import open_ssc

    with pytest.raises(ValueError, match="valid"):
        open_ssc(tmp_path, "validation")


def test_ssc_discards_a_download_that_does_not_match_the_md5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    import thrindex.datasets.ssc as ssc

    def fake_retrieve(url: str, dest: Path) -> None:
        Path(dest).write_bytes(b"not the archive")

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_retrieve)
    with pytest.raises(RuntimeError, match="MD5"):
        ssc.ensure_ssc(tmp_path, "valid")
    assert list(tmp_path.iterdir()) == []


def test_ssc_unpacks_a_verified_archive_and_removes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip
    import hashlib
    import urllib.request

    import thrindex.datasets.ssc as ssc

    source = tmp_path / "source.h5"
    _heidelberg_file(source, times=[[0.1]], units=[[0]], labels=[1])
    archive = gzip.compress(source.read_bytes())
    monkeypatch.setitem(ssc.SSC_MD5, "valid", hashlib.md5(archive).hexdigest())
    def fake_retrieve(url: str, dest: Path) -> None:
        Path(dest).write_bytes(archive)

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_retrieve)
    root = tmp_path / "root"
    path = ssc.ensure_ssc(root, "valid")
    assert path == root / "ssc_valid.h5" and path.read_bytes() == source.read_bytes()
    assert sorted(p.name for p in root.iterdir()) == ["ssc_valid.h5"]


def test_tonic_frame_swaps_width_and_height() -> None:
    # ToFrame layout is (T, C, W, H). A 2-wide, 3-tall image.
    frame = torch.arange(6, dtype=torch.float32).reshape(1, 1, 2, 3)
    out = tonic_frame_to_torch(frame)
    assert out.shape == (1, 1, 3, 2)
    assert out[0, 0, 1, 0].item() == frame[0, 0, 0, 1].item()


def test_cifar10_dvs_refuses_a_fake_split() -> None:
    with pytest.raises(ValueError, match="all"):
        load_cifar10_dvs("/tmp/does-not-download", split="train")
