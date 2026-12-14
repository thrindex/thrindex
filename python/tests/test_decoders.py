"""Decoders: one scoring rule for the loss, the prediction, and the accuracy."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from thrindex.encoders import direct
from thrindex.train import (
    DECODERS,
    accuracy,
    count_correct,
    count_loss,
    count_silent,
    decoder_loss,
    max_membrane_loss,
    predict,
    rate_loss,
    scores,
)


def _spikes() -> torch.Tensor:
    # T=4, batch=3, classes=2. Sample 0 → class 1; sample 1 silent; sample 2 → class 0.
    out = torch.zeros(4, 3, 2)
    out[:3, 0, 1] = 1.0
    out[0, 0, 0] = 1.0
    out[:, 2, 0] = 1.0
    return out


def test_scores_are_mean_sum_and_max_over_time() -> None:
    out = torch.tensor([[[0.0, 2.0]], [[4.0, -1.0]]])  # T=2, batch=1, classes=2
    assert scores(out, "rate").tolist() == [[2.0, 0.5]]
    assert scores(out, "count").tolist() == [[4.0, 1.0]]
    assert scores(out, "max_membrane").tolist() == [[4.0, 2.0]]
    with pytest.raises(ValueError, match="decoder must be one of"):
        scores(out, "last")


def test_every_loss_is_cross_entropy_on_its_decoder_scores() -> None:
    out = torch.randn(5, 4, 3)
    labels = torch.tensor([0, 1, 2, 1])
    for decoder in DECODERS:
        expected = F.cross_entropy(scores(out, decoder), labels)
        assert torch.equal(decoder_loss(out, labels, decoder), expected)
    assert torch.equal(rate_loss(out, labels), decoder_loss(out, labels, "rate"))
    assert torch.equal(count_loss(out, labels), decoder_loss(out, labels, "count"))
    assert torch.equal(max_membrane_loss(out, labels), decoder_loss(out, labels, "max_membrane"))


def test_prediction_and_accuracy_use_the_same_decoder_and_skip_no_prediction() -> None:
    out = _spikes()
    labels = torch.tensor([1, 0, 0])
    for decoder in ("rate", "count"):
        assert predict(out, decoder).tolist() == [1, -1, 0]
        assert count_silent(out, decoder) == 1
        assert count_correct(out, labels, decoder) == 2  # the silent class-0 sample is not correct
        assert accuracy(out, labels, decoder) == pytest.approx(2 / 3)


def test_max_membrane_reads_the_peak_not_the_mean() -> None:
    # Class 0 has the higher mean; class 1 the higher peak.
    membrane = torch.tensor([[[1.0, 0.0]], [[1.0, 3.0]], [[1.0, -2.0]]])
    assert predict(membrane, "rate").tolist() == [0]
    assert predict(membrane, "max_membrane").tolist() == [1]
    assert count_correct(membrane, torch.tensor([1]), "max_membrane") == 1


def test_default_decoder_is_rate_for_existing_callers() -> None:
    out = _spikes()
    labels = torch.tensor([1, 0, 0])
    assert count_correct(out, labels) == count_correct(out, labels, "rate")
    assert accuracy(out, labels) == accuracy(out, labels, "rate")
    assert count_silent(out) == count_silent(out, "rate")


def test_direct_encoder_repeats_the_value_unchanged() -> None:
    x = torch.tensor([[0.0, 0.25, 1.7, -0.5]])
    encoded = direct(x, T=3)
    assert encoded.shape == (3, 1, 4)
    assert all(torch.equal(encoded[t], x) for t in range(3))
    encoded[0, 0, 0] = 9.0
    assert x[0, 0] == 0.0, "the encoded tensor is a copy, not a view of the input"
    with pytest.raises(ValueError, match="at least 1"):
        direct(x, T=0)
