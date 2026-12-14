"""Training utilities for spiking neural networks.

Provides loss functions and helpers that plug into standard PyTorch training loops.

A *decoder* turns a network's output ``[T, batch, n_classes]`` into one score
per class.  The loss is cross-entropy on those scores, and the prediction is
their argmax, so a model is trained and scored by the same rule:

- ``"rate"``: mean over time — the spike rate, or the mean membrane of an ``LI`` readout;
- ``"count"``: sum over time — the spike count (Eshraghian et al., 2023);
- ``"max_membrane"``: maximum over time — for an ``LI`` readout's membrane
  (Cramer et al., 2020; Zenke & Vogels, 2021).

A sample whose scores are all zero carries no information — for spikes, the
output was silent — and has no prediction: it is never counted as correct,
whatever its label.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "DECODERS",
    "accuracy",
    "count_correct",
    "count_loss",
    "count_silent",
    "decoder_loss",
    "max_membrane_loss",
    "predict",
    "rate_loss",
    "scores",
]

DECODERS: tuple[str, ...] = ("rate", "count", "max_membrane")


def scores(output: Tensor, decoder: str = "rate") -> Tensor:
    """Per-class scores ``[batch, n_classes]`` from an output ``[T, batch, n_classes]``.

    This is the one place a decoder is defined. Losses, predictions, and the
    accuracy all call it.
    """
    if decoder == "rate":
        return output.mean(dim=0)
    if decoder == "count":
        return output.sum(dim=0)
    if decoder == "max_membrane":
        return output.max(dim=0).values
    raise ValueError(f"decoder must be one of {DECODERS}, got {decoder!r}.")


def _no_prediction(class_scores: Tensor) -> Tensor:
    """True where every class score is zero: argmax would return class 0 for no reason."""
    return (class_scores == 0).all(dim=1)


def decoder_loss(output: Tensor, labels: Tensor, decoder: str = "rate") -> Tensor:
    """Cross-entropy on the decoder's scores, treated as unnormalized logits.

    Parameters
    ----------
    output:
        Network output, shape ``[T, batch, n_classes]``: spikes, or the
        membrane potential of an ``LI`` readout.
    labels:
        Ground-truth class indices, shape ``[batch]``.
    decoder:
        One of :data:`DECODERS`.
    """
    return F.cross_entropy(scores(output, decoder), labels)


def rate_loss(spikes: Tensor, labels: Tensor) -> Tensor:
    """Cross-entropy loss on mean firing rates over time.

    The spike tensor is averaged over the time dimension to produce a per-sample
    firing rate for each output class.  Standard cross-entropy is then applied,
    treating the rates as unnormalized logits.

    This is the standard training objective for rate-coded SNN classifiers and
    matches the reference in:

        Eshraghian et al. (2023). "Training Spiking Neural Networks Using
        Lessons From Deep Learning." Proc. IEEE, 111(9), 1016–1054.
        DOI: 10.1109/JPROC.2023.3308088

    Parameters
    ----------
    spikes:
        Output spike tensor, shape ``[T, batch, n_classes]``.
    labels:
        Ground-truth class indices, shape ``[batch]``.

    Returns
    -------
    Tensor
        Scalar cross-entropy loss, differentiable with respect to ``spikes``.
    """
    return decoder_loss(spikes, labels, "rate")


def count_loss(spikes: Tensor, labels: Tensor) -> Tensor:
    """Cross-entropy on spike counts over time (the ``"count"`` decoder).

    The same argmax as the rate decoder, with logits ``T`` times larger, so the
    softmax is sharper and the gradient favours a clear margin in spike count.
    """
    return decoder_loss(spikes, labels, "count")


def max_membrane_loss(membrane: Tensor, labels: Tensor) -> Tensor:
    """Cross-entropy on each class's maximum membrane over time (``"max_membrane"``).

    ``membrane`` is the output of an ``LI`` readout, shape ``[T, batch, n_classes]``.
    """
    return decoder_loss(membrane, labels, "max_membrane")


def predict(output: Tensor, decoder: str = "rate") -> Tensor:
    """Predicted class per sample, ``[batch]``; ``-1`` where there is no prediction."""
    class_scores = scores(output, decoder)
    predictions = class_scores.argmax(dim=1)
    return torch.where(_no_prediction(class_scores), torch.full_like(predictions, -1), predictions)


def count_silent(spikes: Tensor, decoder: str = "rate") -> int:
    """How many samples have no prediction: every class score is zero.

    For spikes under ``"rate"`` or ``"count"``, these are the samples where no
    output neuron spiked.

    Parameters
    ----------
    spikes:
        Network output, shape ``[T, batch, n_classes]``.
    decoder:
        One of :data:`DECODERS`.
    """
    return int(_no_prediction(scores(spikes, decoder)).sum().item())


def count_correct(spikes: Tensor, labels: Tensor, decoder: str = "rate") -> int:
    """How many samples the decoder classifies correctly.

    The predicted class is the highest-scoring output under ``decoder``
    (default: the mean firing rate over ``T``). A sample with no prediction is
    never counted as correct, including when the true label is 0.

    This is the count :func:`accuracy` turns into a fraction, so a
    training loop and the desktop app add the same samples.

    Parameters
    ----------
    spikes:
        Network output, shape ``[T, batch, n_classes]``.
    labels:
        Ground-truth class indices, shape ``[batch]``.
    decoder:
        One of :data:`DECODERS`.
    """
    predictions = predict(spikes, decoder)
    return int((predictions == labels.to(predictions.device)).sum().item())


def accuracy(spikes: Tensor, labels: Tensor, decoder: str = "rate") -> float:
    """Classification accuracy: fraction of correct predictions.

    The predicted class for each sample is the highest-scoring output under
    ``decoder`` (default: rate decoding, argmax of the spike count over ``T``).
    Samples with no prediction are incorrect for every label — they are not class 0.

    Parameters
    ----------
    spikes:
        Network output, shape ``[T, batch, n_classes]``.
    labels:
        Ground-truth class indices, shape ``[batch]``.
    decoder:
        One of :data:`DECODERS`.

    Returns
    -------
    float
        Accuracy in ``[0.0, 1.0]``, the count from :func:`count_correct`
        divided by the number of samples. Not differentiable — use
        :func:`decoder_loss` for the training objective. An empty batch is NaN.

    Example
    -------
    ::

        spikes = model(encoded_input)                    # [T, batch, n_classes]
        loss = rate_loss(spikes, labels)
        acc = accuracy(spikes, labels)                   # e.g. 0.924
        print(f"loss={loss.item():.4f}  acc={acc:.3f}")
    """
    total = int(labels.shape[0])
    if total == 0:
        return float("nan")
    return count_correct(spikes, labels, decoder) / total
