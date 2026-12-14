"""Leaky Integrate-and-Fire neuron module.

Design decisions are recorded in:
- ``adr/0004-lif-state-ownership.md``: why ``LIF`` is stateless and ``Sequential``
  owns the membrane tensors.
- ``adr/0005-lif-leak-discretization.md``: why alpha = exp(−dt / tau_mem) rather
  than the Euler approximation 1 − dt / tau_mem.

One ``LIF`` class covers the neuron variants the literature trains, each an
option that reduces exactly to the plain LIF when it is off:

- non-leaky integrate-and-fire: ``tau_mem=math.inf`` (alpha = 1);
- exponential synaptic current: ``tau_syn=...`` (the existing two-state LIF);
- alpha-shaped synaptic current: ``tau_syn=..., synapse="alpha"``;
- adaptive threshold (ALIF): ``tau_adapt=..., adapt=...``;
- recurrent connections: ``recurrent_size=n``;
- learnable membrane time constant and threshold: ``learn_tau_mem``, ``learn_threshold``.

:class:`~thrindex.snn.readout.LI` shares the membrane and synapse dynamics and
does not spike.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn as nn
from torch import Tensor

from thrindex.snn.surrogate import FastSigmoid

__all__ = ["LIF", "LIFState"]

SYNAPSES: Final[tuple[str, ...]] = ("exponential", "alpha")

# alpha = exp(-dt / tau) for tau = dt. A learnable alpha stays above it, so tau > dt.
_ALPHA_AT_DT: Final[float] = math.exp(-1.0)


@dataclass
class LIFState:
    """Recurrent state of a single ``LIF`` (or ``LI``) layer.

    Attributes
    ----------
    mem:
        Membrane potential, shape ``[batch, *]``.  Initialized to zeros by
        ``Sequential`` at the start of each forward call.
    syn:
        Synaptic current state: the current itself for an exponential synapse,
        the second (current) stage for an alpha synapse.  ``None`` without ``tau_syn``.
    syn_rise:
        First (rise) stage of an alpha synapse.  ``None`` otherwise.
    adapt:
        Threshold adaptation variable of an adaptive LIF.  ``None`` otherwise.
    spk:
        Spikes of the previous timestep, fed back by recurrent weights.  ``None``
        without recurrence.

    A field left ``None`` where the layer needs it is read as zeros, so a state
    built as ``LIFState(mem=...)`` starts every other variable at rest.
    """

    mem: Tensor
    syn: Tensor | None = None
    syn_rise: Tensor | None = None
    adapt: Tensor | None = None
    spk: Tensor | None = None


def _logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def _inverse_softplus(y: float) -> float:
    # softplus(x) = log(1 + e^x); its inverse is log(e^y − 1), stable as y + log(1 − e^−y).
    return y + math.log(-math.expm1(-y))


class Membrane(nn.Module):
    """Membrane leak and synaptic current, shared by :class:`LIF` and ``LI``.

    Owns the time constants and their validation, the optional learnable
    leak, and the synapse update.  It neither fires nor resets.
    """

    DT: Final[float] = 1.0  # canonical timestep in ms (ADR-0005); never a constructor param

    def __init__(
        self,
        tau_mem: float,
        tau_syn: float | None,
        synapse: str,
        learn_tau_mem: bool,
    ) -> None:
        super().__init__()
        if isinstance(tau_mem, bool) or math.isnan(tau_mem):
            raise ValueError(f"tau_mem={tau_mem!r} must be a number of ms.")
        if tau_mem <= self.DT:
            raise ValueError(
                f"tau_mem={tau_mem!r} ms must be strictly greater than dt={self.DT} ms. "
                "A time constant at or below the timestep produces a membrane that loses "
                "all history within a single step, which is almost certainly a parameter "
                "error.  See adr/0005-lif-leak-discretization.md.  "
                "For a neuron that does not leak, pass tau_mem=math.inf."
            )
        if tau_syn is not None and (not math.isfinite(tau_syn) or tau_syn <= self.DT):
            raise ValueError(
                f"tau_syn={tau_syn!r} ms must be finite and strictly greater than dt={self.DT} ms."
            )
        if synapse not in SYNAPSES:
            raise ValueError(f"synapse must be one of {SYNAPSES}, got {synapse!r}.")
        if synapse == "alpha" and tau_syn is None:
            raise ValueError(
                'synapse="alpha" needs tau_syn: the alpha-shaped current peaks at t = tau_syn.'
            )
        if learn_tau_mem and math.isinf(tau_mem):
            raise ValueError(
                "learn_tau_mem=True needs a finite tau_mem: a neuron that does not leak "
                "has no time constant to learn."
            )

        self.synapse = synapse
        self.tau_syn = tau_syn
        self.learn_tau_mem = learn_tau_mem
        self._tau_mem = float(tau_mem)
        # alpha = exp(−dt / tau_mem)  [ADR-0005: exact exponential]; exp(−0) = 1 for inf.
        self._alpha = math.exp(-self.DT / tau_mem)
        self.alpha_syn: float | None = (
            math.exp(-self.DT / tau_syn) if tau_syn is not None else None
        )
        # Alpha synapse scale e·dt/tau_syn: the current peaks at 1 when t = tau_syn.
        self._alpha_scale: float | None = (
            math.e * self.DT / tau_syn if synapse == "alpha" and tau_syn is not None else None
        )
        if learn_tau_mem:
            # alpha = e^-1 + (1 − e^-1)·sigmoid(w) keeps tau_mem in (dt, ∞) during training.
            fraction = (self._alpha - _ALPHA_AT_DT) / (1.0 - _ALPHA_AT_DT)
            self.alpha_raw = nn.Parameter(torch.tensor(_logit(fraction)))

    # ── Time constant ──────────────────────────────────────────────────────

    def _alpha_value(self) -> Tensor | float:
        if self.learn_tau_mem:
            return _ALPHA_AT_DT + (1.0 - _ALPHA_AT_DT) * torch.sigmoid(self.alpha_raw)
        return self._alpha

    @property
    def alpha(self) -> float:
        """Leak per step, exp(−dt / tau_mem). The learned value when ``learn_tau_mem``."""
        value = self._alpha_value()
        return float(value.detach().item()) if isinstance(value, Tensor) else value

    @property
    def tau_mem(self) -> float:
        """Membrane time constant in ms. ``math.inf`` for a neuron that does not leak."""
        if not self.learn_tau_mem:
            return self._tau_mem
        return -self.DT / math.log(self.alpha)

    def set_alpha(self, alpha: float) -> None:
        """Set a learnable leak to ``alpha`` — for example the value a sealed artifact holds.

        Only for ``learn_tau_mem`` layers; ``alpha`` must lie in ``(exp(−1), 1)``,
        the range the parametrization covers (``tau_mem`` above ``dt``).
        """
        if not self.learn_tau_mem:
            raise ValueError("set_alpha applies to a layer with learn_tau_mem=True.")
        if not (_ALPHA_AT_DT < alpha < 1.0):
            raise ValueError(f"alpha={alpha!r} must lie in (exp(-1), 1) for tau_mem > dt.")
        fraction = (alpha - _ALPHA_AT_DT) / (1.0 - _ALPHA_AT_DT)
        with torch.no_grad():
            self.alpha_raw.fill_(_logit(fraction))

    # ── Integration ────────────────────────────────────────────────────────

    def _current(self, x: Tensor, state: LIFState) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Synaptic current for this step and the updated synapse state ``(I, syn, syn_rise)``."""
        if self.alpha_syn is None:
            return x, None, None
        syn_prev = state.syn if state.syn is not None else torch.zeros_like(x)
        if self._alpha_scale is None:
            # Exponential synapse (LIF-SRM): impulse response alpha_syn^n, peak 1.
            syn_t = self.alpha_syn * syn_prev + x
            return syn_t, syn_t, None
        # Alpha synapse: two cascaded decays, impulse response (n · alpha_syn^n),
        # scaled by e·dt/tau_syn so the current peaks at 1 when t = tau_syn.
        rise_prev = state.syn_rise if state.syn_rise is not None else torch.zeros_like(x)
        syn_t = self.alpha_syn * syn_prev + self.alpha_syn * rise_prev
        rise_t = self.alpha_syn * rise_prev + x
        return self._alpha_scale * syn_t, syn_t, rise_t

    def _integrate(self, x: Tensor, state: LIFState) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Membrane after leak and integration, before any reset ``(mem_t, syn, syn_rise)``."""
        current, syn_t, rise_t = self._current(x, state)
        mem_t = self._alpha_value() * state.mem + current
        return mem_t, syn_t, rise_t

    def _zeros_state(self, h: Tensor) -> LIFState:
        return LIFState(
            mem=torch.zeros_like(h),
            syn=torch.zeros_like(h) if self.alpha_syn is not None else None,
            syn_rise=torch.zeros_like(h) if self._alpha_scale is not None else None,
        )

    def _time_constant_repr(self) -> list[str]:
        parts = [f"tau_mem={self.tau_mem}", f"alpha={self.alpha:.6f}"]
        if self.learn_tau_mem:
            parts.append("learn_tau_mem=True")
        if self.tau_syn is not None:
            parts.append(f"tau_syn={self.tau_syn}")
            if self.synapse != "exponential":
                parts.append(f"synapse={self.synapse!r}")
        return parts


class LIF(Membrane):
    """Leaky Integrate-and-Fire neuron layer.

    Per-timestep update order (ADR-0005, verbatim):

    .. code-block::

        (i)  mem_t   = alpha * mem_prev + I_t          # leak + integrate
        (ii) spk_t   = H(mem_t − theta_t)              # fire (Heaviside; surrogate in backward)
        (iii) mem_out = mem_t − spk_t * theta_t        # reset (subtract mode)
              OR
              mem_out = mem_t * (1 − spk_t.detach())   # reset (zero mode)

    where ``alpha = exp(−dt / tau_mem)`` (exact exponential, ADR-0005) and
    ``dt = 1.0 ms`` (canonical timestep, ``LIF.DT``).

    The input current ``I_t`` is ``x_t`` itself, or ``x_t`` filtered by the
    synapse, plus ``W_rec · spk_{t−1}`` when the layer is recurrent.  The
    threshold ``theta_t`` is ``threshold``, plus ``adapt · a_{t−1}`` for an
    adaptive LIF, where ``a_t = rho · a_{t−1} + spk_t`` and
    ``rho = exp(−dt / tau_adapt)`` (Bellec et al., 2018; 2020).

    The ``spk_t.detach()`` in zero-mode reset severs the gradient path through
    the reset gate.  Gradients should flow via the surrogate spike, not via the
    binary reset mask (which is not differentiable and would create a spurious
    second gradient path through ``mem_t``).

    Parameters
    ----------
    threshold:
        Firing threshold (dimensionless; typically 1.0 in normalized models).
    tau_mem:
        Membrane time constant in ms.  Must be strictly greater than ``dt = 1.0 ms``.
        ``math.inf`` gives a non-leaky integrate-and-fire neuron (alpha = 1).
    tau_syn:
        Synaptic time constant in ms.  ``None`` = no synaptic filtering (single-state
        LIF).  A float value adds a synaptic current as a second state variable.
    reset:
        Reset mode after a spike.  ``"subtract"`` (membrane −= threshold) or
        ``"zero"`` (membrane → 0).  See ``adr/0004`` for the precise definitions.
    delay:
        Accepted only as ``0``. Synaptic delay is a property of the connection,
        so it lives on :class:`~thrindex.snn.dense.Dense` (``delay=`` steps).
        A non-zero value here raises ``NotImplementedError`` rather than
        silently ignoring a delay this layer does not apply.
    beta:
        Slope of the fast-sigmoid surrogate gradient.  Default 25 matches the
        snnTorch reference implementation for the benchmark in ``docs/validation.md``.
    synapse:
        Shape of the synaptic current when ``tau_syn`` is set.  ``"exponential"``
        (default): a jump then exponential decay, peak 1.  ``"alpha"``: the
        alpha function ``(e·t/tau_syn)·exp(−t/tau_syn)``, peak 1 at ``t = tau_syn``,
        sampled exactly at the timestep (Rotter & Diesmann, 1999).
    tau_adapt:
        Time constant of threshold adaptation in ms (adaptive LIF).  Needs ``adapt > 0``.
    adapt:
        Threshold increase per spike, in units of the threshold's scale
        (``beta`` in Bellec et al.; renamed here because ``beta`` is the surrogate slope).
    recurrent_size:
        Number of neurons, to add learned recurrent weights ``W_rec`` of shape
        ``[n, n]`` that feed each step's spikes into the next step's current.
        The input must be flat: ``[batch, n]``.
    learn_tau_mem:
        Learn the membrane time constant, one value for the layer (PLIF,
        Fang et al., 2021).  It stays greater than ``dt`` throughout training.
    learn_threshold:
        Learn the threshold, one value for the layer.  It stays positive.
    """

    def __init__(
        self,
        threshold: float = 1.0,
        tau_mem: float = 10.0,
        tau_syn: float | None = None,
        reset: str = "subtract",
        delay: int = 0,
        beta: float = 25.0,
        *,
        synapse: str = "exponential",
        tau_adapt: float | None = None,
        adapt: float = 0.0,
        recurrent_size: int | None = None,
        learn_tau_mem: bool = False,
        learn_threshold: bool = False,
    ) -> None:
        super().__init__(tau_mem, tau_syn, synapse, learn_tau_mem)
        if reset not in ("subtract", "zero"):
            raise ValueError(
                f"reset must be 'subtract' or 'zero', got {reset!r}.  "
                "See Playbook §28 for canonical parameter vocabulary."
            )
        if delay != 0:
            raise NotImplementedError(
                f"delay={delay} is not yet implemented.  "
                "Synaptic delays are governed by RFC-002, which is open.  "
                "Only delay=0 is supported in M1."
            )
        if not math.isfinite(adapt) or adapt < 0:
            raise ValueError(f"adapt={adapt!r} must be a finite number ≥ 0.")
        if tau_adapt is not None and (not math.isfinite(tau_adapt) or tau_adapt <= self.DT):
            raise ValueError(
                f"tau_adapt={tau_adapt!r} ms must be finite and strictly greater than "
                f"dt={self.DT} ms."
            )
        if (tau_adapt is None) != (adapt == 0):
            raise ValueError(
                "An adaptive threshold needs both tau_adapt and adapt > 0; "
                f"got tau_adapt={tau_adapt!r}, adapt={adapt!r}."
            )
        if recurrent_size is not None and (isinstance(recurrent_size, bool) or recurrent_size < 1):
            raise ValueError(f"recurrent_size={recurrent_size!r} must be a positive integer.")
        if learn_threshold and not (math.isfinite(threshold) and threshold > 0):
            raise ValueError(
                f"learn_threshold=True needs a finite threshold > 0, got {threshold!r}."
            )

        self.reset = reset
        self.beta = beta
        self.tau_adapt = tau_adapt
        self.adapt = float(adapt)
        self.rho: float | None = math.exp(-self.DT / tau_adapt) if tau_adapt is not None else None
        self.recurrent_size = recurrent_size
        self.recurrent: nn.Linear | None = None
        if recurrent_size is not None:
            self.recurrent = nn.Linear(recurrent_size, recurrent_size, bias=False)
        self.learn_threshold = learn_threshold
        self._threshold = float(threshold)
        if learn_threshold:
            self.threshold_raw = nn.Parameter(torch.tensor(_inverse_softplus(float(threshold))))

    @property
    def threshold(self) -> float:
        """Firing threshold. The learned value when ``learn_threshold``."""
        if not self.learn_threshold:
            return self._threshold
        return float(nn.functional.softplus(self.threshold_raw).detach().item())

    def set_threshold(self, threshold: float) -> None:
        """Set a learnable threshold — for example the value a sealed artifact holds.

        Only for ``learn_threshold`` layers; ``threshold`` must be finite and > 0.
        """
        if not self.learn_threshold:
            raise ValueError("set_threshold applies to a layer with learn_threshold=True.")
        if not (math.isfinite(threshold) and threshold > 0):
            raise ValueError(f"threshold={threshold!r} must be finite and > 0.")
        with torch.no_grad():
            self.threshold_raw.fill_(_inverse_softplus(float(threshold)))

    def _threshold_value(self) -> Tensor | float:
        if self.learn_threshold:
            return nn.functional.softplus(self.threshold_raw)
        return self._threshold

    @property
    def is_plain(self) -> bool:
        """True when the layer is the original LIF: the simulator's ``"lif"`` entry runs it."""
        return (
            self._alpha_scale is None
            and self.rho is None
            and self.recurrent is None
            and not math.isinf(self.tau_mem)
        )

    def initial_state(self, h: Tensor) -> LIFState:
        """All-zero state for an input shaped like ``h``."""
        state = self._zeros_state(h)
        if self.rho is not None:
            state.adapt = torch.zeros_like(h)
        if self.recurrent is not None:
            state.spk = torch.zeros_like(h)
        return state

    def forward(self, x: Tensor, state: LIFState) -> tuple[Tensor, LIFState]:
        """Single-timestep forward pass.

        Parameters
        ----------
        x:
            Input current, shape ``[batch, *]``.  For a ``Dense`` → ``LIF`` chain
            this is the weighted sum from the dense layer.
        state:
            Previous ``LIFState`` carrying ``mem`` (and optionally the synapse,
            adaptation, and previous-spike state).

        Returns
        -------
        spk:
            Spike tensor, values in ``{0.0, 1.0}``, same shape as ``x``.
        new_state:
            Updated ``LIFState`` after integration, firing, and reset.
        """
        spk, new_state, _mem_t = self.step(x, state)
        return spk, new_state

    def step(self, x: Tensor, state: LIFState) -> tuple[Tensor, LIFState, Tensor]:
        """Like :meth:`forward`, and also return the membrane compared with threshold.

        ``mem_t`` is the value *before* reset. That is the potential that decided
        the spike. The membrane carried to the next timestep is ``state.mem``.
        """
        if self.recurrent is not None:
            if x.dim() != 2 or x.shape[-1] != self.recurrent_size:
                raise ValueError(
                    f"A recurrent LIF with recurrent_size={self.recurrent_size} takes input "
                    f"[batch, {self.recurrent_size}], got {list(x.shape)}."
                )
            spk_prev = state.spk if state.spk is not None else torch.zeros_like(x)
            x = x + self.recurrent(spk_prev)

        mem_t, syn_t, rise_t = self._integrate(x, state)

        theta = self._threshold_value()
        adapt_prev: Tensor | None = None
        if self.rho is not None:
            adapt_prev = state.adapt if state.adapt is not None else torch.zeros_like(mem_t)
            theta = theta + self.adapt * adapt_prev

        spk, mem_out = self._fire_and_reset(mem_t, theta)
        new_state = LIFState(mem=mem_out, syn=syn_t, syn_rise=rise_t)
        if self.rho is not None and adapt_prev is not None:
            new_state.adapt = self.rho * adapt_prev + spk
        if self.recurrent is not None:
            new_state.spk = spk
        return spk, new_state, mem_t

    def _fire_and_reset(self, mem_t: Tensor, theta: Tensor | float) -> tuple[Tensor, Tensor]:
        # (ii) Fire: Heaviside forward, fast-sigmoid surrogate backward.
        # Function.apply is typed as (...) -> Unknown in torch stubs; cast explicitly.
        spk: Tensor = FastSigmoid.apply(mem_t - theta, self.beta)  # type: ignore[assignment]

        # (iii) Reset.
        if self.reset == "subtract":
            mem_out: Tensor = mem_t - spk * theta
        else:
            # zero mode: mem goes to 0 on spike.
            # spk.detach() severs the gradient through the reset gate — gradients
            # must flow via the surrogate spike path, not the reset mask.
            mem_out = mem_t * (1.0 - spk.detach())
        return spk, mem_out

    def extra_repr(self) -> str:
        parts = [
            f"threshold={self.threshold}",
            *self._time_constant_repr(),
            f"reset={self.reset!r}",
        ]
        if self.learn_threshold:
            parts.append("learn_threshold=True")
        if self.tau_adapt is not None:
            parts.append(f"tau_adapt={self.tau_adapt}, adapt={self.adapt}")
        if self.recurrent_size is not None:
            parts.append(f"recurrent_size={self.recurrent_size}")
        return ", ".join(parts)
