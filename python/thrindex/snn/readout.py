"""Non-spiking readout: a leaky integrator (LI).

A classifier often ends in neurons that integrate their input and never fire.
The class is then read from the membrane potential, for example its maximum
over time, instead of from spike counts (Cramer et al., 2020; Zenke & Vogels,
2021).  A readout cannot be silent, so every sample has a prediction.
"""

from __future__ import annotations

from torch import Tensor

from thrindex.snn.lif import LIFState, Membrane

__all__ = ["LI"]


class LI(Membrane):
    """Leaky-integrator readout layer: the membrane is the output.

    Per-timestep update:

    .. code-block::

        mem_t = alpha * mem_prev + I_t        # leak + integrate, no threshold, no reset

    with ``alpha = exp(−dt / tau_mem)`` (ADR-0005) and ``I_t`` the input, or the
    input filtered by the synapse when ``tau_syn`` is set — the same dynamics as
    :class:`~thrindex.snn.lif.LIF` up to the point where ``LIF`` would fire.

    ``LI`` is the last layer of a network.  ``compile_model`` refuses it anywhere else.

    Parameters
    ----------
    tau_mem:
        Membrane time constant in ms, strictly greater than ``dt = 1.0 ms``.
        ``math.inf`` integrates without leaking.
    tau_syn:
        Synaptic time constant in ms, or ``None`` for no synaptic filtering.
    synapse:
        ``"exponential"`` (default) or ``"alpha"``, as on ``LIF``.
    learn_tau_mem:
        Learn the membrane time constant, one value for the layer.
    """

    def __init__(
        self,
        tau_mem: float = 10.0,
        tau_syn: float | None = None,
        *,
        synapse: str = "exponential",
        learn_tau_mem: bool = False,
    ) -> None:
        super().__init__(tau_mem, tau_syn, synapse, learn_tau_mem)

    def initial_state(self, h: Tensor) -> LIFState:
        """All-zero state for an input shaped like ``h``."""
        return self._zeros_state(h)

    def forward(self, x: Tensor, state: LIFState) -> tuple[Tensor, LIFState]:
        """One timestep. Returns the membrane potential and the new state."""
        mem_t, _state, _mem = self.step(x, state)
        return mem_t, _state

    def step(self, x: Tensor, state: LIFState) -> tuple[Tensor, LIFState, Tensor]:
        """One timestep, returning ``(output, state, mem_t)``; the output *is* ``mem_t``."""
        mem_t, syn_t, rise_t = self._integrate(x, state)
        return mem_t, LIFState(mem=mem_t, syn=syn_t, syn_rise=rise_t), mem_t

    def extra_repr(self) -> str:
        return ", ".join(self._time_constant_repr())
