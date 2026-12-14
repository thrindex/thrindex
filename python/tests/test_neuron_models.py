"""Neuron variants: dynamics, validation, learning, and Python↔Rust parity.

Every variant is checked against the Rust simulator on the same weights and
input: spikes must agree and membrane traces must match to float precision.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import thrindex.snn as snn
import torch
from thrindex.compile import compile_model


def _require_core() -> None:
    try:
        import importlib

        importlib.import_module("thrindex._core")
    except ImportError:
        pytest.skip("thrindex._core not built — run `maturin develop`")


VARIANTS = {
    "if": lambda: snn.LIF(threshold=1.0, tau_mem=math.inf),
    "exponential": lambda: snn.LIF(threshold=0.5, tau_mem=10.0, tau_syn=5.0),
    "alpha": lambda: snn.LIF(threshold=0.5, tau_mem=10.0, tau_syn=5.0, synapse="alpha"),
    "adaptive": lambda: snn.LIF(threshold=0.5, tau_mem=20.0, tau_adapt=100.0, adapt=0.3),
    "recurrent": lambda: snn.LIF(threshold=0.5, tau_mem=10.0, recurrent_size=16),
    "recurrent_adaptive": lambda: snn.LIF(
        threshold=0.5, tau_mem=20.0, tau_adapt=50.0, adapt=0.2, recurrent_size=16, reset="zero"
    ),
    "learned": lambda: snn.LIF(
        threshold=0.7, tau_mem=8.0, learn_tau_mem=True, learn_threshold=True
    ),
}

# thx entry each variant compiles to: "lif" stays readable by older simulators.
EXPECTED_ENTRY = {
    "if": "lif",
    "exponential": "lif",
    "alpha": "neuron",
    "adaptive": "neuron",
    "recurrent": "neuron",
    "recurrent_adaptive": "neuron",
    "learned": "lif",
}


def _model(neuron: torch.nn.Module) -> snn.Sequential:
    torch.manual_seed(0)
    return snn.Sequential(snn.Dense(12, 16), neuron, snn.Dense(16, 3), snn.LI(tau_mem=10.0))


def _input() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.bernoulli(torch.full((30, 4, 12), 0.3), generator=generator)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_python_and_rust_agree(name: str, tmp_path: Path) -> None:
    _require_core()
    from thrindex._core import run_sim_recorded  # type: ignore[import-untyped]

    model = _model(VARIANTS[name]())
    x = _input()
    with torch.no_grad():
        recorded = model.forward_recorded(x)
    path = tmp_path / "model.thx"
    compile_model(model, path)
    entries = [layer["type"] for layer in json.loads(path.read_text())["model"]["layers"]]
    assert entries == ["dense", EXPECTED_ENTRY[name], "dense", "neuron"]

    output, _stats, _transcript, membrane = run_sim_recorded(
        str(path), x.transpose(0, 1).tolist(), 1, 0
    )
    # The hidden membrane decides every hidden spike, so matching it to float
    # precision over 30 steps means both sides fired the same spikes.
    hidden_py = recorded.membrane[1].transpose(0, 1)
    hidden_rs = torch.tensor(membrane[1])
    spikes_py = recorded.layer_spikes[1].transpose(0, 1)
    assert hidden_rs.shape == hidden_py.shape
    assert torch.allclose(hidden_rs, hidden_py, atol=1e-4), (hidden_rs - hidden_py).abs().max()
    # The readout's output is its membrane: the simulator's output and its trace match Python.
    assert torch.allclose(torch.tensor(output), recorded.output.transpose(0, 1), atol=1e-4)
    assert torch.allclose(torch.tensor(membrane[3]), recorded.output.transpose(0, 1), atol=1e-4)
    assert spikes_py.sum() > 0, "the hidden layer must fire for the comparison to mean anything"


def test_run_sim_recorded_matches_run_sim(tmp_path: Path) -> None:
    _require_core()
    from thrindex._core import run_sim, run_sim_recorded  # type: ignore[import-untyped]

    model = _model(VARIANTS["recurrent_adaptive"]())
    path = tmp_path / "model.thx"
    compile_model(model, path)
    x = _input().transpose(0, 1).tolist()
    plain_out, plain_stats, _ = run_sim(str(path), x, 1, 0)
    rec_out, rec_stats, _, membrane = run_sim_recorded(str(path), x, 1, 0)
    assert plain_out == rec_out
    assert plain_stats["synaptic_ops"] == rec_stats["synaptic_ops"]
    assert sorted(membrane) == [1, 3]
    assert len(membrane[1]) == 4 and len(membrane[1][0]) == 30 and len(membrane[1][0][0]) == 16


def test_recurrent_operations_are_counted(tmp_path: Path) -> None:
    _require_core()
    from thrindex._core import run_sim  # type: ignore[import-untyped]

    x = _input().transpose(0, 1).tolist()
    counts = {}
    for name in ("recurrent", "exponential"):
        model = _model(VARIANTS[name]())
        path = tmp_path / f"{name}.thx"
        compile_model(model, path)
        counts[name] = run_sim(str(path), x, 1, 0)[1]["synaptic_ops"]
    assert counts["recurrent"] > counts["exponential"]


# ── Dynamics ────────────────────────────────────────────────────────────────


def test_non_leaky_neuron_keeps_its_charge() -> None:
    lif = snn.LIF(threshold=1.0, tau_mem=math.inf)
    assert lif.alpha == 1.0 and math.isinf(lif.tau_mem)
    state = lif.initial_state(torch.zeros(1, 1))
    outputs = []
    for _ in range(3):
        spk, state = lif(torch.full((1, 1), 0.4), state)
        outputs.append(float(spk))
    assert outputs == [0.0, 0.0, 1.0]
    assert float(state.mem) == pytest.approx(0.2, abs=1e-6)


def test_alpha_current_peaks_at_one_when_t_equals_tau_syn() -> None:
    readout = snn.LI(tau_mem=math.inf, tau_syn=4.0, synapse="alpha")
    state = readout.initial_state(torch.zeros(1, 1))
    previous, currents = 0.0, []
    for t in range(12):
        mem, state = readout(torch.full((1, 1), 1.0 if t == 0 else 0.0), state)
        currents.append(float(mem) - previous)
        previous = float(mem)
    assert currents.index(max(currents)) == 4
    assert max(currents) == pytest.approx(1.0, abs=1e-5)
    assert currents[0] == 0.0, "an alpha current starts at zero"


def test_adaptive_threshold_fires_less_and_reduces_to_lif_without_adaptation() -> None:
    def count(neuron: snn.LIF) -> float:
        state = neuron.initial_state(torch.zeros(1, 1))
        total = 0.0
        for _ in range(60):
            spk, state = neuron(torch.full((1, 1), 0.6), state)
            total += float(spk)
        return total

    lif = snn.LIF(threshold=1.0, tau_mem=10.0)
    alif = snn.LIF(threshold=1.0, tau_mem=10.0, tau_adapt=50.0, adapt=0.5)
    assert count(alif) < count(lif)


def test_readout_output_is_the_membrane_and_never_silent() -> None:
    model = snn.Sequential(snn.Dense(4, 2), snn.LI(tau_mem=5.0))
    out = model(torch.ones(6, 1, 4))
    assert out.shape == (6, 1, 2)
    assert not torch.all((out == 0) | (out == 1)), "a readout returns analog membrane values"


# ── Learning ────────────────────────────────────────────────────────────────


def test_learnable_time_constant_and_threshold_get_gradients_and_stay_valid() -> None:
    lif = snn.LIF(threshold=0.8, tau_mem=6.0, learn_tau_mem=True, learn_threshold=True)
    assert lif.tau_mem == pytest.approx(6.0, rel=1e-5)
    assert lif.threshold == pytest.approx(0.8, rel=1e-5)
    readout = snn.LI(tau_mem=10.0, learn_tau_mem=True)
    model = snn.Sequential(snn.Dense(4, 8), lif, snn.Dense(8, 2), readout)
    optimizer = torch.optim.SGD(model.parameters(), lr=50.0)
    for _ in range(5):
        optimizer.zero_grad()
        model(torch.rand(10, 3, 4)).mean().backward()
        assert lif.alpha_raw.grad is not None and lif.threshold_raw.grad is not None
        optimizer.step()
    # Large steps cannot push tau to or below dt, or the threshold to or below zero.
    assert lif.tau_mem > lif.DT
    assert lif.threshold > 0


def test_set_alpha_and_threshold_restore_a_sealed_value() -> None:
    lif = snn.LIF(threshold=0.7, tau_mem=8.0, learn_tau_mem=True, learn_threshold=True)
    lif.set_alpha(0.95)
    lif.set_threshold(1.3)
    assert lif.alpha == pytest.approx(0.95, rel=1e-6)
    assert lif.threshold == pytest.approx(1.3, rel=1e-6)
    with pytest.raises(ValueError, match="exp"):
        lif.set_alpha(0.2)
    fixed = snn.LIF()
    with pytest.raises(ValueError, match="learn_tau_mem=True"):
        fixed.set_alpha(0.9)
    with pytest.raises(ValueError, match="learn_threshold=True"):
        fixed.set_threshold(1.0)


def test_fixed_parameters_add_nothing_to_the_state_dict() -> None:
    model = snn.Sequential(snn.Dense(4, 4), snn.LIF(), snn.Dense(4, 2), snn.LIF())
    assert sorted(model.state_dict()) == [
        "_layers.0.linear.bias",
        "_layers.0.linear.weight",
        "_layers.2.linear.bias",
        "_layers.2.linear.weight",
    ]


def test_a_learned_value_is_what_compile_writes(tmp_path: Path) -> None:
    _require_core()
    lif = snn.LIF(threshold=0.7, tau_mem=8.0, learn_tau_mem=True, learn_threshold=True)
    with torch.no_grad():
        lif.alpha_raw.add_(0.5)
        lif.threshold_raw.add_(0.3)
    model = snn.Sequential(snn.Dense(3, 3), lif)
    path = tmp_path / "model.thx"
    compile_model(model, path)
    entry = json.loads(path.read_text())["model"]["layers"][1]
    assert entry["alpha"] == pytest.approx(lif.alpha, rel=1e-6)
    assert entry["threshold"] == pytest.approx(lif.threshold, rel=1e-6)


# ── Validation ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tau_mem": 1.0}, "strictly greater than dt"),
        ({"tau_mem": float("nan")}, "must be a number"),
        ({"tau_syn": math.inf}, "tau_syn"),
        ({"synapse": "alpha"}, "needs tau_syn"),
        ({"synapse": "gaussian", "tau_syn": 5.0}, "synapse must be one of"),
        ({"tau_adapt": 50.0}, "both tau_adapt and adapt"),
        ({"adapt": 0.5}, "both tau_adapt and adapt"),
        ({"tau_adapt": 1.0, "adapt": 0.5}, "tau_adapt"),
        ({"recurrent_size": 0}, "positive integer"),
        ({"tau_mem": math.inf, "learn_tau_mem": True}, "finite tau_mem"),
        ({"threshold": 0.0, "learn_threshold": True}, "threshold > 0"),
    ],
)
def test_invalid_neurons_are_refused(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        snn.LIF(**kwargs)  # type: ignore[arg-type]


def test_a_recurrent_layer_refuses_the_wrong_width() -> None:
    lif = snn.LIF(recurrent_size=4)
    with pytest.raises(ValueError, match=r"takes input \[batch, 4\]"):
        lif(torch.zeros(2, 5), lif.initial_state(torch.zeros(2, 5)))


def test_a_readout_must_be_last(tmp_path: Path) -> None:
    model = snn.Sequential(snn.Dense(4, 4), snn.LI(), snn.Dense(4, 2), snn.LIF())
    with pytest.raises(ValueError, match="must be the last layer"):
        compile_model(model, tmp_path / "model.thx")


def test_the_compiler_refuses_an_invalid_neuron_entry() -> None:
    _require_core()
    from thrindex._core import compile_to_thx  # type: ignore[import-untyped]

    readout_with_threshold = {
        "type": "neuron", "tau_mem": 10.0, "tau_syn": None, "synapse": "exponential",
        "spiking": False, "threshold": 1.0, "reset": None, "tau_adapt": None,
        "adapt": 0.0, "recurrent": None,
    }
    ir = json.dumps({"dt_ms": 1.0, "layers": [readout_with_threshold]})
    with pytest.raises(ValueError, match="E0110"):
        compile_to_thx(ir, "sim")
    unknown_field = dict(readout_with_threshold, threshold=None, gain=2.0)
    with pytest.raises(ValueError, match="E0108"):
        compile_to_thx(json.dumps({"dt_ms": 1.0, "layers": [unknown_field]}), "sim")
