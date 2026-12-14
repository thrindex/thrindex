# Modeled Energy Estimates

`thrindex run` can print a modeled energy estimate alongside the spike raster.
This document defines the formula and how the coefficient is supplied. There is
**no default coefficient** in the SDK.

## Formula

```
E = Σ_layer  (active_inputs_in_layer × fan_out_of_layer)  ×  coefficient
```

Where:

| Symbol | Meaning |
|--------|---------|
| `active_inputs_in_layer` | Number of nonzero inputs to the layer, summed over all timesteps |
| `fan_out_of_layer` | Number of post-synaptic connections per input (= output dimension for Dense layers) |
| `coefficient` | Energy per synaptic operation, in pJ — **caller-supplied** |

The product `active_inputs × fan_out` is the number of **synaptic operations**:
one weighted update per connection for every input that is not zero. This is
the standard event-driven metric for neuromorphic energy.

An input counts once whatever its value. A binary spike, a spike count of 3 in
one bin, and a graded value of 0.3 are each one update per connection,
carrying that value; a zero triggers none. To count three spikes as three
events, give them separate timesteps. A Dense or Conv2d layer fed directly by
another Dense or Conv2d layer, with no LIF between them, receives real-valued
activations, and every nonzero one is counted.

## Supplying a coefficient

Energy appears in the transcript only when the caller provides **both**:

1. a positive, finite energy per synaptic operation (pJ), and
2. a non-empty source string (citation, process node, and what the figure is for).

CLI:

```
thrindex run model.thx --pj-per-syn-op 0.9 --energy-source "your checked citation"
```

Python (`thrindex._core.run_sim`):

```python
run_sim(path, spikes, pj_per_syn_op=0.9, energy_source="your checked citation")
```

Without both arguments, the transcript prints **synaptic ops only** and omits
energy. The SDK does not invent a figure.

## Example calculation

A `Dense(700→512) → LIF → Dense(512→20) → LIF` model, 100 timesteps, 10% spike rate,
with a caller-supplied coefficient of **0.9 pJ/syn-op**:

```
Layer 1 (Dense 700→512):
  pre_spikes  = 700 neurons × 100 T × 10% = 7,000
  fan_out     = 512
  ops         = 7,000 × 512 = 3,584,000

Layer 2 (LIF 512):  no synaptic ops

Layer 3 (Dense 512→20):
  pre_spikes  = 512 neurons × 100 T × 10% = 5,120
  fan_out     = 20
  ops         = 5,120 × 20 = 102,400

Layer 4 (LIF 20):  no synaptic ops

Total ops   = 3,584,000 + 102,400 = 3,686,400
Energy      = 3,686,400 × 0.9 pJ = 3,317,760 pJ ≈ 3.32 µJ
```

The CLI prints the op count always, and the energy estimate only when a model
was supplied, so the coefficient and its source stay visible next to the number.

## Interpreting the estimate

This is a **model**, not a measurement. It captures the spike-driven, event-based
efficiency advantage of neuromorphic computing: energy scales with spike count, not
with model parameter count. A fully-dense ANN layer with the same parameter count
would perform all multiplications every timestep, consuming roughly `1/spike_rate`× more
energy for the same architecture.

The transcript labels energy as modelled and not measured. It excludes memory
access, neuron updates, and static power.

For hardware-measured power, see the device datasheet for the specific target.
