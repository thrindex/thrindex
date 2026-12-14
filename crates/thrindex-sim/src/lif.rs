//! LIF neuron single-timestep forward pass.
//!
//! Implements the canonical update order from ADR-0005, matching the Python SDK:
//!
//! ```text
//! (i)   mem_t   = alpha · mem_prev + x_t       (leak + integrate; no syn dynamics)
//!       syn_t   = alpha_syn · syn_prev + x_t   )
//!       mem_t   = alpha · mem_prev + syn_t     ) (with synaptic current)
//! (ii)  spk_t   = (mem_t >= threshold) as f32  (fire — hard threshold, no surrogate)
//! (iii) mem_out = mem_t − spk_t · threshold    (subtract reset)
//!       mem_out = mem_t · (1 − spk_t)          (zero reset)
//! ```
//!
//! The extended neuron (`thrindex.snn.LIF` options, a `"neuron"` artifact entry)
//! follows the same order with, in Python's terms:
//!
//! ```text
//! x'_t    = x_t + W_rec · spk_{t−1}                        (recurrent)
//! rise_t  = alpha_syn · rise_prev + x'_t                   ) alpha synapse:
//! syn_t   = alpha_syn · syn_prev + alpha_syn · rise_prev   ) I_t = scale · syn_t
//! theta_t = threshold + adapt · a_{t−1}                    (adaptive threshold)
//! spk_t   = (mem_t >= theta_t);  reset subtracts theta_t
//! a_t     = rho · a_{t−1} + spk_t
//! ```
//!
//! A readout stops at `mem_t`, which is its output and its next state.
//!
//! `alpha` is **read from the artifact** (ADR-0007, correction 4); this function
//! never calls `exp`.  The simulator is deterministic by construction: no RNG, no
//! global state, no clock reads.

use crate::model::{LifLayer, ResetMode};

/// Per-neuron recurrent state for one LIF layer.
#[derive(Debug, Clone)]
pub struct LifState {
    /// Membrane potential, one value per neuron.
    pub mem: Vec<f32>,
    /// Synaptic current, one value per neuron; `None` when `tau_syn` is disabled.
    /// For an alpha synapse this is the second (current) stage.
    pub syn: Option<Vec<f32>>,
    /// First (rise) stage of an alpha synapse; `None` otherwise.
    pub syn_rise: Option<Vec<f32>>,
    /// Threshold adaptation variable; `None` without adaptation.
    pub adapt: Option<Vec<f32>>,
    /// Previous step's spikes, fed back by recurrent weights; `None` without recurrence.
    pub spk: Option<Vec<f32>>,
}

impl LifState {
    /// Initialise all-zero state for `n` neurons, with or without synaptic current.
    #[must_use]
    pub fn zeros(n: usize, has_syn: bool) -> Self {
        Self {
            mem: vec![0.0f32; n],
            syn: if has_syn { Some(vec![0.0f32; n]) } else { None },
            syn_rise: None,
            adapt: None,
            spk: None,
        }
    }

    /// All-zero state for `n` neurons of `layer`, with every variable it uses.
    #[must_use]
    pub fn for_layer(n: usize, layer: &LifLayer) -> Self {
        let zeros = |on: bool| if on { Some(vec![0.0f32; n]) } else { None };
        Self {
            mem: vec![0.0f32; n],
            syn: zeros(layer.alpha_syn.is_some()),
            syn_rise: zeros(layer.alpha_syn_scale.is_some()),
            adapt: zeros(layer.adaptation.is_some()),
            spk: zeros(layer.recurrent.is_some()),
        }
    }
}

/// Execute one timestep of the LIF layer.
///
/// Updates `state` in-place and returns the output for this timestep: spikes,
/// or the membrane potential of a readout.  Same length as `x`.
///
/// # Panics
///
/// Panics in debug builds if `x.len() != state.mem.len()`.
#[inline]
pub fn step(x: &[f32], state: &mut LifState, layer: &LifLayer) -> Vec<f32> {
    advance(x, state, layer, None).0
}

/// [`step`], also writing the membrane before reset (`mem_t`) into `trace` and
/// returning the recurrent synaptic operations of this step.
///
/// # Panics
///
/// Panics in debug builds if `x.len() != state.mem.len()`.
pub fn advance(
    x: &[f32],
    state: &mut LifState,
    layer: &LifLayer,
    trace: Option<&mut Vec<f32>>,
) -> (Vec<f32>, u64) {
    debug_assert_eq!(x.len(), state.mem.len());
    if layer.is_plain() {
        let out = plain_step(x, state, layer, trace);
        return (out, 0);
    }
    extended_step(x, state, layer, trace)
}

/// The original LIF loops, unchanged: existing artifacts simulate bit-for-bit as before.
fn plain_step(
    x: &[f32],
    state: &mut LifState,
    layer: &LifLayer,
    mut trace: Option<&mut Vec<f32>>,
) -> Vec<f32> {
    let n = x.len();
    let mut spikes = Vec::with_capacity(n);
    if let Some(t) = trace.as_deref_mut() {
        t.clear();
    }

    match state.syn.as_mut() {
        None => {
            // No synaptic dynamics: direct integration.
            for (xi, mi) in x.iter().zip(state.mem.iter_mut()) {
                // (i) Leak + integrate.
                let mem_t = layer.alpha.mul_add(*mi, *xi);
                if let Some(t) = trace.as_deref_mut() {
                    t.push(mem_t);
                }
                // (ii) Fire.
                let spk = if mem_t >= layer.threshold {
                    1.0_f32
                } else {
                    0.0_f32
                };
                // (iii) Reset.
                *mi = match layer.reset {
                    ResetMode::Subtract => mem_t - spk * layer.threshold,
                    ResetMode::Zero => mem_t * (1.0 - spk),
                };
                spikes.push(spk);
            }
        }
        Some(syn) => {
            let alpha_syn = layer.alpha_syn.unwrap_or(1.0);
            for ((xi, mi), si) in x.iter().zip(state.mem.iter_mut()).zip(syn.iter_mut()) {
                // (i) Synaptic current, then membrane integration.
                let syn_t = alpha_syn.mul_add(*si, *xi);
                let mem_t = layer.alpha.mul_add(*mi, syn_t);
                if let Some(t) = trace.as_deref_mut() {
                    t.push(mem_t);
                }
                // (ii) Fire.
                let spk = if mem_t >= layer.threshold {
                    1.0_f32
                } else {
                    0.0_f32
                };
                // (iii) Reset.
                *mi = match layer.reset {
                    ResetMode::Subtract => mem_t - spk * layer.threshold,
                    ResetMode::Zero => mem_t * (1.0 - spk),
                };
                *si = syn_t;
                spikes.push(spk);
            }
        }
    }

    spikes
}

/// Recurrence, alpha synapse, adaptive threshold, and readout.
fn extended_step(
    x: &[f32],
    state: &mut LifState,
    layer: &LifLayer,
    mut trace: Option<&mut Vec<f32>>,
) -> (Vec<f32>, u64) {
    let n = x.len();
    if let Some(t) = trace.as_deref_mut() {
        t.clear();
    }

    // x'_t = x_t + W_rec · spk_{t−1}. Ops: one per connection of each neuron that fired.
    let mut ops = 0_u64;
    let input: Vec<f32> = match (&layer.recurrent, state.spk.as_ref()) {
        (Some(recurrent), Some(prev)) => {
            let active = prev.iter().filter(|&&s| s != 0.0).count() as u64;
            ops = active * recurrent.size as u64;
            x.iter()
                .enumerate()
                .map(|(i, &xi)| {
                    let row = &recurrent.weights[i * n..(i + 1) * n];
                    row.iter()
                        .zip(prev.iter())
                        .fold(xi, |acc, (&w, &s)| w.mul_add(s, acc))
                })
                .collect()
        }
        _ => x.to_vec(),
    };

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        // Synaptic current.
        let current = if let (Some(alpha_syn), Some(syn)) = (layer.alpha_syn, state.syn.as_mut()) {
            if let (Some(scale), Some(rise)) = (layer.alpha_syn_scale, state.syn_rise.as_mut()) {
                let rise_prev = rise[i];
                syn[i] = alpha_syn.mul_add(syn[i], alpha_syn * rise_prev);
                rise[i] = alpha_syn.mul_add(rise_prev, input[i]);
                scale * syn[i]
            } else {
                syn[i] = alpha_syn.mul_add(syn[i], input[i]);
                syn[i]
            }
        } else {
            input[i]
        };
        // (i) Leak + integrate.
        let mem_t = layer.alpha.mul_add(state.mem[i], current);
        if let Some(t) = trace.as_deref_mut() {
            t.push(mem_t);
        }
        if !layer.spiking {
            state.mem[i] = mem_t;
            out.push(mem_t);
            continue;
        }
        // (ii) Fire against the (possibly adapted) threshold.
        let theta = match (&layer.adaptation, state.adapt.as_ref()) {
            (Some(adaptation), Some(a)) => adaptation.adapt.mul_add(a[i], layer.threshold),
            _ => layer.threshold,
        };
        let spk = if mem_t >= theta { 1.0_f32 } else { 0.0_f32 };
        // (iii) Reset.
        state.mem[i] = match layer.reset {
            ResetMode::Subtract => mem_t - spk * theta,
            ResetMode::Zero => mem_t * (1.0 - spk),
        };
        if let (Some(adaptation), Some(a)) = (&layer.adaptation, state.adapt.as_mut()) {
            a[i] = adaptation.rho.mul_add(a[i], spk);
        }
        out.push(spk);
    }
    if layer.spiking
        && let Some(prev) = state.spk.as_mut()
    {
        prev.clone_from(&out);
    }
    (out, ops)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Adaptation, Recurrent, ResetMode};

    fn make_lif(threshold: f32, alpha: f32, reset: ResetMode) -> LifLayer {
        LifLayer::plain(threshold, alpha, None, reset)
    }

    /// Golden: single neuron, no input, threshold 1.0, alpha 0.9.
    /// mem stays at 0.0, no spikes.
    #[test]
    fn golden_no_input_no_spike() {
        let layer = make_lif(1.0, 0.9, ResetMode::Subtract);
        let mut state = LifState::zeros(1, false);
        let spk = step(&[0.0], &mut state, &layer);
        assert_eq!(spk, &[0.0]);
        assert!((state.mem[0] - 0.0).abs() < 1e-7);
    }

    /// Golden: single neuron receives input 1.0 for two timesteps.
    ///
    /// - t=0: `mem_t` = 0.9·0 + 1.0 = 1.0  → spk=1, `mem_out` = 1.0 - 1.0 = 0.0 (subtract)
    /// - t=1: `mem_t` = 0.9·0 + 1.0 = 1.0  → spk=1, `mem_out` = 0.0
    #[test]
    fn golden_spike_at_threshold_subtract() {
        let layer = make_lif(1.0, 0.9, ResetMode::Subtract);
        let mut state = LifState::zeros(1, false);

        let spk0 = step(&[1.0], &mut state, &layer);
        assert_eq!(spk0, &[1.0]);
        assert!((state.mem[0] - 0.0).abs() < 1e-7);

        let spk1 = step(&[1.0], &mut state, &layer);
        assert_eq!(spk1, &[1.0]);
        assert!((state.mem[0] - 0.0).abs() < 1e-7);
    }

    /// Golden: zero-reset mode.
    ///
    /// - t=0: `mem_t` = 0.9·0 + 1.0 = 1.0  → spk=1, `mem_out` = 1.0·(1-1) = 0.0
    #[test]
    fn golden_spike_zero_reset() {
        let layer = make_lif(1.0, 0.9, ResetMode::Zero);
        let mut state = LifState::zeros(1, false);
        let spk = step(&[1.0], &mut state, &layer);
        assert_eq!(spk, &[1.0]);
        assert!((state.mem[0] - 0.0).abs() < 1e-7);
    }

    /// Golden: sub-threshold accumulation.
    ///
    /// Input 0.5 per timestep, threshold 1.0, alpha ≈ 0.9048374.
    ///
    /// - t=0: `mem_t` ≈ 0.5          → no spike
    /// - t=1: `mem_t` ≈ 0.9524       → no spike
    /// - t=2: `mem_t` ≈ 1.36         → spike, `mem_out` ≈ 0.36
    #[test]
    fn golden_subthreshold_accumulation() {
        // alpha = exp(-1/10)
        #[allow(clippy::cast_possible_truncation)]
        let alpha: f32 = (-0.1_f64).exp() as f32;
        let layer = make_lif(1.0, alpha, ResetMode::Subtract);
        let mut state = LifState::zeros(1, false);

        let spk0 = step(&[0.5], &mut state, &layer);
        assert_eq!(spk0, &[0.0]);
        let mem_after_t0 = state.mem[0];
        assert!((mem_after_t0 - 0.5_f32).abs() < 1e-6);

        let spk1 = step(&[0.5], &mut state, &layer);
        assert_eq!(spk1, &[0.0]);
        let expected_t1 = alpha.mul_add(mem_after_t0, 0.5);
        assert!((state.mem[0] - expected_t1).abs() < 1e-6);

        let spk2 = step(&[0.5], &mut state, &layer);
        assert_eq!(spk2, &[1.0], "neuron should have fired by t=2");
    }

    /// Python↔Rust equivalence anchor: the exact alpha used by the Python SDK
    /// for `tau_mem=10` is `exp(-1/10)`.  Verify our step produces the same value.
    #[test]
    fn python_alpha_consistency() {
        // Python: alpha = math.exp(-LIF.DT / tau_mem) = math.exp(-1.0/10.0)
        let alpha_python: f64 = (-1.0_f64 / 10.0_f64).exp();
        #[allow(clippy::cast_possible_truncation)]
        let alpha_rust = alpha_python as f32;
        let layer = make_lif(1.0, alpha_rust, ResetMode::Subtract);
        let mut state = LifState::zeros(1, false);
        let spk = step(&[0.5], &mut state, &layer);
        assert_eq!(spk, &[0.0]);
        assert!((state.mem[0] - alpha_rust.mul_add(0.0, 0.5)).abs() < 1e-7);
    }

    /// Non-leaky IF (alpha = 1): 0.4 per step reaches threshold 1.0 at t=2 and
    /// keeps the remainder 0.2 after a subtract reset.
    #[test]
    fn non_leaky_integrates_without_loss() {
        let layer = make_lif(1.0, 1.0, ResetMode::Subtract);
        let mut state = LifState::zeros(1, false);
        assert_eq!(step(&[0.4], &mut state, &layer), &[0.0]);
        assert_eq!(step(&[0.4], &mut state, &layer), &[0.0]);
        assert_eq!(step(&[0.4], &mut state, &layer), &[1.0]);
        assert!((state.mem[0] - 0.2).abs() < 1e-6);
    }

    /// Alpha synapse impulse response: `scale · n · alpha_syn^n`, peak at `n = tau_syn`.
    #[test]
    fn alpha_synapse_current_follows_the_alpha_kernel() {
        let tau_syn = 4.0_f64;
        #[allow(clippy::cast_possible_truncation)]
        let alpha_syn = (-1.0 / tau_syn).exp() as f32;
        #[allow(clippy::cast_possible_truncation)]
        let scale = (std::f64::consts::E / tau_syn) as f32;
        // A readout with alpha = 1 is a pure integrator; the membrane step is the current.
        let layer = LifLayer {
            alpha_syn: Some(alpha_syn),
            alpha_syn_scale: Some(scale),
            spiking: false,
            ..LifLayer::plain(0.0, 1.0, None, ResetMode::Subtract)
        };
        let mut state = LifState::for_layer(1, &layer);
        let mut previous = 0.0_f32;
        let mut currents = Vec::new();
        for t in 0..12 {
            let input = if t == 0 { 1.0 } else { 0.0 };
            let mem = step(&[input], &mut state, &layer)[0];
            currents.push(mem - previous);
            previous = mem;
        }
        for (n, current) in currents.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let expected = scale * n as f32 * alpha_syn.powi(i32::try_from(n).unwrap());
            assert!(
                (current - expected).abs() < 1e-5,
                "step {n}: {current} vs {expected}"
            );
        }
        let peak = currents
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        assert_eq!(peak.0, 4, "the alpha current peaks at t = tau_syn");
        assert!((peak.1 - 1.0).abs() < 1e-5, "and the peak is 1");
    }

    /// An adaptive threshold rises after each spike: constant input fires less often.
    #[test]
    fn adaptation_raises_the_threshold_after_a_spike() {
        let lif = make_lif(1.0, 0.9, ResetMode::Subtract);
        let alif = LifLayer {
            adaptation: Some(Adaptation {
                rho: 0.95,
                adapt: 0.5,
            }),
            ..lif.clone()
        };
        let count = |layer: &LifLayer| {
            let mut state = LifState::for_layer(1, layer);
            (0..50)
                .map(|_| step(&[0.6], &mut state, layer)[0])
                .sum::<f32>()
        };
        assert!(count(&alif) < count(&lif));
        // With adapt = 0 it is exactly the LIF.
        let zero = LifLayer {
            adaptation: Some(Adaptation {
                rho: 0.95,
                adapt: 0.0,
            }),
            ..lif.clone()
        };
        assert!((count(&zero) - count(&lif)).abs() < f32::EPSILON);
    }

    /// Recurrent weights feed last step's spikes into this step's current.
    #[test]
    fn recurrence_feeds_previous_spikes_forward() {
        // Neuron 0 is driven to fire at t=0; W_rec[1][0] = 1 makes neuron 1 fire at t=1.
        let layer = LifLayer {
            recurrent: Some(Recurrent {
                size: 2,
                weights: vec![0.0, 0.0, 1.0, 0.0],
            }),
            ..make_lif(1.0, 0.5, ResetMode::Zero)
        };
        let mut state = LifState::for_layer(2, &layer);
        let (spk0, ops0) = advance(&[1.0, 0.0], &mut state, &layer, None);
        assert_eq!(spk0, &[1.0, 0.0]);
        assert_eq!(ops0, 0, "no spikes before t=0");
        let (spk1, ops1) = advance(&[0.0, 0.0], &mut state, &layer, None);
        assert_eq!(spk1, &[0.0, 1.0]);
        assert_eq!(ops1, 2, "one spike × 2 recurrent connections");
    }

    /// The trace is the membrane before reset, for plain and extended neurons.
    #[test]
    fn trace_records_the_membrane_before_reset() {
        let layer = make_lif(1.0, 0.9, ResetMode::Subtract);
        let mut state = LifState::zeros(1, false);
        let mut trace = Vec::new();
        let (spk, _) = advance(&[1.2], &mut state, &layer, Some(&mut trace));
        assert_eq!(spk, &[1.0]);
        assert!((trace[0] - 1.2).abs() < 1e-6);
        assert!((state.mem[0] - 0.2).abs() < 1e-6);
    }
}
