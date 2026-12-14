//! Validate pass: semantic checks on a [`GraphModel`] before lowering.
//!
//! Produces the first encountered error and stops. Future work: collect all errors
//! and return a `Vec<CompileError>` for multi-error reporting.
//!
//! Checks performed, in order:
//! 1. E0105 — model is non-empty.
//! 2. E0107 — every `GraphLif::reset` string is a recognized [`ResetMode`].
//! 3. E0101 — every `GraphLif::tau_mem > model.dt_ms` (authored-dt guard).
//! 4. E0106 — consecutive connection-bearing and LIF layers have matching dimensions.
//! 5. E0109 — delay array lengths match `in_features × out_features` for Dense layers.
//! 6. E0110 — every `GraphNeuron` describes a valid neuron (see [`validate_neuron`]).

use base64::{Engine as _, engine::general_purpose::STANDARD as B64};

use thrindex_ir::{Delays, GraphLayer, GraphModel, GraphNeuron, ResetMode};

use crate::error::CompileError;

/// Validate a [`GraphModel`] for semantic correctness.
///
/// # Errors
///
/// Returns the first semantic error encountered.
pub fn validate(model: &GraphModel) -> Result<(), CompileError> {
    // E0105 — non-empty model.
    if model.layers.is_empty() {
        return Err(CompileError::EmptyModel);
    }

    // Track the output width of the previous connection-bearing layer (Dense/Conv2d)
    // so we can verify continuity with the next Dense's `in_features`.
    let mut prev_out: Option<(usize, usize)> = None; // (layer_idx, out_features)

    for (idx, layer) in model.layers.iter().enumerate() {
        match layer {
            GraphLayer::Lif(lif) => {
                // E0107 — valid reset mode string.
                ResetMode::try_from(lif.reset.as_str()).map_err(|_| {
                    CompileError::InvalidResetMode {
                        layer_idx: idx,
                        mode: lif.reset.clone(),
                    }
                })?;

                // E0101 — tau_mem must exceed the authored dt_ms.
                if lif.tau_mem <= model.dt_ms {
                    return Err(CompileError::TauMemTooSmall {
                        layer_idx: idx,
                        tau_mem: lif.tau_mem,
                        effective_dt: model.dt_ms,
                    });
                }

                // LIF does not produce a new "width" — it preserves it.
            }

            GraphLayer::Neuron(neuron) => {
                validate_neuron(neuron, idx, model.layers.len(), model.dt_ms)?;
                if let (Some(recurrent), Some((prev_idx, prev_width))) =
                    (&neuron.recurrent, prev_out)
                    && recurrent.size != prev_width
                {
                    return Err(CompileError::DimensionMismatch {
                        layer_idx: idx,
                        prev_idx,
                        expected: recurrent.size,
                        got: prev_width,
                    });
                }
                // A neuron preserves the width, like LIF.
            }

            GraphLayer::Dense(dense) => {
                // E0106 — check dimension continuity.
                if let Some((prev_idx, prev_width)) = prev_out
                    && dense.in_features != prev_width
                {
                    return Err(CompileError::DimensionMismatch {
                        layer_idx: idx,
                        prev_idx,
                        expected: dense.in_features,
                        got: prev_width,
                    });
                }

                // E0109 — validate delay array length for Dense layers.
                if let Some(delays) = &dense.delays {
                    let expected = dense.in_features * dense.out_features;
                    let bytes = decode_delay_bytes(delays)
                        .map_err(|e| CompileError::IrJsonParseError { detail: e })?;
                    let entry_count = match delays {
                        Delays::Dense { .. } => bytes.len() / 2, // u16 = 2 bytes each
                        Delays::Sparse { .. } => bytes.len() / 6, // (u32, u16) = 6 bytes
                    };
                    // Dense encoding must be exactly `expected` entries.
                    // Sparse encoding is validated by the lower pass (connection indices).
                    if matches!(delays, Delays::Dense { .. }) && entry_count != expected {
                        return Err(CompileError::DelayLengthMismatch {
                            layer_idx: idx,
                            expected,
                            got: entry_count,
                        });
                    }
                }

                prev_out = Some((idx, dense.out_features));
            }

            GraphLayer::Conv2d(conv) => {
                prev_out = Some((idx, conv.out_channels));
            }

            GraphLayer::Flatten(_) => {
                // Flatten changes the spatial layout but not in a way the current
                // validator can track (spatial dims are not propagated in the IR).
                // Reset prev_out so the following Dense layer's dimension check is
                // skipped — the user is responsible for the correct in_features.
                // Full shape tracking is deferred (M3 limitation).
                prev_out = None;
            }
        }
    }

    Ok(())
}

/// Check one [`GraphNeuron`] (E0101, E0107, E0110).
///
/// Time constants must be finite and exceed `dt_ms`; `tau_mem = None` means no
/// leak.  A spiking neuron has a threshold and a reset; a readout has neither,
/// no adaptation or recurrence, and is the last layer.
fn validate_neuron(
    neuron: &GraphNeuron,
    idx: usize,
    layer_count: usize,
    dt_ms: f64,
) -> Result<(), CompileError> {
    let invalid = |message: String, reason: &str, fix: &str| CompileError::InvalidNeuron {
        layer_idx: idx,
        message,
        reason: reason.to_string(),
        fix: fix.to_string(),
    };

    if let Some(tau_mem) = neuron.tau_mem {
        if !tau_mem.is_finite() {
            return Err(invalid(
                format!("tau_mem={tau_mem} is not a finite number"),
                "a membrane time constant is a number of ms; no leak is written as tau_mem = null",
                "pass a finite tau_mem, or math.inf in Python for a neuron that does not leak",
            ));
        }
        if tau_mem <= dt_ms {
            return Err(CompileError::TauMemTooSmall {
                layer_idx: idx,
                tau_mem,
                effective_dt: dt_ms,
            });
        }
    }
    for (name, tau) in [("tau_syn", neuron.tau_syn), ("tau_adapt", neuron.tau_adapt)] {
        if let Some(tau) = tau
            && !(tau.is_finite() && tau > dt_ms)
        {
            return Err(invalid(
                format!("{name}={tau} must be finite and greater than dt={dt_ms} ms"),
                "a time constant at or below the timestep loses all history within one step",
                &format!("set {name} above {dt_ms} ms"),
            ));
        }
    }
    match neuron.synapse.as_str() {
        "exponential" => {}
        "alpha" if neuron.tau_syn.is_some() => {}
        "alpha" => {
            return Err(invalid(
                "synapse=\"alpha\" without tau_syn".into(),
                "the alpha-shaped current is defined by its time constant: it peaks at t = tau_syn",
                "set tau_syn, or use synapse=\"exponential\"",
            ));
        }
        other => {
            return Err(invalid(
                format!("unknown synapse {other:?}"),
                "the synapse is \"exponential\" or \"alpha\"",
                "use synapse=\"exponential\" or synapse=\"alpha\"",
            ));
        }
    }

    if neuron.spiking {
        match neuron.threshold {
            Some(threshold) if threshold.is_finite() => {}
            _ => {
                return Err(invalid(
                    "a spiking neuron needs a finite threshold".into(),
                    "the neuron fires when its membrane reaches the threshold",
                    "set threshold on the LIF layer",
                ));
            }
        }
        let Some(reset) = neuron.reset.as_deref() else {
            return Err(invalid(
                "a spiking neuron needs a reset mode".into(),
                "the membrane is reset after each spike",
                "set reset=\"subtract\" or reset=\"zero\"",
            ));
        };
        ResetMode::try_from(reset).map_err(|_| CompileError::InvalidResetMode {
            layer_idx: idx,
            mode: reset.to_string(),
        })?;
        if !neuron.adapt.is_finite() || neuron.adapt < 0.0 {
            return Err(invalid(
                format!("adapt={} must be a finite number ≥ 0", neuron.adapt),
                "adapt is the threshold increase per spike",
                "set adapt ≥ 0",
            ));
        }
        if neuron.tau_adapt.is_some() != (neuron.adapt > 0.0) {
            return Err(invalid(
                "tau_adapt and adapt > 0 must be set together".into(),
                "an adaptive threshold needs both its time constant and its increase per spike",
                "set both, or neither",
            ));
        }
        if let Some(recurrent) = &neuron.recurrent {
            let bytes = B64.decode(&recurrent.weights_b64).map_err(|e| {
                invalid(
                    format!("recurrent weights are not valid base64: {e}"),
                    "recurrent weights are base64 little-endian f32",
                    "recompile the model with thrindex",
                )
            })?;
            let expected = recurrent
                .size
                .saturating_mul(recurrent.size)
                .saturating_mul(4);
            if recurrent.size == 0 || bytes.len() != expected {
                return Err(invalid(
                    format!(
                        "recurrent weights have {} bytes; size {} needs {expected}",
                        bytes.len(),
                        recurrent.size
                    ),
                    "the recurrent matrix is size × size f32 values",
                    "recompile the model with thrindex",
                ));
            }
        }
    } else {
        if neuron.threshold.is_some()
            || neuron.reset.is_some()
            || neuron.tau_adapt.is_some()
            || neuron.adapt != 0.0
            || neuron.recurrent.is_some()
        {
            return Err(invalid(
                "a readout has a threshold, reset, adaptation, or recurrent weights".into(),
                "a readout integrates and never fires, so it has nothing to reset or adapt",
                "remove those parameters, or make the layer spiking",
            ));
        }
        if idx + 1 != layer_count {
            return Err(invalid(
                "a readout is not the last layer".into(),
                "its output is a membrane potential, not spikes",
                "move the readout to the end of the model",
            ));
        }
    }
    Ok(())
}

/// Decode the raw bytes from a [`Delays`] variant (shared Dense/Sparse path).
fn decode_delay_bytes(delays: &Delays) -> Result<Vec<u8>, String> {
    let b64 = match delays {
        Delays::Dense { delays_b64 } | Delays::Sparse { delays_b64 } => delays_b64,
    };
    B64.decode(b64)
        .map_err(|e| format!("delay base64 decode failed: {e}"))
}
