# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Residual network used by the STEP EM 5.0.x TGLFNN-UKAEA surrogates.

The 5.0.x networks (`architecture == "resnet_v42"` in the tglfnn_ukaea npz)
are, for each output flux, an ensemble of residual MLPs wrapped in an asinh
output transform and a post-hoc variance calibration. This module reproduces
the ONNX exports, following the NumPy reference forward pass in
`scripts/onnx_to_npz.py` of ukaea/tglfnn-ukaea. Like the ONNX models,
everything runs in float32.
"""

import dataclasses
import math
from typing import Any, Mapping

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

ARCHITECTURE = "resnet_v42"

# Number of calibration features: bias, z-scored inputs, 2 auxiliary features,
# 5 magnitude bins, near-zero, 2 negative-mean features, 3 outer-core ramps.
_NUM_EXTRA_CALIBRATION_FEATURES = 1 + 2 + 5 + 1 + 2 + 3

_PRECISION = jax.lax.Precision.HIGHEST
_INV_LN10 = np.float32(1.0 / math.log(10.0))


def mish(x: jax.Array) -> jax.Array:
  return x * jnp.tanh(jax.nn.softplus(x))


def gelu(x: jax.Array) -> jax.Array:
  # The networks use the exact (erf) GELU, not the tanh approximation.
  return jax.nn.gelu(x, approximate=False)


ACTIVATIONS = {"mish": mish, "gelu": gelu}


class ResNetV42(nn.Module):
  """A single ensemble member, mapping normalised inputs to (mean, var logit).

  inp -> act -> num_blocks x [h + Linear(act(Linear(LayerNorm(h))))] ->
  LayerNorm -> separate mean and variance heads, each Linear -> act -> Linear.
  """

  num_blocks: int
  hidden_size: int
  head_size: int
  activation: str
  layer_norm_epsilon: float

  @nn.compact
  def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    act = ACTIVATIONS[self.activation]
    dense = lambda size, name: nn.Dense(size, precision=_PRECISION, name=name)
    layer_norm = lambda name: nn.LayerNorm(
        epsilon=self.layer_norm_epsilon, use_fast_variance=False, name=name
    )

    h = act(dense(self.hidden_size, "inp")(x))
    for b in range(self.num_blocks):
      u = layer_norm(f"block_{b}_norm")(h)
      u = act(dense(self.hidden_size, f"block_{b}_linear1")(u))
      h = h + dense(self.hidden_size, f"block_{b}_linear2")(u)
    z = layer_norm("norm")(h)

    mean = dense(1, "mean_head_2")(act(dense(self.head_size, "mean_head_0")(z)))
    var_logit = dense(1, "var_head_2")(
        act(dense(self.head_size, "var_head_0")(z))
    )
    return mean[..., 0], var_logit[..., 0]


@dataclasses.dataclass(frozen=True, eq=False)
class Calibration:
  """Constants of the post-hoc physical variance calibration."""

  theta: jax.Array
  aux_mean: jax.Array
  aux_std: jax.Array
  rmin_idx: int
  betae_idx: int
  var_floor: np.float32
  z_clip: np.ndarray
  aux_mean_floor: np.float32
  aux_clip: np.ndarray
  mag_scale: np.float32
  mag_knots: np.ndarray
  near_zero_scale: np.float32
  neg_scale: np.float32
  neg_clip: np.ndarray
  betae_floor: np.float32
  oc70_ramp: np.ndarray
  oc85_ramp: np.ndarray
  lowb_oc_rmin_ramp: np.ndarray
  lowb_oc_betae_ramp: np.ndarray
  eta_clip: np.ndarray
  var_clip: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class FluxNetwork:
  """Everything needed to predict one output flux."""

  network: ResNetV42
  params: Mapping[str, Any]  # Leading ensemble axis on every leaf.
  input_log10_mask: np.ndarray
  input_log10_floor: np.float32
  input_mean: jax.Array
  input_std: jax.Array
  output_mean: np.float32
  output_std: np.float32
  asinh_scale: np.float32
  asinh_clip: np.ndarray
  variance_epsilon: np.float32
  # None if the mean is unclamped.
  clamp_mean_min: np.float32 | None
  calibration: Calibration


def _f32(x) -> jax.Array:
  return jnp.asarray(x, dtype=jnp.float32)


# The networks for all output fluxes. The outputs have different activations,
# so are applied in turn rather than vmapped.
Network = tuple[FluxNetwork, ...]


def load(model_dict: Mapping[str, np.ndarray]) -> Network:
  """Builds the networks for all outputs of a tglfnn_ukaea npz."""
  return tuple(
      _load_flux_network(model_dict, i)
      for i in range(len(model_dict["output_labels"]))
  )


def _load_flux_network(
    model_dict: Mapping[str, np.ndarray], index: int
) -> FluxNetwork:
  """Builds the network for output `index` of a tglfnn_ukaea npz."""
  flux = str(model_dict["output_labels"][index])
  num_inputs = len(model_dict["input_labels"])
  num_blocks = int(model_dict["num_blocks"][index])

  # Weights are stored as (n_ensemble, out, in), i.e. transposed compared to
  # the flax kernel.
  def dense(name: str) -> dict[str, jax.Array]:
    return {
        "kernel": _f32(model_dict[f"{flux}/{name}/weight"].swapaxes(-1, -2)),
        "bias": _f32(model_dict[f"{flux}/{name}/bias"]),
    }

  def layer_norm(name: str) -> dict[str, jax.Array]:
    return {
        "scale": _f32(model_dict[f"{flux}/{name}/weight"]),
        "bias": _f32(model_dict[f"{flux}/{name}/bias"]),
    }

  params = {
      "inp": dense("inp"),
      "norm": layer_norm("norm"),
      **{
          f"{head}_head_{j}": dense(f"{head}_head_{j}")
          for head in ("mean", "var")
          for j in (0, 2)
      },
  }
  for b in range(num_blocks):
    params[f"block_{b}_norm"] = layer_norm(f"block_{b}/norm")
    params[f"block_{b}_linear1"] = dense(f"block_{b}/linear1")
    params[f"block_{b}_linear2"] = dense(f"block_{b}/linear2")

  network = ResNetV42(
      num_blocks=num_blocks,
      hidden_size=int(model_dict["hidden_size"][index]),
      head_size=int(model_dict[f"{flux}/mean_head_0/weight"].shape[1]),
      activation=str(model_dict["activation"][index]),
      layer_norm_epsilon=float(model_dict["layer_norm_epsilon"][index]),
  )

  cal = lambda key: model_dict[f"{flux}/cal/{key}"]
  cal_f32 = lambda key: np.asarray(cal(key), dtype=np.float32)
  calibration = Calibration(
      theta=_f32(cal("theta")),
      aux_mean=_f32(cal("aux_mean")),
      aux_std=_f32(cal("aux_std")),
      rmin_idx=int(cal("rmin_idx")),
      betae_idx=int(cal("betae_idx")),
      **{
          key: cal_f32(key)
          for key in (
              "var_floor",
              "z_clip",
              "aux_mean_floor",
              "aux_clip",
              "mag_scale",
              "mag_knots",
              "near_zero_scale",
              "neg_scale",
              "neg_clip",
              "betae_floor",
              "oc70_ramp",
              "oc85_ramp",
              "lowb_oc_rmin_ramp",
              "lowb_oc_betae_ramp",
              "eta_clip",
              "var_clip",
          )
      },
  )
  expected_features = num_inputs + _NUM_EXTRA_CALIBRATION_FEATURES
  if calibration.theta.shape != (expected_features,):
    raise ValueError(
        f"{flux}: calibration theta has shape {calibration.theta.shape},"
        f" expected ({expected_features},)"
    )

  clamp_mean_min = np.float32(model_dict["clamp_mean_min"][index])
  return FluxNetwork(
      network=network,
      params=params,
      input_log10_mask=np.asarray(
          model_dict["input_log10_mask"][index], dtype=bool
      ),
      input_log10_floor=np.float32(model_dict["input_log10_floor"][index]),
      input_mean=_f32(model_dict["input_mean"][index]),
      input_std=_f32(model_dict["input_std"][index]),
      output_mean=np.float32(model_dict["output_mean"][index]),
      output_std=np.float32(model_dict["output_std"][index]),
      asinh_scale=np.float32(model_dict["asinh_scale"][index]),
      asinh_clip=np.asarray(model_dict["asinh_clip"][index], dtype=np.float32),
      variance_epsilon=np.float32(model_dict["variance_epsilon"][index]),
      clamp_mean_min=clamp_mean_min if np.isfinite(clamp_mean_min) else None,
      calibration=calibration,
  )


def _ramp(x: jax.Array, offset, width) -> jax.Array:
  return jnp.clip((x - offset) / width, 0.0, 1.0)


def _calibrate_variance(
    cal: Calibration,
    inputs: jax.Array,
    normalized_inputs: jax.Array,
    mean: jax.Array,
    variance: jax.Array,
) -> jax.Array:
  """Post-hoc calibration of the physical variance (V42PhysicalVariance).

  The variance is rescaled by exp(theta . features), with features built from
  the normalised inputs, the predicted mean and variance, and the raw minor
  radius and beta_e.
  """
  v0 = jnp.maximum(variance, cal.var_floor)
  z_c = jnp.clip(normalized_inputs, *cal.z_clip)
  abs_mean = jnp.abs(mean)
  aux_raw = jnp.stack(
      [jnp.log(jnp.maximum(abs_mean, cal.aux_mean_floor)), jnp.log(v0)],
      axis=-1,
  )
  aux = jnp.clip((aux_raw - cal.aux_mean) / cal.aux_std, *cal.aux_clip)

  # Piecewise-linear "hat" basis over the log-magnitude of the mean.
  knots = cal.mag_knots
  q = jnp.log1p(abs_mean / cal.mag_scale)
  r = [_ramp(q, knots[k], knots[k + 1] - knots[k]) for k in range(4)]
  magnitude_bins = jnp.stack(
      [1.0 - r[0], r[0] - r[1], r[1] - r[2], r[2] - r[3], r[3]], axis=-1
  )

  near_zero = jnp.exp(-abs_mean / cal.near_zero_scale)
  negative = jax.nn.sigmoid(jnp.clip(-mean / cal.neg_scale, *cal.neg_clip))

  rmin = inputs[..., cal.rmin_idx]
  log10_betae = (
      jnp.log(jnp.maximum(inputs[..., cal.betae_idx], cal.betae_floor))
      * _INV_LN10
  )
  oc70 = _ramp(rmin, *cal.oc70_ramp)
  oc85 = _ramp(rmin, *cal.oc85_ramp)
  betae_threshold, betae_width = cal.lowb_oc_betae_ramp
  lowb_oc = _ramp(rmin, *cal.lowb_oc_rmin_ramp) * jnp.clip(
      (betae_threshold - log10_betae) / betae_width, 0.0, 1.0
  )

  features = jnp.concatenate(
      [
          jnp.ones_like(mean)[..., None],
          z_c,
          aux,
          magnitude_bins,
          jnp.stack([near_zero, negative, negative * q, oc70, oc85, lowb_oc],
                    axis=-1),
      ],
      axis=-1,
  )
  eta = jnp.clip(
      jnp.dot(features, cal.theta, precision=_PRECISION), *cal.eta_clip
  )
  return jnp.clip(v0 * jnp.exp(eta), *cal.var_clip)


def predict(network: Network, inputs: jax.Array) -> jax.Array:
  """Predicts the physical [mean, variance] of every output flux.

  Args:
    network: The networks for all outputs.
    inputs: Unnormalised inputs of shape `(..., n_inputs)`.

  Returns:
    A float32 array of shape `(n_outputs, ..., 2)`.
  """
  return jnp.stack([_predict_flux(fn, inputs) for fn in network])


def _predict_flux(flux_network: FluxNetwork, inputs: jax.Array) -> jax.Array:
  """Predicts the physical [mean, variance] of one flux.

  Args:
    flux_network: The network for this flux.
    inputs: Unnormalised float32 inputs of shape `(..., n_inputs)`.

  Returns:
    A float32 array of shape `(..., 2)`.
  """
  fn = flux_network
  inputs = inputs.astype(jnp.float32)

  # Some inputs are log10-transformed before the normalisation.
  log10_inputs = jnp.log(jnp.maximum(inputs, fn.input_log10_floor)) * _INV_LN10
  transformed = jnp.where(fn.input_log10_mask, log10_inputs, inputs)
  normalized_inputs = (transformed - fn.input_mean) / fn.input_std

  # Vmap over the ensemble axis of the parameters, giving member predictions
  # of shape (n_ensemble, ...).
  member_mean, member_var_logit = jax.vmap(
      lambda p: fn.network.apply({"params": p}, normalized_inputs)
  )(fn.params)
  member_var = jax.nn.softplus(member_var_logit) + fn.variance_epsilon

  # Undo the output normalisation, giving asinh(flux / asinh_scale) ...
  z = member_mean * fn.output_std + fn.output_mean
  z_var = member_var * fn.output_std**2
  # ... and the asinh transform, propagating the variance to first order.
  z = jnp.clip(z, *fn.asinh_clip)
  member_mean = fn.asinh_scale * jnp.sinh(z)
  member_var = fn.asinh_scale**2 * z_var * jnp.cosh(z) ** 2

  # Combine the ensemble members: aleatoric (mean of the variances) plus
  # epistemic (variance of the means) uncertainty.
  mean = jnp.mean(member_mean, axis=0)
  variance = jnp.mean(member_var, axis=0) + jnp.mean(
      jnp.square(member_mean - mean), axis=0
  )
  if fn.clamp_mean_min is not None:
    mean = jnp.maximum(mean, fn.clamp_mean_min)
  variance = jnp.maximum(variance, 0.0)

  variance = _calibrate_variance(
      fn.calibration, inputs, normalized_inputs, mean, variance
  )
  return jnp.stack([mean, variance], axis=-1)
