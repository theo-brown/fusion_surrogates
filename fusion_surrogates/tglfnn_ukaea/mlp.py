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

"""Ensembles of MLPs used by the TGLFNN-UKAEA surrogates before version 5."""

import dataclasses
from typing import Any, Mapping

from fusion_surrogates.common import networks
from fusion_surrogates.common import transforms
import jax
import jax.numpy as jnp
import numpy as np

ARCHITECTURE = "mlp"


@dataclasses.dataclass(frozen=True, eq=False)
class Network:
  """The networks for all output fluxes.

  The outputs and ensemble members are applied by vmapping a single GaussianMLP
  over stacked parameters, so all outputs share the same architecture.
  """

  network: networks.GaussianMLP
  # Leading axes (n_outputs, n_ensemble) on every leaf.
  params: Mapping[str, Any]
  # The variance epsilon and output stats are (n_outputs,), the input stats
  # (n_outputs, n_inputs).
  variance_epsilon: jax.Array
  input_mean: jax.Array
  input_std: jax.Array
  output_mean: jax.Array
  output_std: jax.Array


def load(model_dict: Mapping[str, np.ndarray]) -> Network:
  """Builds the networks for all outputs of a tglfnn_ukaea npz."""
  for key in ("num_estimators", "num_layers", "hidden_size"):
    if len(np.unique(model_dict[key])) != 1:
      raise ValueError(
          f"{key} differs between outputs ({model_dict[key]}), which is not"
          " supported"
      )
  network = networks.GaussianMLP(
      num_hiddens=model_dict["num_layers"][0].item(),
      hidden_size=model_dict["hidden_size"][0].item(),
      dropout=0.0,  # Only used for training
      activation=model_dict["activation"].item(),
  )

  # Construct a PyTree of parameters
  # - Weights are stored per layer as (n_ensemble, out, in), i.e. transposed
  #   compared to the flax kernel
  # - "{output}/layer_{j}/{weight,bias}" -> "Dense_{j}/{kernel,bias}"
  # - Stacked for vmapping, with leading axes (n_outputs, n_ensemble)
  # - Stack on CPU in numpy, then convert to JAX arrays in float32.
  output_labels = model_dict["output_labels"].tolist()

  def stack(key: str) -> np.ndarray:
    return np.stack([model_dict[f"{label}/{key}"] for label in output_labels])

  params = {
      f"Dense_{j}": {
          "kernel": jnp.asarray(
              stack(f"layer_{j}/weight").swapaxes(-1, -2), dtype=jnp.float32
          ),
          "bias": jnp.asarray(stack(f"layer_{j}/bias"), dtype=jnp.float32),
      }
      for j in range(network.num_hiddens)
  }

  # The normalisation stats are stored in float64 to match the ONNX models.
  f64 = lambda key: jnp.asarray(model_dict[key], dtype=jnp.float64)
  return Network(
      network=network,
      params=params,
      variance_epsilon=jnp.asarray(
          model_dict["variance_epsilon"], dtype=jnp.float32
      ),
      input_mean=f64("input_mean"),
      input_std=f64("input_std"),
      output_mean=f64("output_mean"),
      output_std=f64("output_std"),
  )


def _predict_output(
    network: networks.GaussianMLP,
    inputs: jax.Array,
    params: Mapping[str, Any],
    variance_epsilon: jax.Array,
    input_mean: jax.Array,
    input_std: jax.Array,
    output_mean: jax.Array,
    output_std: jax.Array,
) -> jax.Array:
  """Predicts unnormalised [mean, variance] for a single output flux."""
  # Like the ONNX models, input and output normalisations run in float64
  # around the float32 network.
  normalized_inputs = transforms.normalize(
      inputs, mean=input_mean, stddev=input_std
  ).astype(jnp.float32)

  # Vmap over the ensemble axis of this output's parameters, giving
  # predictions of shape (n_ensemble, ..., 2).
  member_predictions = jax.vmap(
      lambda p: network.apply(
          {"params": p}, normalized_inputs, deterministic=True
      )
  )(params)
  assert isinstance(member_predictions, jax.Array)

  # Combine the ensemble members
  member_means = member_predictions[..., 0]
  mean = jnp.mean(member_means, axis=0)
  # Aleatoric uncertainty = mean of the predicted variances (plus epsilon)
  aleatoric = jnp.mean(member_predictions[..., 1], axis=0) + variance_epsilon
  # Epistemic uncertainty = variance of the predicted means
  epistemic = jnp.mean(jnp.square(member_means - mean), axis=0)

  mean = transforms.unnormalize(mean, mean=output_mean, stddev=output_std)
  variance = transforms.unnormalize(
      aleatoric + epistemic,
      mean=jnp.zeros_like(output_mean),
      stddev=output_std**2,
  )
  return jnp.stack([mean, variance], axis=-1)


def predict(network: Network, inputs: jax.Array) -> jax.Array:
  """Predicts the unnormalised [mean, variance] of every output flux.

  Args:
    network: The networks for all outputs.
    inputs: Unnormalised inputs of shape `(..., n_inputs)`.

  Returns:
    An array of shape `(n_outputs, ..., 2)`.
  """
  # Vmap over the output axis of the stacked parameters and per-output
  # statistics.
  return jax.vmap(
      lambda *args: _predict_output(network.network, inputs, *args)
  )(
      network.params,
      network.variance_epsilon,
      network.input_mean,
      network.input_std,
      network.output_mean,
      network.output_std,
  )
