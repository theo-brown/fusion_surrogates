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

# Copyright 2025 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JAX implementation of UKAEA's TGLFNN model."""

from collections.abc import Mapping
from typing import Any, Literal

from fusion_surrogates.tglfnn_ukaea import mlp
from fusion_surrogates.tglfnn_ukaea import resnet_v42
import jax
import jax.numpy as jnp
import numpy as np
import tglfnn_ukaea as tglfnn_ukaea_lib

# Each architecture module provides `load(model_dict) -> Network` and
# `predict(network, inputs) -> (n_outputs, ..., 2)`.
_ARCHITECTURES = {
    mlp.ARCHITECTURE: mlp,
    resnet_v42.ARCHITECTURE: resnet_v42,
}


class TGLFNNukaeaModel:
  """UKAEA TGLF surrogate.

  This implementation is based on the original ONNX models. Two architectures
  are supported: ensembles of MLPs (see `mlp`) and, for the STEP EM 5.0.x
  networks, ensembles of residual MLPs with an asinh output transform and a
  variance calibration (see `resnet_v42`).
  This object is intended for use as static argument to jitted JAX
  functions. It therefore is immutable and hashes by value,
  not id.
  """

  def __init__(
      self,
      machine: Literal["step", "multimachine"] = "multimachine",
      version: str | None = None,
  ):
    """Loads the network.

    Args:
      machine: The machine the network was trained for.
      version: The version of the network to load. If None, uses
        `tglfnn_ukaea.DEFAULT_VERSIONS[machine]`.
    """
    self._machine: Literal["step", "multimachine"] = machine
    model_dict = tglfnn_ukaea_lib.load(machine, version=version)
    self._version: str = model_dict["version"].item()
    self._input_labels: tuple[str, ...] = tuple(
        model_dict["input_labels"].tolist()
    )
    self._output_labels: tuple[str, ...] = tuple(
        model_dict["output_labels"].tolist()
    )
    self._variance_epsilon: jax.Array = jnp.asarray(
        model_dict["variance_epsilon"], dtype=jnp.float32
    )
    if len(np.unique(model_dict["num_estimators"])) != 1:
      raise ValueError(
          "num_estimators differs between outputs"
          f" ({model_dict['num_estimators']}), which is not supported"
      )
    self._n_ensemble: int = model_dict["num_estimators"][0].item()

    self._architecture: str
    if self._machine == "multimachine":
      self._architecture = mlp.ARCHITECTURE
    else:
      match self._version:
        case "5.0.2":
          self._architecture = resnet_v42.ARCHITECTURE
        case _:
          self._architecture = mlp.ARCHITECTURE
    self._network = _ARCHITECTURES[self._architecture].load(model_dict)

    # __init__ method is done, activate immutability
    self._frozen = True

  @property
  def machine(self) -> Literal["step", "multimachine"]:
    """The machine the network was trained for."""
    return self._machine

  @property
  def version(self) -> str:
    """TGLFNN-UKAEA model version number."""
    return self._version

  @property
  def input_labels(self) -> tuple[str, ...]:
    """Ordered tuple of input feature names."""
    return self._input_labels

  @property
  def output_labels(self) -> tuple[str, ...]:
    """Ordered tuple of output flux names."""
    return self._output_labels

  @property
  def architecture(self) -> str:
    """Network architecture: "mlp" or "resnet_v42"."""
    return self._architecture

  @property
  def variance_epsilon(self) -> jax.Array:
    """Per-output epsilon added to each ensemble member's predicted variance."""
    return self._variance_epsilon

  @property
  def n_ensemble(self) -> int:
    """Number of ensemble members per output."""
    return self._n_ensemble

  def predict(self, inputs: jax.Array) -> Mapping[str, jax.Array]:
    """Predicts the unnormalised mean and variance of each output flux.

    Args:
      inputs: Unnormalised input features of shape `(..., n_inputs)`, ordered
        as `self.input_labels`, where `n_inputs == len(self.input_labels)`.

    Returns:
      A mapping from each flux label in `self.output_labels` to a `float64`
      array of shape `(..., 2)` containing `[mean, variance]` along the
      trailing axis.
    """
    # Predictions of shape (n_outputs, ..., 2). The MLPs already return
    # float64; the resnet_v42 networks, like their ONNX models, run in float32.
    predictions = _ARCHITECTURES[self._architecture].predict(
        self._network, inputs
    ).astype(jax.dtypes.canonicalize_dtype(jnp.float64))
    return {label: predictions[i] for i, label in enumerate(self.output_labels)}

  def __hash__(self) -> int:
    return hash((self.machine, self.version))

  def __eq__(self, other: Any) -> bool:
    return (
        isinstance(other, TGLFNNukaeaModel)
        and self.machine == other.machine
        and self.version == other.version
    )

  def __setattr__(self, attr, value):
    # pylint: disable=g-doc-args
    # pylint: disable=g-doc-return-or-yield
    """Override __setattr__ to make the class (sort of) immutable.

    Note that you can still do obj.field.subfield = x, so it is not true
    immutability, but this to helps to avoid some careless errors.
    """
    if getattr(self, "_frozen", False):
      raise AttributeError("TGLFNNukaeaModel is immutable.")
    return super().__setattr__(attr, value)
