# TGLFNN-UKAEA

JAX implementation of the UKAEA TGLF surrogate. Different versions of the
surrogate exist, including a *multi-machine* version and a *spherical tokamak*
version.

Weights, normalisations, config files and compiled models are stored at
[ukaea/tglfnn-ukaea](https://github.com/ukaea/tglfnn-ukaea). The parameters
used here are exported from the ONNX models in that repository, which this
implementation reproduces. The network version can be selected with
`TGLFNNukaeaModel(machine, version=...)`, and otherwise defaults to:

| `machine` | Default version | Model |
|---|---|---|
| `multimachine` | 3.2.1 | MultiMachineHyper_1Aug25 |
| `step` | 1.0.1 | JETTO-TGLF-EM-17Feb25 |
The STEP EM 5.0.x networks (e.g. `TGLFNNukaeaModel("step", version="5.0.2")`)
use a different architecture, implemented in [`resnet_v42.py`](resnet_v42.py):
per flux, an ensemble of residual MLPs with LayerNorm, an asinh output
transform, and a post-hoc variance calibration. These take 16 inputs (adding
`VEXB_SHEAR`), with `XNUE` and `BETAE` log10-transformed internally, and run in
float32 like the ONNX models. They require a `tglfnn_ukaea` release that
distributes version 5.0.2.
