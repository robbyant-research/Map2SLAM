# Third-Party Notices

Original Map2SLAM contributions use [Apache-2.0](LICENSE). Third-party
components retain the licenses listed below. The adapted SALAD source remains
GPL-3.0-only; the Apache license does not replace its terms.

## LingBot-Map

- Source: [Robbyant/lingbot-map](https://github.com/Robbyant/lingbot-map).
- License: [Apache-2.0](licenses/LingBot-Map-Apache-2.0.txt).
- Included source: `libs/lingbot_map/`.
- Upstream LingBot-Map includes prediction heads derived from Meta Platforms'
  DINOv2 and VGGT projects under `libs/lingbot_map/heads/`.
- Adaptations: streaming caches, CUDA-graph-compatible inference, compiled
  tracking blocks, optional spatial K/V sampling, attention integration,
  rotary kernels preserving intermediate
  rounding, and prediction-head precision controls. The bundled model omits
  unused upstream sequence runners, window stitching, and the FlashInfer backend;
  Map2SLAM manages its own sequence and window lifecycle.
- [Oxford preparation](scripts/data/prepare_oxford.py) adapts the upstream
  cam0 calibration, rectification and camera-pose conversion.

## Oxford TLS visibility

The visibility filter in [points_visibility](scripts/data/points_visibility/) is
adapted from CMRNet by Daniele Cattaneo, Università degli studi di Milano-Bicocca,
iralab (2020), under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The CUDA binding and kernel retain the quadrant visibility filter. Map2SLAM adds
`frustum_cull.cu` for nearest-point projection and a NumPy implementation of the
visibility filter in [oxford_projection.py](scripts/data/oxford_projection.py).

## SALAD

- Source: [serizba/salad](https://github.com/serizba/salad), release `v1.0.0`.
- License: [GPL-3.0-only](licenses/SALAD-GPL-3.0.txt).
- Included source: [retrieval head](src/map2slam/inference/retrieval_head.py).
- Adaptation: a standalone aggregation head using cached LingBot-Map tokens,
  without training or Lightning dependencies. The source retains its
  modification notice.
- The GPL terms apply to the adapted source and to distribution of a combined
  work where required. See the [Apache/GPL compatibility explanation](https://www.apache.org/licenses/GPL-compatibility.html).

## SageAttention

- Source: [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention),
  commit `d1a57a5`.
- License: [Apache-2.0](licenses/SageAttention-Apache-2.0.txt).
- Included adaptation: [CUDA stream patch](scripts/install/sage_current_stream.patch)
  for the Ada attention kernel.
- Build instructions: [README](README.md#installation).

## GTSAM / RiSAM

- Source: [borglab/gtsam](https://github.com/borglab/gtsam).
- License: [BSD-3-Clause](licenses/GTSAM-BSD-3-Clause.txt).
- [Build script](scripts/install/build_gtsam_bindings.sh) fetches pinned
  upstream source, applies a Dogleg termination guard, and builds unified
  GTSAM/RiSAM bindings.
- Included binding source: `src/map2slam/optimization/native/`.

## evo

- Source: [MichaelGrupp/evo](https://github.com/MichaelGrupp/evo).
- License: GPL-3.0.
- Installed through the `eval` or `viz` extra; no source is copied
  into this repository.

## Libertinus Sans

- Source: [alerque/libertinus](https://github.com/alerque/libertinus).
- License: [SIL Open Font License 1.1](src/map2slam/visualization/fonts/OFL.txt).
- The unmodified `LibertinusSans-Regular.ttf` is bundled for figure and video
  text.
