# Tandem-DETR

Tandem-DETR extends D-FINE with a backbone stem feature level and bidirectional
fusion between the stem and P2 features. This release contains the N, S, M, L
and XL models for VisDrone2019-DET.

## Updates

* Release Tandem-DETR-N and S (HGNetv2-B0): configs, weights, T4/A40 TensorRT engines and benchmark logs ([v2.0](https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/tag/v2.0)).
* [2026.10.29] Release weights for Tandem-DETR-M, L, XL and StemFusion, with eval logs and TensorRT engines for T4 and A40 ([v1.0](https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/tag/v1.0)).
* [2026.10.23] Release Tandem-DETR-M, L and XL for VisDrone2019-DET, with training, evaluation and ONNX export.

## Results

VisDrone2019-DET val, 800x800, COCO metrics (maxDets=100). N and S each report one training run.

| Model | Backbone | Params | AP | AP50 | AP75 | AP_S | AP_M | AP_L |
|---|---|---|---|---|---|---|---|---|
| Tandem-DETR-N | HGNetv2-B0 | 4.8M | [33.6][tandem_detr_n_visdrone.pth] | 53.5 | 35.2 | 26.0 | 43.1 | 49.4 |
| Tandem-DETR-S | HGNetv2-B0 | 13.5M | [37.2][tandem_detr_s_visdrone.pth] | 58.4 | 39.1 | 29.5 | 47.3 | 53.2 |
| StemFusion | HGNetv2-B2 | 23.9M | [38.8][stemfusion_visdrone.pth] | 60.8 | 41.0 | 30.5 | 49.4 | 56.6 |
| Tandem-DETR-M | HGNetv2-B2 | 26.0M | [39.9][tandem_detr_m_visdrone.pth] | 62.1 | 42.3 | 31.3 | 50.8 | 62.5 |
| Tandem-DETR-L | HGNetv2-B4 | 38.5M | [40.4][tandem_detr_l_visdrone.pth] | 63.0 | 42.9 | 32.5 | 51.5 | 59.8 |
| Tandem-DETR-XL | HGNetv2-B5 | 79.0M | [41.3][tandem_detr_x_visdrone.pth] | 63.9 | 44.1 | 32.9 | 52.3 | 59.5 |

Params are counted after `deploy()`.

## Latency

TensorRT 10.13.2.6, FP16, 800x800, batch 1. Latency in ms (mean ± std).

| Model | Params | AP | TRT AP (T4) | T4 | TRT AP (A40) | A40 |
|---|---|---|---|---|---|---|
| **Tandem-DETR-N** | 4.8M | 33.6 | [33.4][tandem_detr_n.t4.ap.json] | [11.3 ± 0.2][tandem_detr_n.t4.fp16.engine] | [33.4][tandem_detr_n.a40.ap.json] | [5.05 ± 0.01][tandem_detr_n.a40.fp16.engine] |
| **Tandem-DETR-S** | 13.5M | 37.2 | [37.0][tandem_detr_s.t4.ap.json] | [20.2 ± 0.2][tandem_detr_s.t4.fp16.engine] | [36.9][tandem_detr_s.a40.ap.json] | [7.84 ± 0.01][tandem_detr_s.a40.fp16.engine] |
| Dome-DETR-M | 23.9M | 38.1 | [37.8][dome_detr_m.t4.ap.json] | [35.9 ± 1.0][dome_detr_m.t4.fp16.engine] | [37.8][dome_detr_m.a40.ap.json] | [13.85 ± 0.07][dome_detr_m.a40.fp16.engine] |
| Dome-DETR-M + stem | 27.9M | 38.9 | [38.6][dome_detr_m_stem.t4.ap.json] | [53.5 ± 0.8][dome_detr_m_stem.t4.fp16.engine] | [38.7][dome_detr_m_stem.a40.ap.json] | [20.52 ± 0.09][dome_detr_m_stem.a40.fp16.engine] |
| **StemFusion** | **23.9M** | **38.8** | **[38.5][stemfusion.t4.ap.json]** | **[27.8 ± 0.4][stemfusion.t4.fp16.engine]** | **[38.5][stemfusion.a40.ap.json]** | **[9.85 ± 0.03][stemfusion.a40.fp16.engine]** |
| **Tandem-DETR-M** | **26.0M** | **39.9** | **[39.6][tandem_detr_m.t4.ap.json]** | **[32.3 ± 0.4][tandem_detr_m.t4.fp16.engine]** | **[39.6][tandem_detr_m.a40.ap.json]** | **[11.20 ± 0.03][tandem_detr_m.a40.fp16.engine]** |
| Dome-DETR-L | 36.0M | 38.2 | [37.7][dome_detr_l.t4.ap.json] | [30.5 ± 0.5][dome_detr_l.t4.fp16.engine] | [37.7][dome_detr_l.a40.ap.json] | [13.78 ± 0.08][dome_detr_l.a40.fp16.engine] |
| Dome-DETR-L + stem | 40.7M | 39.6 | [39.3][dome_detr_l_stem.t4.ap.json] | [60.7 ± 4.3][dome_detr_l_stem.t4.fp16.engine] | [39.3][dome_detr_l_stem.a40.ap.json] | [22.70 ± 0.08][dome_detr_l_stem.a40.fp16.engine] |
| **Tandem-DETR-L** | **38.5M** | **40.4** | **[40.2][tandem_detr_l.t4.ap.json]** | **[37.3 ± 0.5][tandem_detr_l.t4.fp16.engine]** | **[40.3][tandem_detr_l.a40.ap.json]** | **[12.86 ± 0.04][tandem_detr_l.a40.fp16.engine]** |
| **Tandem-DETR-XL** | **79.0M** | **41.3** | **[41.1][tandem_detr_x.t4.ap.json]** | **[74.6 ± 1.4][tandem_detr_x.t4.fp16.engine]** | **[41.2][tandem_detr_x.a40.ap.json]** | **[22.83 ± 0.19][tandem_detr_x.a40.fp16.engine]** |

For N and S, latency covers engine execution timed with CUDA events. We pool both passes (5 repetitions of 200 images per pass) and report the mean and standard deviation across 2,000 timings. TensorRT AP uses all 548 validation images. Click a latency to download the engine or an AP value to inspect the evaluation result.

Timing logs for [N on T4][tandem_detr_n.t4.latency.json], [N on A40][tandem_detr_n.a40.latency.json], [S on T4][tandem_detr_s.t4.latency.json] and [S on A40][tandem_detr_s.a40.latency.json].

Dome-DETR-M keeps its window attention in FP32.
The XL engines keep 76 numerically sensitive layers in FP32.

The Tandem-DETR engines were built from ONNX graphs
exported with a rewrite that is not part of this release. Engines built from
`tools/deployment/export_onnx.py` run at about 39 / 44 / 82 ms (M / L / XL)
on T4. With the same public exporter, N and S take 13.7 and 27.3 ms on T4 and reach 33.4 and 37.0 TensorRT AP, respectively.

## Cross-dataset

We evaluate the VisDrone2019-DET checkpoints without target fine-tuning. We align predictions with each target label space and ignore unmapped categories. Each column reports AP50. Avg gives equal weight to each of the seven datasets.

| Model | TinyPerson | SeaDronesSee | MAVREC | VTUAV | DroneVehicle | AI-TOD-v2 | KITTI | Avg |
|---|---|---|---|---|---|---|---|---|
| Dome-DETR-M | 27.1 | 10.1 | 50.2 | 41.5 | 43.3 | 40.0 | 31.0 | 34.8 |
| Dome-DETR-M + stem | 29.4 | 16.5 | 54.9 | 41.0 | 46.7 | 42.8 | 30.5 | 37.4 |
| **Tandem-DETR-M** | **29.9** | **19.0** | **54.9** | **40.7** | **47.4** | **40.1** | **32.3** | **37.8** |
| Dome-DETR-L | 27.1 | 10.2 | 53.2 | 41.8 | 44.3 | 42.1 | 32.1 | 35.8 |
| Dome-DETR-L + stem | 27.9 | 11.8 | 54.7 | 42.5 | 44.3 | 43.7 | 37.2 | 37.5 |
| **Tandem-DETR-L** | **28.9** | **14.9** | **55.5** | **42.1** | **49.0** | **40.0** | **38.9** | **38.5** |
| **Tandem-DETR-XL** | **30.8** | **15.7** | **61.5** | **42.2** | **51.3** | **45.2** | **43.2** | **41.4** |

### Target splits and evaluated categories

Class names follow the VisDrone vocabulary.

| Target | Split and imagery | Images | Evaluated categories |
|---|---|---:|---|
| TinyPerson | Test, excluding background-only images | 811 | pedestrian |
| SeaDronesSee-v2 | Validation | 1,547 | people |
| MAVREC | Aerial test | 1,614 | pedestrian, bicycle, car, van, truck, bus |
| VTUAV | RGB detection test | 5,378 | pedestrian |
| DroneVehicle | RGB test | 8,980 | car, van, truck, bus |
| AI-TOD-v2 | Test | 14,018 | pedestrian, car |
| KITTI | Clean RGB, local validation split (`ImageSets/Main/val.txt`) | 3,741 | pedestrian, car, van, truck |

For KITTI, we report COCO-style AP50 averaged over the four shared categories.

## Qualitative comparison

Both figures show VisDrone2019-DET validation image `0000295_02000_d_0000031`. We selected this crowded intersection to illustrate a clear gain. V4 uses two P2-derived streams. V6 is Tandem-DETR-M.

![Detections and enlarged street regions for V4 and V6](figures/detections.jpg)

At a score threshold of 0.40 and IoU of 0.50, V4 matches 198 of 311 objects and V6 matches 214. Each model finds some objects the other misses.

![Stride-4 decoder features and query scores for the same scene](figures/features.jpg)

The top row shows V4 and the bottom row shows V6. The panels visualize both streams using principal components, feature magnitudes, residual energy and query scores. Residual energy highlights locations where a linear fit from one stream poorly predicts the other. These spatial diagnostics complement the dataset-level CKA comparison.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.10.0 and torchvision 0.25.0 (CUDA 12.6).

## Dataset

Extract the VisDrone2019-DET training and validation sets under
`dataset/VisDrone2019/`, naming the split directories `DET-train` and `DET-val`:

```text
dataset/VisDrone2019/
├── DET-train/
│   ├── images/
│   │   └── <image_id>.jpg
│   └── annotations/
│       └── <image_id>.txt
├── DET-val/
│   ├── images/
│   │   └── <image_id>.jpg
│   └── annotations/
│       └── <image_id>.txt
└── annotations_coco/                 # generated by the conversion command
    ├── VisDrone2019-DET_train_coco.json
    └── VisDrone2019-DET_val_coco.json
```

Each image must have a matching annotation file with the same filename stem.
Generate `annotations_coco/` and the two COCO-format JSON files from the
repository root:

```bash
python tools/dataset/visdrone2coco.py --root dataset/VisDrone2019
```

## Train

```bash
python train.py -c configs/tandem/tandem_m.yml --seed 0 --output-dir output/tandem_m
```

The HGNetv2 backbone weights are downloaded automatically for a new training run.
Add `-r output/tandem_m/last.pth` to resume. Configs for N, S, M, L and XL
are `configs/tandem/tandem_{n,s,m,l,x}.yml`; Slurm wrappers are in `scripts/`.

## Evaluate

```bash
python train.py -c configs/tandem/tandem_m.yml --test-only \
    -r output/tandem_m/best_stg2.pth
```

Evaluation and export use the checkpoint produced by training above. Resume,
evaluation and export restore the backbone from that checkpoint.

## Inference and ONNX

```bash
pip install -r tools/deployment/requirements.txt opencv-python-headless
python tools/inference/torch_inf.py -c configs/tandem/tandem_m.yml \
    -r output/tandem_m/best_stg2.pth -i image.jpg
python tools/deployment/export_onnx.py -c configs/tandem/tandem_m.yml \
    -r output/tandem_m/best_stg2.pth -o output/tandem_m/model.onnx --verify
python tools/inference/onnx_inf.py --onnx output/tandem_m/model.onnx --input image.jpg
```

Export uses the configuration's input size (800x800) and batch 1 by default.
Add `--dynamic-batch` to export a variable batch dimension; with `--verify`,
batches 1 and 2 are compared against PyTorch. Spatial dimensions remain fixed.
Inputs are RGB float32 in [0, 1], resized directly without padding, and int64
`orig_target_sizes` in (width, height) order. Outputs are `labels`, `boxes`
(xyxy in original-image pixels) and `scores`. Simplification is optional:
install `onnxsim` and add `--simplify`.

```bash
python tools/benchmark/get_info.py -c configs/tandem/tandem_m.yml
python tools/export_weights.py output/tandem_m/best_stg2.pth output/tandem_m/weights.pth
```

TensorRT, OpenVINO and C++ examples are inherited from upstream and are not
part of the validated Tandem-DETR inference path.

## Acknowledgement

This work builds on [D-FINE](https://github.com/Peterande/D-FINE),
[RT-DETR](https://github.com/lyuwenyu/RT-DETR) and
[Dome-DETR](https://github.com/RicePasteM/Dome-DETR). We thank the authors.

## License

Apache-2.0, see `LICENSE` and `NOTICE`.

[tandem_detr_n.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_n.t4.fp16.engine
[tandem_detr_n.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_n.t4.ap.json
[tandem_detr_n.t4.latency.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_n.t4.latency.json
[tandem_detr_n.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_n.a40.fp16.engine
[tandem_detr_n.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_n.a40.ap.json
[tandem_detr_n.a40.latency.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_n.a40.latency.json
[tandem_detr_s.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_s.t4.fp16.engine
[tandem_detr_s.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_s.t4.ap.json
[tandem_detr_s.t4.latency.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_s.t4.latency.json
[tandem_detr_s.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_s.a40.fp16.engine
[tandem_detr_s.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_s.a40.ap.json
[tandem_detr_s.a40.latency.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_s.a40.latency.json
[tandem_detr_n_visdrone.pth]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_n_visdrone.pth
[tandem_detr_s_visdrone.pth]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v2.0/tandem_detr_s_visdrone.pth
[stemfusion_visdrone.pth]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/stemfusion_visdrone.pth
[tandem_detr_m_visdrone.pth]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_m_visdrone.pth
[tandem_detr_l_visdrone.pth]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_l_visdrone.pth
[tandem_detr_x_visdrone.pth]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_x_visdrone.pth
[dome_detr_m.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m.t4.ap.json
[dome_detr_m.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m.t4.fp16.engine
[dome_detr_m.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m.a40.ap.json
[dome_detr_m.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m.a40.fp16.engine
[dome_detr_m_stem.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m_stem.t4.ap.json
[dome_detr_m_stem.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m_stem.t4.fp16.engine
[dome_detr_m_stem.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m_stem.a40.ap.json
[dome_detr_m_stem.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_m_stem.a40.fp16.engine
[stemfusion.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/stemfusion.t4.ap.json
[stemfusion.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/stemfusion.t4.fp16.engine
[stemfusion.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/stemfusion.a40.ap.json
[stemfusion.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/stemfusion.a40.fp16.engine
[tandem_detr_m.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_m.t4.ap.json
[tandem_detr_m.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_m.t4.fp16.engine
[tandem_detr_m.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_m.a40.ap.json
[tandem_detr_m.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_m.a40.fp16.engine
[dome_detr_l.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l.t4.ap.json
[dome_detr_l.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l.t4.fp16.engine
[dome_detr_l.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l.a40.ap.json
[dome_detr_l.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l.a40.fp16.engine
[dome_detr_l_stem.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l_stem.t4.ap.json
[dome_detr_l_stem.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l_stem.t4.fp16.engine
[dome_detr_l_stem.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l_stem.a40.ap.json
[dome_detr_l_stem.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/dome_detr_l_stem.a40.fp16.engine
[tandem_detr_l.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_l.t4.ap.json
[tandem_detr_l.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_l.t4.fp16.engine
[tandem_detr_l.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_l.a40.ap.json
[tandem_detr_l.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_l.a40.fp16.engine
[tandem_detr_x.t4.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_x.t4.ap.json
[tandem_detr_x.t4.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_x.t4.fp16.engine
[tandem_detr_x.a40.ap.json]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_x.a40.ap.json
[tandem_detr_x.a40.fp16.engine]: https://github.com/KyoukoChan-SSS/Tandem-DETR/releases/download/v1.0/tandem_detr_x.a40.fp16.engine
