# Edge-Optimized Tiny Vision Detector

![CI](https://github.com/YOUR_USERNAME/edge-tiny-detector/actions/workflows/ci.yml/badge.svg)

A nano-class detector (YOLOv8n / YOLO11n) is fine-tuned to find vehicles in drone imagery
(VisDrone-DET), quantized to INT8 with ONNX Runtime post-training static quantization, and
benchmarked for **accuracy against latency across input resolutions (320 / 416 / 640)**. Every
variant is scored with the same NumPy pre-processing, decoding, NMS and COCO-style mAP code.

> Runs on Linux / macOS CPUs (and optionally a Raspberry Pi, Jetson or desktop GPU). No microcontroller deployment.

## Results

<!-- generated: python scripts/make_tables.py  -> results/table.md (paste here, do not hand-edit numbers) -->
**Hardware:** _fill from results/table.md_ (CPU model, threads, provider, power mode, library versions)

| variant | input | size (MB) | mAP@0.5 | mAP@0.5:0.95 | AP small | model median (ms) | model p95 (ms) | end-to-end (ms) | FPS |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 320 | | | | | | | | |
| int8_minmax | 320 | | | | | | | | |
| fp32 | 416 | | | | | | | | |
| int8_minmax | 416 | | | | | | | | |
| fp32 | 640 | | | | | | | | |
| int8_minmax | 640 | | | | | | | | |

![pareto](results/table.pareto.png)

## What surprised me

_Write 3–5 sentences backed by evidence, for example: did INT8 speed things up on your CPU? Which
blocks were most sensitive (`results/sensitivity.json`)? Did keeping the Detect head in float
(`--exclude-head`) recover mAP? How much did AP-small fall at 320 px? Add a Netron screenshot of
the FP32 and INT8 graphs to `assets/`._

## Pipeline

```
VisDrone-DET ─► prepare_visdrone.py ─► YOLO labels + data.yaml (official train/val/test-dev splits)
             ─► train.py (COCO-pretrained yolov8n, one config)
             ─► export.py ─► fp32_{320,416,640}.onnx ─► INT8 PTQ (QDQ, per-channel, calibrated on train images)
             ─► evaluate.py (same mAP code for all) + bench.py (batch 1, warm-up, median/p95) ─► make_tables.py
             ─► error_gallery.py, sensitivity.py
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                            # box maths, NMS, decoding, mAP edge cases
# 1. data: download VisDrone2019-DET train/val/test-dev zips into data/raw/ (github.com/VisDrone/VisDrone-Dataset)
python scripts/prepare_visdrone.py --raw data/raw --out datasets/visdrone --classes vehicles
# 2. train (GPU strongly recommended: Colab / Kaggle T4)
python scripts/train.py --config configs/train.yaml
# 3. export + quantize
python scripts/export.py --weights runs/train/yolov8n_visdrone_640/weights/best.pt --sizes 320 416 640
python scripts/export.py --weights ... --sizes 320 416 640 --calib-method percentile --exclude-head
# 4. measure (pin threads; on a Pi or Jetson run this on the device)
python scripts/evaluate.py exports/*.onnx --split val
python scripts/bench.py exports/*.onnx --threads 4 --notes "laptop CPU, plugged in"
python scripts/make_tables.py
# 5. analysis
python scripts/error_gallery.py exports/fp32_640.onnx
python scripts/sensitivity.py exports/fp32_416.onnx
# final, once: test split
python scripts/evaluate.py exports/fp32_640.onnx exports/int8_minmax_640.onnx --split test
```

Or `make all`. Train on Colab: open a notebook, `git clone` this repo, `pip install -r requirements.txt`, run steps 1–3, and download `exports/`.

### Optional: TensorRT (NVIDIA GPU or Jetson)

```bash
trtexec --onnx=exports/fp32_640.onnx --fp16 --saveEngine=exports/fp16_640.engine
trtexec --onnx=exports/int8_minmax_640.onnx --int8 --saveEngine=exports/int8_640.engine   # QDQ graph: explicit quantization
trtexec --loadEngine=exports/int8_640.engine --iterations=500 --avgRuns=100
```

Without a Jetson, label Colab T4 numbers "desktop GPU", not "edge".

### QAT

The automated pipeline does post-training quantization only. If PTQ loses too much mAP, try
quantization-aware training. One route is NVIDIA Model Optimizer (QDQ insertion + fine-tune)
followed by TensorRT. Report it as an extra row with its own commit.

## Dataset card

See [`DATASET_CARD.md`](DATASET_CARD.md). It covers the source, licence, class mapping, label
policy and splits. The test split stays untouched until the final numbers.

## Limitations

* The official VisDrone splits are used. Neighbouring frames of one flight can look alike, so check
  for near-duplicates across splits before trusting small mAP differences.
* Latency numbers depend on the CPU, the thread count, the ONNX Runtime version and thermal state.
  All of these are recorded in `results/bench.json`.
* A laptop CPU is only a proxy for edge hardware, and the README labels it so.

## Licences

Code: MIT. **Ultralytics YOLO is AGPL-3.0.** That is fine for a public portfolio repo, but any
derivative use must respect the AGPL. Apache-2.0 alternatives: YOLOX-nano, torchvision
`ssdlite320_mobilenet_v3_large`. VisDrone data is for academic, non-commercial use.
