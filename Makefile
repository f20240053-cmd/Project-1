PY ?= python
WEIGHTS ?= runs/train/yolov8n_visdrone_640/weights/best.pt
THREADS ?= 4

.PHONY: test data train export eval bench tables analysis all
test:
	$(PY) -m pytest -q
data:
	$(PY) scripts/prepare_visdrone.py --raw data/raw --out datasets/visdrone --classes vehicles
train:
	$(PY) scripts/train.py --config configs/train.yaml
export:
	$(PY) scripts/export.py --weights $(WEIGHTS) --sizes 320 416 640 --calib-method minmax
	$(PY) scripts/export.py --weights $(WEIGHTS) --sizes 320 416 640 --calib-method percentile --exclude-head
eval:
	$(PY) scripts/evaluate.py exports/*.onnx --split val --threads $(THREADS)
bench:
	$(PY) scripts/bench.py exports/*.onnx --threads $(THREADS)
tables:
	$(PY) scripts/make_tables.py
analysis:
	$(PY) scripts/error_gallery.py exports/fp32_640.onnx
	$(PY) scripts/sensitivity.py exports/fp32_416.onnx
all: test data train export eval bench tables analysis
