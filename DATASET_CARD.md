# Dataset card: VisDrone-DET (vehicle subset)

| field | value |
|---|---|
| Source | VisDrone2019-DET, AISKYEYE team, Tianjin University (github.com/VisDrone/VisDrone-Dataset) |
| Licence | Academic, non-commercial (see the dataset page) |
| Images | drone-captured stills, ~2000×1500 px, urban and suburban scenes in 14 Chinese cities |
| Classes used | `car`, `van`, `truck`, `bus` (VisDrone ids 4, 5, 6, 9) → YOLO ids 0–3. `--classes all` keeps the 10 standard classes |
| Dropped | boxes with score 0 (ignored regions), category 0 (ignored) and 11 (others), boxes < 2 px |
| Splits | official: train (6,471) / val (548) / test-dev (1,610). Fill in the counts printed by `prepare_visdrone.py` |
| Label format | YOLO txt: `class cx cy w h`, normalised to image size |
| Known issues | many very small objects (most below 32×32 px, so AP-small dominates); heavy occlusion; dense scenes stress NMS |
| Leakage policy | official splits only; the test split is used once, for the final table |

Fill in after conversion:

* Boxes per class (train / val / test): …
* Share of boxes by COCO size bucket: small … / medium … / large …
