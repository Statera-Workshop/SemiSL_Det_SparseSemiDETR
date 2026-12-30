# SemiSL_Det_SparseSemiDETR

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.detection` |
| Learning paradigm (method) | semi_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 2/2 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI object images 128 x 416, 10 % labelled |
| Verdict | **pass** - converged, above the 10 % supervised reference |
| Metric | val mAP at IoU 0.5 (3 classes) = **0.2988** (reference: chance / trivial baseline = 0.2915) |
| Training loss, first 10 % → last 10 % | 2.36103 → 0.13471 |
| Compute | 0.614 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 2/2 pass |

![training loss](results/curve.png)

## Notes

Sparse Semi-DETR (Shehzadi et al. 2024): queries refined with high-resolution features of the teacher boxes, and a filter that keeps pseudo boxes by score and matching stability. Workshop: one-to-many stage as in Semi-DETR; class AP [0.562, 0.24, 0.095], reference [0.52, 0.222, 0.132]; 300 labelled / 2700 unlabelled images, 15000 steps, 760638 pseudo boxes, last thresholds [0.2, 0.2, 0.21]; peak VRAM 1.0 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/semidetr4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/semidetr4.py --model sparse_semi_detr
python - <<'EOF'
import json; print(json.load(open("runs/sdet4_sparse_semi_detr/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
