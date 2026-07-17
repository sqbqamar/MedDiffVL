# MedDiffVL

Reference implementation of **MedDiffVL**, a masked-diffusion biomedical
vision-language model with adaptive confidence-guided remasking, a clinically
aware length controller, and a reliability gate.

The code is structured so the **algorithmic contributions are unit-tested** and
the **full training/inference pipeline runs end-to-end on CPU** with a tiny
stand-in backbone (no downloads), then scales to the real SigLIP-2 + LLaDA-8B
backbones on GPU.

---

## ⚠️ Reproducibility statement (please read)

This repository provides the **machinery** to train and evaluate the method. It
does **not** ship, hard-code, or guarantee the specific numbers reported in the
paper (closed-form accuracy, ECE, conversation scores, etc.), and nothing in the
code or tests asserts those values.

The reason is simple and deliberate:

* The only honest way to obtain the paper's figures is to **run the real
  pipeline** — the real LLaDA-8B / SigLIP-2 weights, the real VQA-RAD / SLAKE /
  PathVQA and instruction data, on the real hardware (4×A100-80GB in the paper).
  That produces whatever it produces.
* Any code that *guaranteed* fixed target numbers without that training would be
  fabricated reproducibility, not reproduction.

Accordingly, `scripts/evaluate_vqa.py` reports exactly what *your* model produces
on *your* data. With the CPU dummy backbone the numbers are meaningless (random
init) — that is expected. As the paper's own limitations state, the calibration
result in particular is preliminary and should be validated against post-hoc
calibrators on a disjoint split before being treated as established.

---

## Install

```bash
pip install -e .                 # core (torch, numpy, pyyaml)
pip install -e ".[dev]"          # + pytest, matplotlib
pip install -e ".[full]"         # + transformers/accelerate/pillow for real runs
```

## Run the tests

```bash
pytest -q
```

All algorithm components (forward masking, the diffusion loss, both remasking
rules, the length policy, the reliability gate, ECE, rep-4, VQA scoring) are
unit-tested, plus an end-to-end CPU smoke test that trains and generates with a
dummy backbone.

## Quickstart (CPU, no downloads)

```bash
python scripts/train.py        --dummy --stage instruction --steps 5
python scripts/generate.py     --dummy --question "What does the image show?"
python scripts/evaluate_vqa.py --dummy --out demo_metrics.json
```

## Real training (GPU)

```bash
# Stage 1: alignment (projector only)
python scripts/train.py --config configs/stage1_alignment.yaml
# Stage 2: end-to-end instruction tuning
python scripts/train.py --config configs/stage2_instruction.yaml
# Stage 3: dataset-specific VQA fine-tuning
python scripts/train.py --config configs/stage3_vqa.yaml
```

Real backbones are loaded via `transformers` (`google/siglip2-so400m-patch14-384`
and `GSAI-ML/LLaDA-8B-Instruct`); set `dummy: false` in the config. You must
provide an image-preprocessing pipeline and dataloaders for the official splits
(see the data schema below).

### Data schema (VQA)

`scripts/evaluate_vqa.py` / `load_vqa_json` expect a JSON list:

```json
[{"image": "img_0001.jpg", "question": "Is there an effusion?",
  "answer": "yes", "answer_type": "closed", "modality": "cxr"}]
```

`answer_type` is `closed` (accuracy) or `open` (token recall); `modality` is one
of `cxr, ct, mri, histology, gross, ultrasound`.

## Where the paper maps to the code

| Paper component | Module |
|---|---|
| Forward masking q_{t\|0} (Eq. 1) | `meddiffvl/diffusion/forward.py` |
| Masked-diffusion loss (Eq. 3–4) | `meddiffvl/diffusion/loss.py` |
| Adaptive remasking (Eq. 5–6) + MaskGIT baseline | `meddiffvl/diffusion/remasking.py` |
| Reverse sampler (Algorithm 1) | `meddiffvl/diffusion/sampler.py` |
| Length controller (Eq. 7) | `meddiffvl/decode/length_policy.py` |
| Reliability gate (Sec. 3.7) | `meddiffvl/decode/reliability_gate.py` |
| Alignment + ECE-surrogate losses (Sec. 3.8) | `meddiffvl/train/losses.py` |
| Multi-stage training (Sec. 4) | `meddiffvl/train/trainer.py` |
| ECE / reliability diagram | `meddiffvl/eval/calibration.py` |
| rep-4 / VQA accuracy / recall | `meddiffvl/eval/metrics.py` |
| Model assembly (SigLIP-2 + projector + LLaDA) | `meddiffvl/model/` |

## License

Apache-2.0. See `LICENSE`.
