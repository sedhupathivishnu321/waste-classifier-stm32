# waste-classifier-stm32

A lightweight CNN for real-time waste classification (plastic / metal /
paper / cardboard / glass / trash), designed from the ground up for
embedded inference on **STM32H7** microcontrollers via **TensorFlow Lite
for Microcontrollers** and **STM32Cube.AI**.

This repo covers the full pipeline that runs **on your PC**:
dataset download → preprocessing → training → evaluation → INT8
quantization → C header export ready to drop into an STM32CubeIDE project.

---

## 1. Architecture

```
Input (96x96x3)
   -> Conv2D 3x3, 16 filters + BatchNorm + ReLU6
   -> Depthwise Separable Conv -> 32 channels + ReLU6
   -> MaxPool 2x2
   -> Depthwise Separable Conv -> 64 channels + ReLU6
   -> MaxPool 2x2
   -> Bottleneck (inverted residual) block, expansion=4
   -> Depthwise Separable Conv -> 96 channels + ReLU6
   -> Global Average Pooling
   -> Dropout (0.2)
   -> Dense 64 + ReLU
   -> Dense num_classes + Softmax
```

| Property        | Target                    |
|------------------|---------------------------|
| Params           | ~40k - 90k                |
| Model size (INT8)| well under 300 KB         |
| Flash            | < 350 KB                  |
| SRAM             | < 150 KB                  |
| Inference (H7@480MHz) | ~8-20 ms              |

See `models/custom_cnn.py` for the implementation.

---

## 2. Repository layout

```
waste-classifier-stm32/
├── configs/config.py          # all paths & hyperparameters in one place
├── scripts/
│   ├── download_dataset.py    # downloads TrashNet automatically
│   ├── preprocess.py          # clean, dedupe, resize, split
│   ├── train.py                # trains any of the 3 architectures
│   ├── train_distill.py        # knowledge distillation: teacher -> efficient student
│   ├── compare_models.py       # trains + benchmarks custom/transfer/hybrid side by side
│   ├── evaluate.py             # accuracy / precision / recall / F1 / confusion matrix
│   ├── export_tflite.py        # float32 + INT8 TFLite export + C header
│   └── inference.py            # run a single-image prediction on PC
├── models/
│   ├── custom_cnn.py          # tiny CNN (STM32H7 target) + MobileNetV2 transfer model
│   ├── hybrid_model.py        # CNN+SE + handcrafted multimodal features + feature-cross network
│   └── model_factory.py       # get_model(model_type, ...) selector
├── utils/
│   ├── data_utils.py           # tf.data loading + augmentation + class-weight computation
│   └── losses.py               # focal loss, label smoothing, distillation (KD) loss
├── datasets/                  # raw/ and processed/ (train/val/test) - not committed
├── checkpoints/                # trained models, logs, exported .tflite/.h
└── requirements.txt
```

---

## 3. Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.9-3.11 (TensorFlow constraint).

---

## 3.5. Model architecture options

Three architectures are available via `--model-type` on `train.py`, or all
at once via `compare_models.py`:

| `--model-type` | Description | STM32H7-ready? |
|---|---|---|
| `custom` (default) | Tiny depthwise-separable CNN (~40-90k params) | Yes — this is the deployment target |
| `transfer` | MobileNetV2 (alpha=0.35) transfer learning, frozen-then-fine-tuned | No (too large for the strict flash/RAM budget) — accuracy benchmark / future distillation teacher |
| `hybrid` | `custom`-style CNN branch **+** a handcrafted color/texture feature branch, fused with a Deep & Cross Network-style feature-cross network (`models/hybrid_model.py`) | Yes, with caveats — see below |

Run a full side-by-side comparison (trains and evaluates all three under
an identical recipe: same data, class weights, label smoothing):

```bash
python scripts/compare_models.py --epochs 25 --fine-tune-epochs 10
# or skip the slow transfer-learning run:
python scripts/compare_models.py --skip transfer
```

This writes `checkpoints/comparison/comparison_report.md` and
`comparison_results.csv` with params, estimated model size, test accuracy,
macro precision/recall/F1, and PC inference time for each architecture.

**Note on the hybrid model and TFLite export:** its handcrafted-feature
branch uses a `reshape` op (to sum paired Sobel gradients) which is
standard TFLite but slightly less common in TFLite Micro's op subset than
plain conv layers. Always test-convert (`export_tflite.py`) and check the
X-CUBE-AI "Analyze" step before assuming it deploys as easily as `custom`.

## 3.6. Getting to higher accuracy (from an 87.68%-plateau baseline to 96%+)

If your training log shows train and val accuracy converging together and
plateauing (rather than diverging, which would mean overfitting), that's a
**recipe/architecture ceiling**, not a bug — more epochs won't help.
Concretely, here's the recommended path, most-to-least impactful:

**1. Knowledge distillation (`scripts/train_distill.py`) — the biggest lever.**
Train the strong MobileNetV2 teacher first, then distill its accuracy into
an efficient student (`hybrid` or `custom`) using a combined soft+hard loss:

```bash
# Step A: train the teacher (this is the accuracy ceiling for your data)
python scripts/train.py --model-type transfer --epochs 15 --fine-tune-epochs 20

# Step B: distill into the efficient hybrid student
python scripts/train_distill.py --teacher checkpoints/best_model.keras \
    --student-type hybrid --epochs 80 --temperature 4 --alpha 0.5 --hard-loss focal

# Step C: evaluate / export the distilled student as usual
python scripts/evaluate.py --model checkpoints/distilled_student.keras
python scripts/export_tflite.py --model checkpoints/distilled_student.keras
```

The student learns from the teacher's full probability distribution over
all 6 classes (not just the correct-answer label), which transfers far
more signal per training example than hard labels alone — this is
typically what closes most of the gap between a small model's ~85-90%
ceiling and a large pretrained model's ~95%+.

**2. Focal loss instead of plain cross-entropy (`--loss focal` / `--hard-loss focal`).**
`utils/losses.py` implements categorical focal loss combined with class
weighting and label smoothing in one numerically-stable function (clips
probabilities, so no NaN/Inf even at high confidence or with smoothing).
Focal loss automatically down-weights already-easy majority-class examples
and focuses gradient on hard/rare ones (e.g. `trash`), which is usually a
stronger fix for imbalance than class weights alone.

**3. The hybrid model now includes Squeeze-and-Excitation (SE) attention**
after every conv stage, plus a third, higher-capacity stage — a cheap way
(~a few thousand extra params) to get more out of the same compute budget,
rather than just scaling width/depth blindly.

**4. Cosine-decay LR (`--cosine-lr`)** instead of `ReduceLROnPlateau`. If
your log shows the plateau LR-scheduler cutting the learning rate every
time val_loss stalls (common with a small/noisy validation set — val
accuracy jumping around a lot between epochs), a fixed cosine schedule
often trains more smoothly to a better final optimum.

**5. More data, especially for weak classes.** TrashNet alone is only
~5,000 images across 6 imbalanced classes; that's a hard data ceiling no
loss function or architecture trick fully overcomes. Add real-world images
(e.g. TACO, mapped to your 6 classes) and/or your own photos of the
weakest class specifically.

**Putting it together for a serious run:**
```bash
python scripts/train.py --model-type transfer --epochs 15 --fine-tune-epochs 25 --cosine-lr
python scripts/train_distill.py --teacher checkpoints/best_model.keras \
    --student-type hybrid --epochs 100 --hard-loss focal --temperature 4 --alpha 0.5
```

Realistic expectation: 96%+ is achievable with distillation + more/better
data; from-scratch training of `custom`/`hybrid` alone (no teacher, no
extra data) will still plateau in the high-80s/low-90s — that reflects the
dataset's information content, not a training bug.

## 4. Usage

### Step 1 - Download the dataset
Automatically downloads and stages **TrashNet** (2,527 images across
cardboard/glass/metal/paper/plastic/trash) with no account needed:

```bash
python scripts/download_dataset.py
```

Optional: also clone the TACO repo for real-world background diversity
(image download requires running TACO's own `download.py` per their terms):

```bash
python scripts/download_dataset.py --taco
```

### Step 2 - Preprocess & split
Cleans corrupted/duplicate images, resizes to 96x96, and splits 70/15/15
into `datasets/processed/{train,val,test}`:

```bash
python scripts/preprocess.py
```

### Step 3 - Train
```bash
python scripts/train.py --epochs 60 --batch-size 32
```
Outputs to `checkpoints/`: `best_model.keras`, `final_model.keras`,
`training_curves.png`, `training_log.csv`, `history.json`.

### Step 4 - Evaluate
```bash
python scripts/evaluate.py --model checkpoints/best_model.keras
```
Outputs accuracy/precision/recall/F1, a per-class report, and
`confusion_matrix.png`.

### Step 5 - Export for STM32
```bash
python scripts/export_tflite.py --model checkpoints/best_model.keras
```
Produces in `checkpoints/export/`:
- `model_float32.tflite`
- `model_int8.tflite` (fully INT8 quantized, uint8 in/out — required for TFLite Micro)
- `model_data.h` (C byte array, ready to paste into an embedded project)

### Step 6 - Test inference on PC
```bash
python scripts/inference.py --image sample.jpg
python scripts/inference.py --image sample.jpg --tflite checkpoints/export/model_int8.tflite
```

---

## 5. Deploying to STM32H7

1. Install **STM32CubeIDE** + the **X-CUBE-AI** expansion package.
2. Create/open your STM32H7 project in STM32CubeMX, add the X-CUBE-AI middleware.
3. In X-CUBE-AI, "Add network" → select `checkpoints/export/model_int8.tflite`.
4. Click **Analyze** to confirm Flash/RAM usage fits your target, then
   **Generate Code**. This produces a C inference library you call from
   `main.c`.
5. Alternatively, use **TensorFlow Lite for Microcontrollers** directly:
   include `model_data.h` and link against the `tflite-micro` library,
   feeding camera frames (e.g. OV2640) resized to 96x96x3 as input.

Suggested pipeline on-device: Camera capture → resize/crop to 96x96 →
model inference → softmax argmax → decision logic → servo/sorting
actuation → optional LoRa/UART telemetry to a dashboard.

---

## 6. Dataset notes

- **TrashNet** (default, auto-downloaded): 6 classes, ~2,527 images,
  clean staged-background photos — good for a baseline.
- For stronger real-world generalization, add **TACO** (real backgrounds,
  60+ raw categories — map down to your 6 target classes) and your own
  photos captured at the deployment site (recommended: 300-1000 images
  per class from the actual camera/lighting you'll use).
- Recommended augmentations (already wired into `utils/data_utils.py`):
  random rotation, horizontal flip, zoom, translation, brightness/contrast
  jitter.

---

## 7. License

MIT — see `LICENSE`.
