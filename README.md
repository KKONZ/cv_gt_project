# cv_gt_project

GT computer vision final project: a two-stage SVHN (Street View House Numbers) digit
detection and recognition pipeline. Region proposal (MSER / sliding-window + image
pyramid) is kept fully separate from classification (two CNNs: a from-scratch
architecture and a fine-tuned VGG16), followed by non-max suppression and a
left-to-right/top-to-bottom sequence-assembly step.

## Grading / quickstart

```
python run.py
```

Requires no arguments. Writes 5 annotated prediction images (region boxes + the
final assembled number) to `graded_images/1.png` .. `graded_images/5.png`, using the
fine-tuned VGG16 classifier (the better-performing of the two trained models) against
5 images from `data/sample_test/`.

This needs `checkpoints/vgg16.pt` (a trained checkpoint) and `data/sample_test/`
(original SVHN images + `digitStruct.json` ground-truth annotations) to already be
present - see "Data setup" below if they aren't.

## Repo layout

- `run.py` - the grading entry point described above. The only file the grader needs
  to run.
- `src/` - pipeline code:
  - `preprocess.py` - region proposal (MSER, sliding-window + image pyramid)
  - `models.py` - `ScratchCNN` (from scratch) and `VGG16Classifier` (fine-tuned,
    ImageNet-pretrained backbone)
  - `train.py` - shared training loop for both classifiers (class-weighted loss,
    cosine LR schedule, early stopping); also saves a training-curve plot and a
    test-set summary report per run to `reports/`
  - `predict.py` - region proposal -> classify -> NMS -> assemble a full pipeline
    prediction for one image
  - `evaluate.py` - per-crop 11-class classifier accuracy/precision/recall/confusion
    matrix on the held-out test split
  - `evaluate_sequence.py` - full-pipeline SEQUENCE accuracy (does the whole number
    get read correctly?), plus failure-mode breakdown and a `conf_threshold` sweep
    for diagnosing low accuracy
  - `orientation.py` / `train_orientation.py` - standalone 0/90/180/270 degree
    whole-image rotation detector, run as an optional preprocessing step
  - `cli.py` - the full development CLI (`train` / `predict` / `evaluate` /
    `evaluate-sequence` subcommands) used to actually produce the checkpoints and
    data `run.py` consumes - see below
- `data_prep/` - scripts that build the datasets from raw SVHN downloads
  (`make_sample_data.py`, `make_classification_dataset.py`,
  `make_orientation_dataset.py`) and the shared `Dataset` class (`datasets.py`)
- `notebooks/train_vgg_colab.ipynb` - Colab notebook for training both models on a
  GPU and running the evaluation/diagnostics below
- `GCP_TRAINING.md` - equivalent walkthrough for training on a GCP GPU VM instead

## Development CLI (`src/cli.py`)

```
python src/cli.py train --model {scratch,vgg16} [--epochs --batch-size --lr ...]
python src/cli.py predict --model {scratch,vgg16} --image <path> [--save-vis out.png --correct-orientation]
python src/cli.py evaluate --model {scratch,vgg16}
python src/cli.py evaluate-sequence --model {scratch,vgg16} [--max-images N]
```

Run any subcommand with `--help` for the full flag list.

## Data setup

Raw SVHN tarballs (`train.tar.gz`, `test.tar.gz`) are available at
http://ufldl.stanford.edu/housenumbers/. Once downloaded:

```
python data_prep/make_sample_data.py --train-tar <path> --test-tar <path> --n-train <N> --n-test <N>
python data_prep/make_classification_dataset.py
python data_prep/make_orientation_dataset.py   # only needed for the orientation step
```

`make_sample_data.py` curates `data/sample_{train,test}/` (full images + ground-truth
boxes) from the raw tarballs; `make_classification_dataset.py` mines the crop-level
11-class training set (`data/classification/{train,test}/`) that `cli.py train` uses.
See `GCP_TRAINING.md` for a full walkthrough of doing this at full SVHN scale on a
cloud GPU VM, and `notebooks/train_vgg_colab.ipynb` for the equivalent Colab workflow.
