This repository is for releasing source code of Bridging Image-level Change Presence and Pixel-level Prediction: A Cross-Granularity Supervision Network for Remote Sensing Change Detection

## Dataset Layout

The code expects the familiar dual-temporal change detection layout:

```text
DATA_DIR/
  A/
  B/
  label/
  list/
    train.txt
    test.txt
```

Each line in `train.txt` and `test.txt` is an image filename shared by `A`,
`B`, and `label`.

## Methods

Use `--method` to switch experiments:

- `pixel_sup`: only selected pixel-level labels supervise the segmentation branch.
- `mixed`: pixel-level segmentation plus image-level classification.
- `pooling`: pixel-level segmentation plus pooled pixel-response consistency.
- `cgs`: full cross-granularity supervision.

## Network

The model in `model/model.py` is written as a complete paper-style network
named `CGSNet`.

Main components:

- shared Siamese encoder for dual-temporal feature extraction;
- ResNet34 backbone with optional ImageNet pretraining;
- temporal difference enhancement at four feature scales;
- channel-spatial change attention;
- multi-scale context aggregation with dilated convolutions;
- attention-guided decoder for pixel-level change maps;
- image-level change existence branch;
- auxiliary segmentation heads for deep supervision.

## Run

```bash
python train.py \
  --data_dir F:/datasets/LEVIR-CD/ABLabel \
  --pixel_ratio 0.05 \
  --method cgs \
  --batchsize 8 \
  --trainsize 256
```

`pixel_ratio` controls the ratio of training samples that keep pixel-level
labels. All training samples still have image-level labels derived from masks.

ResNet34 uses ImageNet pretrained weights by default. To disable this for
debugging, add:

```bash
--no-pretrained
```

Outputs are saved under:

```text
output/<method>_<timestamp>/
```

## Test

Use the saved checkpoint for independent testing:

```bash
python test.py \
  --checkpoint output/cgs_xxx/model_best.pth \
  --batchsize 1 \
  --pred_dir output/cgs_xxx/pred
```

The script reads the test list from `data_dir/list/test.txt`, then reports
Precision, Recall, F1, IoU, and Acc, and saves them as
`test_metrics_bs*_thr*.json`. If `pred_dir` is not empty, binary prediction maps
are also saved to that folder.



