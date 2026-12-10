# RF Signal Classification with a Lightweight CNN

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Final project for my deep learning course at HCMUTE. The task: classify spectrogram images of radio signals into 12 classes, with the model capped at 100k parameters. My model has 89,196 parameters and reaches 91.83% validation accuracy.

## Data

76,800 spectrograms (resized to 224x224), 12 classes:

- Communication: 16-QAM, B-FM, BPSK, CPFSK, DSB-AM, GFSK, PAM4, QPSK
- Radar: Barker, LFM, Rect, Step-FM

The dataset was provided on Kaggle for the course and is not included here. The script expects the usual `ImageFolder` layout (one folder per class).

## Model

A small MobileNet-style network: a conv stem, then five MBConv blocks with Coordinate Attention (16 → 128 channels), then global average and max pooling concatenated before the classifier.

Training setup: AdamW (lr 2e-3, weight decay 1e-2), cosine annealing over 80 epochs, MixUp (α = 0.2), label smoothing 0.1, dropout 0.3, and an EMA copy of the weights (decay 0.999) for evaluation.

## Results

| Model | Params | Val accuracy | F1 |
|---|---|---|---|
| Baseline | 88,524 | 88.30% | 89.48% |
| This model | 89,196 | 91.83% | 90.35% |

The full report is in [`docs/Report.pdf`](docs/Report.pdf).

## Running

```bash
pip install -r requirements.txt
python src/Main.py /path/to/dataset
```

You can also set `RADAR_DATA_DIR` instead of passing the path. A GPU is strongly recommended.

When training finishes, the script writes `loss_plot.png`, `acc_plot.png`, `confusion_matrix.png` and a TorchScript model `09_DeepLearningProject_TrainedModel.pt` to the current folder. The trained weights are not committed. To load them:

```python
import torch

model = torch.jit.load("09_DeepLearningProject_TrainedModel.pt").eval()
x = torch.randn(1, 3, 224, 224)  # normalized with mean = std = 0.5
pred = model(x).argmax(dim=1)
```

## Files

```
src/Main.py         training, evaluation and export
docs/Report.pdf     project report
requirements.txt
CITATION.cff
```

## License

MIT
