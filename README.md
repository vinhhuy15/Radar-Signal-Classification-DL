<div align="center">

# RF-SpectroNet

**A sub-100k-parameter CNN that tells radar from communication signals and names the modulation from a spectrogram**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vinhhuy15/Radar-Signal-Classification-DL/blob/main/notebooks/RF_SpectroNet_Colab.ipynb)
[![Technical report](https://img.shields.io/badge/report-PDF-b31b1b.svg)](docs/RF-SpectroNet_Technical_Report.pdf)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## At a glance

| | |
|---|---|
| **Task** | 12-way classification of 224×224 RF spectrograms: 8 communication modulations + 4 radar waveforms |
| **Constraint** | ≤ 100,000 trainable parameters (course brief, HCMUTE) |
| **Model** | Stem + 5 × MBConv blocks with Coordinate Attention + avg‖max pooling head |
| **Size** | **86,196** parameters · 28.3 M MACs · 527 KiB TorchScript |
| **Held-out validation accuracy** | **90.25 %** (baseline CNN, 88,524 params: 88.30 %) |
| **Hardest classes** | QPSK, 16-QAM, BPSK, PAM4 (similar spectral envelopes) |

> [!NOTE]
> Earlier versions of this README listed **91.83 %** as validation accuracy and **89,196** parameters. The 91.83 % was measured on **all 76,800 images** (training images included), and the code here has **86,196** parameters. The fair, held-out figure is 90.25 %. See §7 of the [technical report](docs/RF-SpectroNet_Technical_Report.pdf); the Colab notebook re-evaluates on the validation split only.

## The task

<img src="docs/figures/samples.png" width="100%" alt="One spectrogram per class, and MixUp">

76,800 spectrograms (6,400 per class), provided on Kaggle for the course and not redistributed here.

* **Communication (8):** 16-QAM · B-FM · BPSK · CPFSK · DSB-AM · GFSK · PAM4 · QPSK
* **Radar (4):** Barker · LFM · Rect · Step-FM

## Architecture

### Overall network

<p align="center"><img src="docs/figures/architecture.png" width="100%" alt="RF-SpectroNet: stem, five MBConv-CA blocks, concat pooling head"></p>

A stride-2 stem and five **MBConv-CA** blocks (expansion *t* = 2) shrink the spectrogram from 3×224×224 to 128×7×7. Global average and global max pooling are concatenated into a 256-d vector, followed by dropout 0.3 and a linear layer to 12 logits. Slab heights in the figure follow the spatial resolution; below each stage are its output channels, its spatial size and its parameter count.

<details open>
<summary><b>Layer-by-layer configuration</b> (counted from <code>src/model.py</code> with PyTorch)</summary>

| Stage | Operator | *t* | *s* | Output (C×H×W) | Params | of which CA | MACs |
|---|---|:-:|:-:|---|---:|---:|---:|
| Stem | Conv 3×3 · BN · SiLU | – | 2 | 16×112×112 | 464 | – | 5.42 M |
| Block 1 | MBConv-CA 16→24 | 2 | 2 | 24×56×56 | 2,600 | 856 | 9.79 M |
| Block 2 | MBConv-CA 24→40 | 2 | 2 | 40×28×28 | 5,048 | 1,272 | 5.50 M |
| Block 3 | MBConv-CA 40→64 | 2 | 2 | 64×14×14 | 11,592 | 2,104 | 3.69 M |
| Block 4 | MBConv-CA 64→80 | 2 | 2 | 80×7×7 | 23,608 | 3,352 | 2.19 M |
| Block 5 | MBConv-CA 80→128 | 2 | 1 | 128×7×7 | 39,800 | 4,184 | 1.74 M |
| Head | GAP ‖ GMP · Dropout 0.3 · FC 256→12 | – | – | 12 | 3,084 | – | 0.003 M |
| **Total** | | | | | **86,196** | 11,768 | **28.33 M** |

MACs count multiply-accumulates of convolution and linear layers for one 224×224 input. Every block changes the channel count, so the identity shortcut of MBConv is never active in this network.
</details>

### Building blocks

<table>
<tr>
<td width="46%" align="center"><img src="docs/figures/mbconv.png" alt="MBConv-CA block"></td>
<td width="54%" align="center"><img src="docs/figures/coordatt.png" alt="Coordinate Attention"></td>
</tr>
<tr>
<td align="center"><b>(a) MBConv-CA block</b><br>1×1 expand → 3×3 depthwise (stride <i>s</i>) → Coordinate Attention → 1×1 linear projection</td>
<td align="center"><b>(b) Coordinate Attention</b><br>separate attention along the frequency (H) and time (W) axes</td>
</tr>
</table>

Coordinate Attention (Hou et al., CVPR 2021) pools each axis separately, mixes the two descriptors with a shared 1×1 convolution down to *m* = max(8, ⌊C/32⌋) channels (*m* = 8 in every block here), and re-weights the input row by row and column by column:

$$
z^h_c(i)=\frac{1}{W}\sum_{j} x_c(i,j),\qquad
z^w_c(j)=\frac{1}{H}\sum_{i} x_c(i,j),\qquad
y_c(i,j)=x_c(i,j)\,\sigma\!\big(F_h(f^h)\big)_c(i)\,\sigma\!\big(F_w(f^w)\big)_c(j)
$$

On a spectrogram, these two vectors weight individual frequency bins and time frames, which a global pool (as in Squeeze-and-Excitation) would discard.

### Training pipeline

<p align="center"><img src="docs/figures/pipeline.png" width="100%" alt="Training, model selection and export pipeline"></p>

### Design choices

* **Depthwise-separable inverted residuals** (MobileNetV2) keep parameters and compute low.
* **Coordinate Attention** pools along each spectrogram axis separately, so attention knows *which* frequency rows and *which* time columns matter. Squeeze-and-Excitation would average both away.
* **Concat pooling** (global average ‖ global max) keeps short, peaky events such as radar pulses.
* **Training recipe:** MixUp (α = 0.2), label smoothing 0.1, AdamW (lr 2e-3, wd 1e-2), cosine annealing over 80 epochs, EMA of weights (0.999) used for validation and export.

## Results

<img src="docs/figures/confusion.png" width="100%" alt="Confusion matrix and per-class F1">

| Model | Params | Held-out val. accuracy | All-images accuracy / macro-F1 |
|---|---:|---:|---:|
| Baseline CNN | 88,524 | 88.30 % | n/a |
| **RF-SpectroNet** | **86,196** | **90.25 %** | 91.83 % / 91.80 % |

* **Radar vs. communication is nearly solved:** 3 of 6,277 errors cross the boundary; LFM, Barker and Rect exceed 99 % recall.
* **Errors sit among digital modulations:** QPSK ↔ 16-QAM (≈ 9 %), BPSK ↔ PAM4 (≈ 6 %). Their spectrograms differ little, because the constellation is not visible in a magnitude spectrogram.
* **DSB-AM attracts false positives** (precision 74.5 %, recall 99.6 %).

<details>
<summary><b>Where do parameters and compute go?</b></summary>

<img src="docs/figures/complexity.png" width="100%" alt="Parameters and MACs per stage">

Blocks 4–5 hold 74 % of the parameters, while the stem and block 1, which work at high resolution, use 54 % of the multiply-accumulates.
</details>

## Quick start

### 1. Colab (no setup)

Click **Open in Colab** above → *Runtime → GPU* → run all. The notebook downloads the data with your own Kaggle token, trains, evaluates on the validation split, plots attention maps, exports the model and starts a **Gradio demo with a public link**.

### 2. Local training

```bash
git clone https://github.com/vinhhuy15/Radar-Signal-Classification-DL.git
cd Radar-Signal-Classification-DL
pip install -r requirements.txt
python src/Main.py /path/to/dataset        # or: export RADAR_DATA_DIR=/path/to/dataset
```

Writes `loss_plot.png`, `acc_plot.png`, `confusion_matrix.png` and the TorchScript model `09_DeepLearningProject_TrainedModel.pt`. A GPU is strongly recommended.

### 3. Inference

```python
import torch
from PIL import Image
from torchvision import transforms
import sys; sys.path.insert(0, "src")
from model import CLASS_NAMES

model = torch.jit.load("09_DeepLearningProject_TrainedModel.pt").eval()
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
x = tf(Image.open("assets/examples/LFM.png").convert("RGB")).unsqueeze(0)
print(CLASS_NAMES[model(x).argmax(1).item()])
```

### 4. Interactive demo

```bash
pip install gradio
python app.py --weights 09_DeepLearningProject_TrainedModel.pt --share
```

Upload a spectrogram (or click one of the 12 examples) to see class probabilities and the Coordinate Attention overlay of any block.

## Repository layout

```
src/Main.py                        training, evaluation and TorchScript export (course submission)
src/model.py                       the same network as an importable module
app.py                             Gradio demo (prediction + attention overlay)
notebooks/RF_SpectroNet_Colab.ipynb  end-to-end Colab notebook
assets/examples/                   one spectrogram per class
docs/RF-SpectroNet_Technical_Report.pdf  arXiv-style technical report
docs/technical_report/             LaTeX source of the report (arxiv.sty)
docs/diagrams/                     draw.io source of all block diagrams
docs/Report.pdf                    original course report (Vietnamese)
```

## Citation

```bibtex
@techreport{giang2026rfspectronet,
  title       = {{RF-SpectroNet}: A Sub-100k-Parameter {CNN} with Coordinate Attention for Joint Radar and Communication Signal Classification from Spectrograms},
  author      = {Giang, Vinh Huy and Pham, Dinh Phuoc and Nguyen, Quang Nhon and Doan, Nhat Hoa and Nguyen, Lam Minh Nhat},
  institution = {Ho Chi Minh City University of Technology and Engineering (HCMUTE)},
  type        = {Technical Report},
  year        = {2026},
  url         = {https://github.com/vinhhuy15/Radar-Signal-Classification-DL}
}
```

## Acknowledgements

Final project of the Machine Learning and AI course at HCMUTE, supervised by Dr. Huynh The Thien, who also provided the dataset.

## License

MIT
