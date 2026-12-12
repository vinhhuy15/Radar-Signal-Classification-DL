"""Generate the report's block diagrams as one multi-page draw.io file.

Pages: pipeline, architecture, mbconv, coordatt.
Numbers (shapes, parameters) are those of src/Main.py, counted with PyTorch.
"""
import base64, io, sys
from PIL import Image
from drawio_lib import Page, save, C

SAMPLE = sys.argv[1]  # path to one spectrogram PNG used as the input thumbnail
OUT = sys.argv[2]

im = Image.open(SAMPLE).convert("L").resize((96, 96))
im = im.point(lambda v: v)  # keep grey
buf = io.BytesIO(); im.save(buf, format="PNG")
B64 = base64.b64encode(buf.getvalue()).decode()

pages = []

# ------------------------------------------------------------------ pipeline
p = Page("pipeline")
ds = p.shape(0, 20, 116, 62, "<b>RF spectrogram<br>dataset</b><br>76,800 images<br>12 classes",
             "cylinder3;boundedLbl=1;size=8", kind="data", fs=10)
sp = p.box(140, 26, 96, 50, "<b>random_split</b><br>80/20, seed 42", kind="input", fs=10)
p.edge(ds, sp)
p.group(280, 0, 452, 196, "Training loop  (80 epochs, batch 32)", fs=10)
aug = p.box(292, 30, 108, 62, "<b>Augment</b><br>H-flip, ColorJitter 0.2<br>Normalize μ=σ=0.5", kind="data", fs=9)
mix = p.box(418, 30, 84, 62, "<b>MixUp</b><br>λ ~ Beta(0.2, 0.2)", kind="data", fs=10)
mdl = p.box(520, 30, 88, 62, "<b>BasicCNN</b> f<sub>θ</sub><br>86.2k params", kind="conv", fs=10)
los = p.box(628, 30, 92, 62, "<b>Loss</b><br>mixed CE with<br>label smoothing 0.1", kind="head", fs=10)
opt = p.box(628, 118, 92, 66, "<b>AdamW</b><br>lr 2e-3, wd 1e-2<br>cosine → 1e-6", kind="op", fs=10)
ema = p.box(418, 118, 84, 66, "<b>EMA copy</b><br>θ<sub>EMA</sub> ← 0.999 θ<sub>EMA</sub><br>+ 0.001 θ", kind="ema", fs=9)
p.edge(sp, aug, exit=(1, 0.5), entry=(0, 0.5), points=[(258, 51), (258, 61)])
p.text(236, 0, 50, 28, "train<br>61,440", fs=9, color="#555555")
p.edge(aug, mix); p.edge(mix, mdl); p.edge(mdl, los)
p.edge(los, opt, "∇θ", fs=10)
p.edge(opt, mdl, "update θ", exit=(0, 0.5), entry=(0.7, 1), points=[(582, 151)], fs=9)
p.edge(mdl, ema, "every step", exit=(0.25, 1), entry=(0.5, 0), points=[(542, 106), (460, 106)], fs=9)
p.group(0, 214, 732, 92, "Validation, model selection and export", fs=10)
val = p.box(10, 244, 96, 50, "Validation split<br>15,360 images", kind="input", fs=10)
ev = p.box(150, 244, 116, 50, "<b>Evaluate EMA model</b><br>every epoch", kind="ema", fs=10)
best = p.box(310, 244, 116, 50, "<b>Keep best</b><br>val-accuracy weights", kind="op", fs=10)
met = p.box(470, 244, 100, 50, "Metrics, curves,<br>confusion matrix", kind="op", fs=10)
exp = p.box(614, 244, 108, 50, "<b>TorchScript</b><br>trace → .pt", kind="head", fs=10)
p.edge(sp, val, "val 15,360", exit=(0.5, 1), entry=(0.5, 0), points=[(188, 140), (58, 140)], fs=9)
p.edge(val, ev); p.edge(ev, best); p.edge(best, met); p.edge(met, exp)
p.edge(ema, ev, "θ<sub>EMA</sub>", exit=(0, 0.5), entry=(0.5, 0), points=[(208, 151)], dashed=True, fs=10,
       style="html=1;")
pages.append(p)

# ------------------------------------------------------------------ architecture
a = Page("architecture")
Y = 150
img = a.shape(0, Y - 30, 60, 60, "", f"image;image=data:image/png,{B64};imageAspect=0", kind="input")
a.text(-10, Y - 52, 80, 18, "<b>Input</b>", fs=11)
D, PR = Y + 80, Y + 112
a.text(-10, D, 80, 30, "C=3<br>224²", fs=10)
a.text(-40, PR, 90, 16, "params:", fs=10, color="#b85450", align="right")
slabs = [
    ("stem", 30, 150, "conv", "Conv 3×3, s=2", 16, 112, "0.5k", "Stem"),
    ("mb1", 32, 128, "attn", "MBConv-CA", 24, 56, "2.6k", "s=2"),
    ("mb2", 36, 108, "attn", "MBConv-CA", 40, 28, "5.0k", "s=2"),
    ("mb3", 40, 92, "attn", "MBConv-CA", 64, 14, "11.6k", "s=2"),
    ("mb4", 44, 80, "attn", "MBConv-CA", 80, 7, "23.6k", "s=2"),
    ("mb5", 50, 80, "attn", "MBConv-CA", 128, 7, "39.8k", "s=1"),
]
xs = [84, 146, 202, 262, 326, 396]
ids = []; prev = img
for (nm, w, h, kind, inside, c, hw, par, s), x in zip(slabs, xs):
    i = a.box(x, Y - h / 2, w, h, inside, kind=kind, fs=10, style="horizontal=0;", rounded=False)
    a.text(x - 16, Y - h / 2 - 18, w + 32, 16, s, fs=10, color="#555555", bold=(s == "Stem"))
    a.text(x - 16, D, w + 32, 30, f"C={c}<br>{hw}²", fs=10)
    a.text(x - 16, PR, w + 32, 16, par, fs=10, color="#b85450")
    a.edge(prev, i); ids.append(i); prev = i
a.group(134, Y - 100, 326, 236, "5 × MBConv-CA  (expansion t = 2)", kind="group", fs=10, align="center")
gap = a.box(478, Y - 46, 54, 34, "GAP", kind="pool", fs=10)
gmp = a.box(478, Y + 12, 54, 34, "GMP", kind="pool", fs=10)
a.edge(ids[-1], gap, exit=(1, 0.5), entry=(0, 0.5)); a.edge(ids[-1], gmp, exit=(1, 0.5), entry=(0, 0.5))
cat = a.ellipse(550, Y - 15, 30, "C", kind="pool", fs=12)
a.edge(gap, cat, entry=(0.5, 0)); a.edge(gmp, cat, entry=(0.5, 1))
a.text(578, Y - 20, 24, 14, "256", fs=9, color="#555555")
head = a.box(602, Y - 30, 76, 60, "Dropout 0.3<br><b>FC</b> 256→12", kind="head", fs=10)
a.edge(cat, head)
out = a.box(698, Y - 30, 50, 60, "12<br>logits", kind="input", fs=10)
a.edge(head, out)
a.text(470, D, 120, 30, "concat pooling<br>(avg ∥ max)", fs=10, italic=True, color="#555555")
a.text(600, PR, 80, 16, "3.1k", fs=10, color="#b85450")
pages.append(a)

# ------------------------------------------------------------------ MBConv-CA block
m = Page("mbconv")
cx, W = 60, 170
x_in = m.text(cx, 0, W, 34, "<b>x</b>  ∈ ℝ<sup>C<sub>in</sub>×H×W</sup>", fs=11)
e1 = m.box(cx, 56, W, 44, "<b>Conv 1×1</b> (C<sub>in</sub>→tC<sub>in</sub>)<br>BN · SiLU", kind="conv", fs=11)
e2 = m.box(cx, 134, W, 44, "<b>DWConv 3×3</b>, stride s<br>BN · SiLU", kind="dw", fs=11)
e3 = m.box(cx, 212, W, 44, "<b>Coordinate Attention</b><br>(Fig. b)", kind="attn", fs=11)
e4 = m.box(cx, 290, W, 44, "<b>Conv 1×1</b> (tC<sub>in</sub>→C<sub>out</sub>)<br>BN, no activation", kind="conv", fs=11)
add = m.ellipse(cx + W / 2 - 14, 362, 28, "+", fs=16)
y_out = m.text(cx, 412, W, 34, "<b>y</b>  ∈ ℝ<sup>C<sub>out</sub>×H/s×W/s</sup>", fs=11)
m.edge(x_in, e1); m.edge(e1, e2); m.edge(e2, e3); m.edge(e3, e4); m.edge(e4, add); m.edge(add, y_out)
m.edge(x_in, add, "", exit=(0, 0.5), entry=(0, 0.5), points=[(20, 17), (20, 376)], dashed=True, color="#888888")
m.text(-40, 170, 56, 80, "identity<br>if s=1 and<br>C<sub>in</sub>=C<sub>out</sub>", fs=10, color="#888888", italic=True)
for yy, t in [(108, "tC<sub>in</sub>×H×W"), (186, "tC<sub>in</sub>×H/s×W/s"), (264, "tC<sub>in</sub>×H/s×W/s"),
              (340, "C<sub>out</sub>×H/s×W/s")]:
    m.text(cx + W / 2 + 6, yy - 2, 110, 22, t, fs=10, align="left", color="#555555")
m.group(-46, 40, 330, 356, "MBConv-CA", fs=11)
m.text(150, 44, 130, 16, "t = 2", fs=10, color="#555555", align="right")
pages.append(m)

# ------------------------------------------------------------------ Coordinate attention
c = Page("coordatt")
xin = c.text(90, 0, 160, 32, "<b>x</b>  ∈ ℝ<sup>C×H×W</sup>", fs=11)
ph = c.box(20, 56, 130, 44, "<b>X Avg Pool</b><br>average over W", kind="pool", fs=11)
pw = c.box(190, 56, 130, 44, "<b>Y Avg Pool</b><br>average over H", kind="pool", fs=11)
c.edge(xin, ph, exit=(0.5, 1), entry=(0.5, 0)); c.edge(xin, pw, exit=(0.5, 1), entry=(0.5, 0))
cat = c.box(20, 136, 300, 48, "<b>Concat</b> → <b>Conv 1×1</b> (C→m) → BN · SiLU", kind="conv", fs=11)
c.edge(ph, cat, exit=(0.5, 1), entry=(65 / 300, 0)); c.edge(pw, cat, exit=(0.5, 1), entry=(235 / 300, 0))
c.text(90, 104, 70, 26, "C×H×1", fs=10, color="#555555", align="left")
c.text(260, 104, 90, 26, "C×W×1 (permuted)", fs=10, color="#555555", align="left")
spl = c.box(130, 218, 80, 28, "Split", kind="op", fs=11)
c.edge(cat, spl)
c.text(176, 186, 170, 30, "m×(H+W)×1<br>m = max(8, ⌊C/32⌋) = 8 here", fs=10, color="#555555", align="left")
gh = c.box(20, 270, 130, 44, "<b>Conv 1×1</b> (m→C)<br>Sigmoid", kind="attn", fs=11)
gw = c.box(190, 270, 130, 44, "<b>Conv 1×1</b> (m→C)<br>Sigmoid", kind="attn", fs=11)
c.edge(spl, gh, exit=(0, 0.5), entry=(0.5, 0)); c.edge(spl, gw, exit=(1, 0.5), entry=(0.5, 0))
rw = c.box(20, 350, 300, 44, "<b>Re-weight</b>:  y = x ⊙ a<sup>h</sup> ⊙ a<sup>w</sup>", kind="op", fs=11)
c.edge(gh, rw, exit=(0.5, 1), entry=(65 / 300, 0)); c.edge(gw, rw, exit=(0.5, 1), entry=(235 / 300, 0))
c.text(90, 318, 70, 26, "a<sup>h</sup>: C×H×1", fs=10, color="#555555", align="left")
c.text(260, 318, 80, 26, "a<sup>w</sup>: C×1×W", fs=10, color="#555555", align="left")
c.edge(xin, rw, exit=(0, 0.5), entry=(0, 0.5), points=[(-10, 16), (-10, 372)], dashed=True, color="#888888")
c.text(-44, 196, 30, 20, "x", fs=11, color="#888888", italic=True)
yout = c.text(90, 414, 160, 30, "<b>y</b>  ∈ ℝ<sup>C×H×W</sup>", fs=11)
c.edge(rw, yout)
pages.append(c)

save(pages, OUT)
print("wrote", OUT)
