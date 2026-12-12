"""Gradio demo: classify an RF spectrogram and show where the model looks.

    pip install -r requirements.txt gradio
    python app.py --weights 09_DeepLearningProject_TrainedModel.pt

``--weights`` accepts the TorchScript file written by ``src/Main.py`` or a plain
``state_dict`` saved with ``torch.save(model.state_dict(), ...)``.
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from model import BasicCNN, CLASS_NAMES, RADAR_CLASSES, IMAGE_SIZE, MEAN, STD  # noqa: E402

PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_model(path, device="cpu"):
    """Build the eager model and load weights from a TorchScript file or a state_dict."""
    model = BasicCNN(len(CLASS_NAMES))
    try:
        state = torch.jit.load(path, map_location=device).state_dict()
    except (RuntimeError, ValueError):
        state = torch.load(path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval()


def attention_map(model, block=0):
    """Outer product of the channel-averaged CoordAtt vectors of one block, in [0, 1]."""
    a_h, a_w = model.blocks[block].ca.last_maps          # (1, C, H, 1), (1, C, 1, W)
    m = (a_h.mean(1)[0, :, 0][:, None] * a_w.mean(1)[0, 0, :][None, :]).cpu().numpy()
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m


def overlay(img, m, alpha=0.45):
    import matplotlib.cm as cm
    base = np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    heat = np.asarray(Image.fromarray(np.uint8(m * 255)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)) / 255.0
    col = cm.inferno(heat)[..., :3]
    return np.uint8(255 * ((1 - alpha) * base + alpha * col))


@torch.no_grad()
def predict(model, img, block=0):
    x = PREPROCESS(img.convert("RGB")).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0].numpy()
    top = int(probs.argmax())
    group = "radar" if CLASS_NAMES[top] in RADAR_CLASSES else "communication"
    return {c: float(p) for c, p in zip(CLASS_NAMES, probs)}, overlay(img, attention_map(model, block)), \
        f"**{CLASS_NAMES[top]}** ({group} signal), confidence {probs[top]:.1%}"


def build_demo(model, examples_dir=None):
    import gradio as gr

    def run(img, block):
        if img is None:
            return None, None, ""
        return predict(model, img, int(block[-1]) - 1)

    examples = None
    if examples_dir and os.path.isdir(examples_dir):
        examples = [[os.path.join(examples_dir, f), "Block 1"] for f in sorted(os.listdir(examples_dir))
                    if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    with gr.Blocks(title="RF-SpectroNet demo") as demo:
        gr.Markdown("# RF-SpectroNet: radar & communication signal classifier\n"
                    "Upload a 224×224 spectrogram. The model (86,196 parameters) returns the 12 class "
                    "probabilities and the Coordinate Attention map of the chosen MBConv-CA block "
                    "(outer product of its frequency-axis and time-axis attention vectors).")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Spectrogram")
                blk = gr.Radio([f"Block {i}" for i in range(1, 6)], value="Block 1", label="Attention from")
                btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                lab = gr.Label(num_top_classes=5, label="Class probabilities")
                att = gr.Image(label="Coordinate Attention overlay")
        btn.click(run, [inp, blk], [lab, att, verdict])
        inp.change(run, [inp, blk], [lab, att, verdict])
        blk.change(run, [inp, blk], [lab, att, verdict])
        if examples:
            gr.Examples(examples, [inp, blk], [lab, att, verdict], fn=run, cache_examples=False)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="09_DeepLearningProject_TrainedModel.pt")
    ap.add_argument("--examples", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "examples"))
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    args = ap.parse_args()
    build_demo(load_model(args.weights), args.examples).launch(share=args.share)
