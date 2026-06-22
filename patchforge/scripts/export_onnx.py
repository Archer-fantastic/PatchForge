"""CLI: export the (visual+adapter+fusion) encoder to ONNX.

The text branch is exported separately because its dynamic-length token input
is awkward to ship as a single ONNX graph. For deployment, text features are
usually pre-computed per prompt (one vector per category) and cached.

Output:
    <out>/encoder.onnx        inputs: images [1,3,224,224], text_feat [1,512]
                              outputs: fused [1,256], patches [1,196,192]

This graph is the entire trainable inference path; downstream scoring against
a prototype is a trivial dot product the Java/C++ side can do directly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..core import SharedEncoder
from ..utils.config import load_config


def export(out_path: str, config_path: str = None, opset: int = 17):
    cfg = load_config(config_path)
    encoder = SharedEncoder(cfg)
    encoder.eval()

    device = encoder.device
    dummy_img = torch.randn(1, 3, cfg.image.input_size, cfg.image.input_size, device=device)
    dummy_txt = torch.randn(1, cfg.text.embed_dim, device=device)

    class _EncoderGraph(torch.nn.Module):
        """Slim wrapper producing only tensor outputs for ONNX tracing."""

        def __init__(self, enc):
            super().__init__()
            self.enc = enc

        def forward(self, images, text_feat):
            _, v_cls, v_patches = self.enc.visual_encoder(images)
            fused = self.enc.fusion(v_cls, text_feat)
            return fused, v_patches

    graph = _EncoderGraph(encoder).eval()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        graph,
        (dummy_img, dummy_txt),
        str(out_path),
        input_names=["images", "text_feat"],
        output_names=["fused", "patches"],
        dynamic_axes={
            "images": {0: "batch"},
            "text_feat": {0: "batch"},
            "fused": {0: "batch"},
            "patches": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    print(f"Exported ONNX encoder to {out_path}")
    print(f"  inputs:  images [B,3,{cfg.image.input_size},{cfg.image.input_size}] (float32)")
    print(f"           text_feat [B,{cfg.text.embed_dim}] (float32, precomputed per prompt)")
    print(f"  outputs: fused [B,{cfg.fusion.fused_dim}], patches [B,{cfg.visual.num_patches},{cfg.visual.embed_dim}]")


def main():
    ap = argparse.ArgumentParser(description="Export encoder to ONNX")
    ap.add_argument("--out", default="deploy/encoder.onnx")
    ap.add_argument("--config", default=None)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    export(args.out, args.config, args.opset)


if __name__ == "__main__":
    main()
