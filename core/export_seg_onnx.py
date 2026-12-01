# -*- coding: utf-8 -*-
"""Export segmentation .pth to ONNX."""

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LIB_ROOT = ROOT / "Lib"
if str(LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(LIB_ROOT))

from kenexs_dl.deepLearning_seg.models.model_factory import SUPPORTED_BACKBONES, build_seg_model
from utils.utils_seg.utils import read_pth


BACKBONE_TO_MODEL = {backbone: name for name, backbones in SUPPORTED_BACKBONES.items() for backbone in backbones}


def cfg_from_ckpt(ckpt, *keys):
    for key in keys:
        cfg = ckpt.get(key)
        if isinstance(cfg, Mapping):
            return dict(cfg.get("MODEL", cfg))
    return {}


def export_onnx(args):
    weights = Path(args.weights).expanduser().resolve()
    ckpt = read_pth(weights)
    state_dict = {str(key): value for key, value in ckpt["model"].items() if torch.is_tensor(value)}

    backbone = str(ckpt["backbone"]).strip().lower()
    model_name = str(ckpt.get("model_name") or BACKBONE_TO_MODEL[backbone]).strip().lower()
    model_cfg = cfg_from_ckpt(ckpt, "model_cfg", "model_config", "config")
    train_cfg = cfg_from_ckpt(ckpt, "train_cfg", "train_config", "train")
    model_cfg.update({"NAME": model_name, "BACKBONE": backbone, "PRETRAINED": False})

    train_cfg["TRANSPOSE"] = any(key.startswith(("up1.up.", "up2.up.", "up3.up.", "up4.up.")) for key in state_dict)

    num_classes = int(ckpt["num_classes"]) + 1
    model = build_seg_model(num_classes, model_cfg, train_cfg)
    model.load_state_dict(state_dict)
    model.eval()

    dummy = torch.randn(1, 3, int(ckpt["height"]), int(ckpt["width"]))
    with torch.no_grad():
        output = model(dummy)

    save_path = Path(args.output).expanduser().resolve() if args.output else weights.with_suffix(".onnx")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(save_path),
        export_params=True,
        opset_version=12,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )

    print(f"model={model_name} backbone={backbone} num_classes={num_classes}")
    print(f"input={tuple(dummy.shape)} output={tuple(output.shape)}")
    print(f"saved: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Export segmentation .pth to ONNX.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output")
    return parser.parse_args()


if __name__ == "__main__":
    export_onnx(parse_args())
