"""Run the extracted UNetV2 segmentation pipeline."""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Lib"))
DEFAULT_HYPS = ROOT / "core/model/model_data_seg/hyps"


class TrainingProgress:
    def put(self, message):
        print(message, flush=True)


def read_classes(project):
    lines = (project / "config/classes.txt").read_text(encoding="utf-8-sig").splitlines()
    classes = [line.strip() for line in lines if line.strip()]
    if classes[:2] != ["__ignore__", "_background_"] or len(classes) < 3 or len(set(classes)) != len(classes):
        raise ValueError("config/classes.txt must start with __ignore__ and _background_, followed by unique foreground labels")
    return classes[1:]


def pth_file(value):
    path = Path(value)
    if path.suffix.lower() != ".pth":
        raise argparse.ArgumentTypeError(f"Expected a .pth weights file: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "train", "evaluate", "infer"):
        command = commands.add_parser(name)
        command.add_argument("project", type=Path)
        if name != "prepare":
            command.add_argument("--device", default="cpu")
            command.add_argument("--output", type=Path, required=True)
        if name in ("evaluate", "infer"):
            command.add_argument("--weights", type=pth_file, required=True)
    commands.choices["prepare"].add_argument("--ratio", type=float, default=0.8)
    commands.choices["train"].add_argument("--config-dir", type=Path, default=DEFAULT_HYPS)
    commands.choices["train"].add_argument("--pretrained", type=pth_file)
    commands.choices["train"].add_argument("--epochs", type=int)
    commands.choices["evaluate"].add_argument("--split", choices=("train", "val", "test"), default="val")
    commands.choices["infer"].add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    classes = read_classes(project)

    if args.command == "prepare":
        from kenexs_dl.deepLearning_seg.data_process import labelme2voc, split_train_val_seg

        if not 0 < args.ratio < 1:
            parser.error("--ratio must be between 0 and 1")
        if (project / "SegmentationClass").exists() or (project / "dataset_split").exists():
            parser.error("Preparation requires a project without existing masks or split files")
        images = project / "images"
        count = len(list(images.glob("*.json")))
        if count < 5 or not 1 <= int(count * args.ratio) < count:
            parser.error("Provide at least five LabelMe JSON files and a ratio that leaves both splits nonempty")
        labelme2voc(str(images), str(project))
        split_train_val_seg(str(project), args.ratio)
        return

    output = args.output.resolve()
    if args.command == "train":
        import yaml

        from kenexs_dl.deepLearning_seg.train import start_train_seg

        config = yaml.safe_load((args.config_dir / "seg_config.yaml").read_text(encoding="utf-8"))
        config["DATASET"]["NUM_CLASSES"] = len(classes)
        config["MODEL"]["PRETRAINED"] = str(args.pretrained.resolve(strict=True)) if args.pretrained else False
        train = config["train"]
        if args.epochs is not None:
            train["epoch"] = args.epochs
        if train["epoch"] < 1:
            parser.error("epoch count must be positive")
        train["stop_train"] = False
        for split in ("train", "val"):
            path = project / "dataset_split" / f"{split}.txt"
            if not path.read_text(encoding="utf-8").split():
                parser.error(f"Empty split: {path}")
        hyps = output / "hyps"
        output.mkdir(parents=True, exist_ok=False)
        hyps.mkdir()
        seg = hyps / "seg_config.yaml"
        aug = hyps / "aug_params.yaml"
        seg.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        shutil.copyfile(args.config_dir / aug.name, aug)
        shutil.copyfile(project / "config/classes.txt", output / "classes.txt")
        for filename in ("roi.txt", "mask.png"):
            asset = args.config_dir.parent / filename
            if asset.is_file():
                shutil.copyfile(asset, output / filename)
        trainer = start_train_seg(
            TrainingProgress(), train["epoch"], train["batch_size"], train["height"], train["width"],
            args.device, "", str(project), str(output), str(seg), str(aug),
            str(project / "dataset_split"), str(project / "images"), str(project / "SegmentationClass"),
        )
        trainer.train()
        return

    weights = args.weights.resolve(strict=True)
    hyps = weights.parent / "hyps"
    from utils.area_control_paths import resolve_area_control_asset_paths

    roi_paths = resolve_area_control_asset_paths(str(weights.parent), str(project))
    output.mkdir(parents=True, exist_ok=False)
    if args.command == "evaluate":
        from kenexs_dl.deepLearning_seg.test import start_test_seg

        worker = start_test_seg(
            args.device, str(project), str(weights), classes, args.split, "正常",
            output_save_dir=str(output), frozen_config_dir=str(hyps),
            frozen_label_dir=str(project / "SegmentationClass"), frozen_roi_paths=roi_paths,
        )
        errors = []
        worker.test_failed.connect(errors.append)
        worker.run()
        if errors:
            raise RuntimeError(errors[0])
    else:
        from kenexs_dl.deepLearning_seg.infer import start_infer_seg

        paths = [output / name for name in ("masks", "originals", "no_detection")]
        for path in paths:
            path.mkdir()
        worker = start_infer_seg(
            args.device, str(args.images.resolve(strict=True)), str(weights), *(str(p) for p in paths),
            str(project), frozen_config_dir=str(hyps), frozen_classes=classes, frozen_roi_paths=roi_paths,
        )
        worker.seg_infer()


if __name__ == "__main__":
    main()
