# UNetV2 语义分割 Demo

本仓库只包含 demo 入口、默认配置和说明，不包含 `Lib/` 中的算法与完整实现，也不包含训练产物、权重和验证日志。运行前请将完整的 `Lib` 目录放到项目根目录。

## 目录

    run.py                              # 命令行入口：prepare / train / evaluate / infer
    core/model/model_data_seg/hyps/     # 默认训练配置与数据增强配置
    core/export_seg_onnx.py             # 将 .pth 权重导出为 ONNX
    requirements.txt

## 安装

在本目录中使用 Python 3.11 或 3.12 环境执行：

    python -m pip install -r requirements.txt

默认设备是 CPU。使用支持 CUDA 的 PyTorch 环境时，可以给训练、评估和推理传入 `--device cuda:0`。

## 数据目录

    dataset/
      images/                # 原图及同名 LabelMe JSON，prepare 至少需要 5 份标注
      config/classes.txt     # UTF-8，每行一个类别
      SegmentationClass/     # prepare 生成，与图片同名的类别索引 PNG
      dataset_split/         # prepare 生成 train.txt 和 val.txt

`classes.txt` 的前两行依次为 `__ignore__`、`_background_`，后面按类别索引顺序填前景类别。已有索引掩码和划分列表的项目可以直接训练。划分列表每行填写相对 `images/` 的图片路径。

## 运行

    python run.py prepare D:/data/dataset
    python run.py train D:/data/dataset --output runs/demo --epochs 1
    python run.py evaluate D:/data/dataset --weights runs/demo/best.pth --output runs/demo_eval
    python run.py infer D:/data/dataset --weights runs/demo/best.pth --images D:/data/predict --output runs/demo_infer
    python core/export_seg_onnx.py --weights runs/demo/best.pth

上例训练一轮用于检查流程，正式训练可调整轮数。每次运行使用新的输出目录。训练输出含 `best.pth`、`last.pth`、类别表和 hyps 配置，评估和推理通过权重旁的 hyps 读取配置。评估默认使用验证集，`--split test` 对应 `dataset_split/test.txt`。推理输入目录应只放待预测图像。

默认使用 ResNet18 并从随机初始化开始。可用 `--config-dir` 指定包含 `seg_config.yaml` 和 `aug_params.yaml` 的配置目录，在 `MODEL.BACKBONE` 中选择 `resnet18`、`resnet34`、`resnet50` 或 `resnet101`。需要预训练时，用 `--pretrained` 指定匹配的 ResNet `.pth` 权重文件（state_dict）。启用区域控制时，将 `roi.txt` 和 `mask.png` 放在项目 `config` 目录或自定义配置目录的上一级。
