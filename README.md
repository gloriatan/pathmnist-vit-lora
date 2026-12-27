# PathMNIST 图像分类：微调与 CPU 部署

只更新部分参数时，分类表现离全量微调有多远？模型变小后，单张图片处理得更快吗？

本项目由课程作业延伸而来，仅含个人完成的微调与部署部分，不含小组代码、题目和作业答案。

## 方法与历史结果

使用相同数据指纹和同一预训练视觉 Transformer。LoRA 在注意力层加入可训练的低秩参数，同时训练分类头。全量微调更新整个模型。指标是测试集各类别 F1 的算术平均值。

|方式|训练轮数|学习率|可训练参数占比|Macro-F1|依据（evidence 目录）|
|---|---:|---:|---:|---:|---|
|LoRA|8|0.0005|1.358%|0.9636|vit_lora_r16_ep8.json|
|全量|3|0.00005|100%|0.9679|vit_full.json|

**数据划分不是官方划分。** 实验用的是 PathMNIST 的 40,000 张子集：训练 28,800、验证 3,200、测试 8,000。逐图比对发现，测试集混合了官方训练、验证、测试三部分（6,725 / 738 / 537 张），训练数据同样如此。官方测试集来自另一家医学中心，这里没有保留这种跨中心的难度，所以分数**不能与公开榜单比较**，只用于本项目内两种微调方式、两种部署格式之间的对照。

比对结果见 evidence/data_audit.json，可用 `python audit.py pathmnist.npz` 对本地数组重做。训练、验证、测试之间没有完全相同的图片，但未排查近似图片或同一患者的样本，分数可能因此偏高。

两份记录来自各自运行的 metrics.json，已同训练登记表逐项核对，移除了提交标识。两次训练的轮数和学习率不同，不能单独归因于微调方法，也不能据此推断 LoRA 训练更快。

将 LoRA 权重合并后导出 ONNX，用运行时动态量化比较 CPU 推理。下表来自 evidence/deploy_bench.json 的两个 CPU 记录。

|格式|大小 MB|单张延迟中位数 ms|Macro-F1|
|---|---:|---:|---:|
|FP32|86.8|5.86|0.9636|
|INT8|22.4|7.05|0.9604|

在这次测试中，量化缩小了文件，单张推理反而更慢。测速用 4 个 CPU 线程，当时未记录芯片和系统版本。延迟受设备、线程设置和运行时影响，两个数只适合相互比较。

## 最小检查

在项目根目录使用 Python 3.13。以下检查只导入模块、核对记录和预处理合成图像，不下载权重，不训练。

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python check.py
```

## 用公开数据重跑流程

从 [MedMNIST 官网](https://medmnist.com/) 的下载入口获取原始分辨率的 PathMNIST 档案，遵循数据集使用条款。把 pathmnist.npz 放在根目录。转换工具取官方训练集和测试集，训练集再切出验证集。这与上面的历史划分不同，未分发原始数组或选样索引。下列命令复现的是方法，跨中心测试的分数会与历史记录不同。

首次训练需联网下载预训练权重。部署脚本在支持 MPS 的 Mac 上会额外测量 MPS 延迟，其他机器自动跳过该项。

```sh
python prepare.py pathmnist.npz
python -m src.train_vit --mode lora --rank 16 --epochs 8 --tag ep8
python -m src.train_vit --mode full --epochs 3
python -m src.export_onnx --run vit_lora_r16_ep8
```

新结果写入 runs 和 reports，历史记录保留在 evidence。仅用于方法研究。
