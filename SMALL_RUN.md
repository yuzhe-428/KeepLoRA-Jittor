# KeepLoRA 持续学习的计图实现

郑贺文 · 新芽培育期 · 持续学习

KeepLoRA 让模型按照任务顺序学习。它估计新任务梯度，投影掉与受保护空间重合的分量，再沿剩余方向训练低秩适配器。本项目在原始 CLIP ViT-B/16 上实现计图图像和文本编码器，在视觉编码器第 12 个注意力块的输出投影上连续训练两个任务。

论文是 Mao-Lin Luo、Zi-Hao Zhou、Yi-Lin Zhang、Yuanyu Wan、Min-Ling Zhang 和 Tong Wei 的 *KeepLoRA: Continual Learning with Residual Gradient Adaptation*，发表于 ICLR 2026。[论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dc3ca8bcd613e43ce540352b58d55d6d-Abstract-Conference.html) · [作者 v1 代码](https://github.com/MaolinLuo/KeepLoRA/tree/v1)

## 实测结果

两套实现从同一组预训练权重和原始图像出发，各自计算图文特征、反向传播、更新适配器。测试时给定图像所属任务，从该任务的四个类别中选择得分最高的一类。

| 阶段 | 物体照片 · PyTorch | 物体照片 · 计图 | 手写数字 · PyTorch | 手写数字 · 计图 |
|---|---:|---:|---:|---:|
| 预训练起点 | 32/32 | 32/32 | 23/32 | 23/32 |
| 学完物体照片 | 32/32 | 32/32 | 23/32 | 23/32 |
| 再学手写数字 | 32/32 | 32/32 | 24/32 | 24/32 |

重新启动两个框架，分别加载各自的训练检查点，让全部 64 张测试图和 8 条类别提示经过完整编码器，两个框架的最终预测逐张一致。最终答对 56/64（87.5%）。数字任务有 8 张仍被错分。第 3689 号数字测试图的真值为 1，训练前“2”的分数领先“1”约 0.018，训练后“1”领先“2”约 0.019。[逐图预测与真实类别](results/test_predictions.csv) · [逐阶段对齐](results/alignment.json) · [计图全图复测](results/end_to_end.json) · [PyTorch 全图复测](results/full_torch.json)

| 两框架同位置的最大绝对差 | 实测 |
|---|---:|
| 64 张测试图的初始归一化图像特征 | 7.60 × 10⁻⁷ |
| 8 条类别提示的归一化文本特征 | 2.98 × 10⁻⁷ |
| 两个任务的输出权重原始梯度 | 3.95 × 10⁻⁷ |
| 投影后的残余梯度 | 1.92 × 10⁻⁷ |
| 两个任务共 32 次更新的训练损失 | 2.86 × 10⁻⁶ |
| 合并后的输出权重 | 4.47 × 10⁻⁸ |
| 最终从原始图像计算的分类分数 | 2.86 × 10⁻⁵ |

![两个任务逐轮平均训练损失与32次更新的框架间损失差](results/training-loss.png)

## 从随库记录复核对齐结果

在项目根目录执行以下命令，只需要 Python 和 NumPy。程序会读取两套框架保存的梯度、权重、训练损失和测试分数，用 64 张测试图的真实标签重新计算三个阶段的结果。

```shell
python -m pip install numpy==1.26.4
python compare_runs.py --fixture data/test_labels.npz --output results/alignment-local.json
```

输出末尾的 `"passed": true` 表示三个阶段的逐图预测一致，两次任务的保护维数相同，所检查的数值差均落在脚本的阈值内。[记录的对齐结果与各项阈值](results/alignment.json) · [计图逐步训练日志](jittor_results/logs.json) · [PyTorch 逐步训练日志](torch_results/logs.json)

## 数据和训练设置

| 项目 | 配置 |
|---|---|
| 任务一 | CIFAR-100 的苹果、观赏鱼、婴儿、熊 |
| 任务二 | MNIST 的数字 0、1、2、3 |
| 样本 | 每类从官方训练集取 8 张，另从官方测试集取 8 张，合计 64 张训练图与 64 张测试图 |
| 输入 | 224 × 224，按 CLIP 三通道均值与标准差归一化，每类一条文本提示 |
| 参数 | 原始输出权重为 768 × 768，A 为 768 × 16，B 为 16 × 768，每个任务更新 B 的 12,288 个参数 |
| 调度 | 每批 8 张，每个任务 4 轮、16 次更新，AdamW，最高学习率 0.001，权重衰减 0.01，OneCycle 余弦调度 |
| 子空间 | 预训练视觉阈值 0.85，任务特征阈值 0.99，缩放系数 1/16，初始和两次扩充后的维数依次为 363、387、395 |

原始数据文件、权重下载地址及校验值见[数据说明](data/SOURCES.md)，每张图的原始行号和每条类别提示见[样本清单](data/samples.json)。

## 算法与代码

1. [图文编码](frozen_clip.py)从图像像素和文本词元计算两套 12 层编码器的输出。对固定的 128 张图预先计算最后一个视觉注意力输出投影的输入，训练阶段可直接复用。[特征生成](make_jittor_features.py)
2. [计图适配器](jittor_model.py)把当前任务权重梯度转置成 G，用已保护方向 U 计算 R = G − U(UᵀG)。从 R 的前 16 个奇异方向构造 A、B。PyTorch 参考沿用作者的随机低秩分解，计图对 768 × 768 的残余梯度做完整奇异值分解再取前 16 项。
3. [连续训练](jittor_experiment.py)在每个任务开始时从主权重扣除适配器的初始增量，使初始预测保持连续。固定 A，只训练 B。任务结束后合并适配器，再用该任务的视觉特征扩充受保护空间。
4. 两个任务原始梯度中，分别有 49.81% 和 58.72% 的能量落在受保护空间。投影后，对应能量占比分别为 5.40 × 10⁻¹⁴ 和 7.25 × 10⁻¹⁴。[投影测量](results/protection.json)
5. [PyTorch 对照](torch_baseline.py)加载随项目提供的作者原始低秩适配器和保护空间实现。[原始文件与许可](upstream/)

## 从原始文件运行

命令在项目根目录执行。参考端使用 Python 3.10、PyTorch 2.7.1；计图端使用 Ubuntu、Python 3.12.3、g++ 和计图 1.3.11.0。两个框架分别安装在各自的环境。准备编译环境可安装 Ubuntu 软件包 `build-essential`、`python3-dev`、`python3-venv`。

在参考端安装依赖，按[数据说明](data/SOURCES.md)放置预训练权重、解压后的 CIFAR-100 和 MNIST，生成输入文件及 PyTorch 侧的参考结果。

```shell
python -m pip install -r requirements-reference.txt
python prepare_data.py --weights data/raw/ViT-B-16.pt --cifar data/raw/cifar-100-python --mnist data/raw/mnist
python export_clip.py data/raw/ViT-B-16.pt
python torch_baseline.py train
python torch_baseline.py test
python test_torch_images.py data/raw/ViT-B-16.pt
```

接下来在 Ubuntu 终端创建计图环境。两端共用同一项目目录。计图读取转换后的权重，以及输入中的像素、文本词元、任务编号和标签，独立生成自己的训练特征。

```shell
python3 -m venv .venv-jittor
source .venv-jittor/bin/activate
python -m pip install -r requirements-jittor.txt
export KEEP_PYTHON="$(which python)"
bash run_cpu.sh make_jittor_features.py
bash run_cpu.sh jittor_experiment.py train
bash run_cpu.sh jittor_experiment.py test
bash run_cpu.sh test_from_images.py
python compare_features.py
python compare_runs.py
bash run_cpu.sh check_protection.py
```

如要复测随库保存的权重，依次完成参考端的数据准备、权重转换，以及计图端的特征生成，随后运行 `bash run_cpu.sh jittor_experiment.py test`。从原图复测并比对两个框架的分类分数，使用 `bash run_cpu.sh test_from_images.py`。更新损失曲线时运行 `python -m pip install matplotlib` 和 `python plot_training.py`。

## 运行时间

在 Intel Core Ultra 9 285H 处理器上，计图从图像生成本次两个任务的训练和测试特征共用 101.54 秒。从缓存的末层输入训练两任务，计图主循环用 3.85 秒，PyTorch 主循环用 4.83 秒。计图在独立进程加载最终权重，从像素和文本完成 64 张图的端到端复测，用时 36.36 秒。主循环计时包含子空间更新及阶段测试。[特征生成记录](results/feature_extraction.json) · [计图训练记录](jittor_results/logs.json) · [PyTorch 训练记录](torch_results/logs.json) · [端到端复测](results/end_to_end.json)

末段推理单独计时。两套实现读入同一组末层输入、合并权重和类别文本特征，以两个处理器线程计算 64 张图的分类分数，每批 8 张。预热 3 轮后连续测量 7 轮。

| 框架 | 运行环境 | 64 张图末段推理耗时中位数 |
|---|---|---:|
| 计图 1.3.11.0 | Ubuntu / WSL 2 | 25.02 毫秒 |
| PyTorch 2.7.1 | Windows | 20.37 毫秒 |

在各自的环境依次运行 `bash run_cpu.sh benchmark_tail.py jittor` 和 `python benchmark_tail.py torch`，再运行 `python benchmark_tail.py combine`。每轮计时包含从框架读取输出的同步操作。[七轮耗时与输入校验值](results/timings.json)

