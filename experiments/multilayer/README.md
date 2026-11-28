# 双编码器全层连续训练

图像与文本各有 12 个注意力块。每个块的查询、键、值、输出四个投影各接入一个秩为 16 的适配器。视觉特征宽 768，文本宽 512，每个任务训练 983,040 个 B 系数。训练顺序为 CIFAR-100、MNIST，预测时分别从该域的 100 类或 10 类中选择。每个域训练 2 轮，每批 4 张，AdamW 的峰值学习率为 0.001。

## 准备输入

两个环境共享项目目录。在根目录执行以下命令。[数据文件、权重和校验值](../../data/SOURCES.md)列出输入文件名。若已生成扩容实验的样本与模型权重，从第三条命令开始。

```sh
python experiments/expanded/select_samples.py --cifar data/raw/cifar-100-python --mnist data/raw/mnist
python export_clip.py data/raw/ViT-B-16.pt
python experiments/multilayer/select_inputs.py --all-classes
```

在已有 110 类清单中，每类取 2 张训练图和 4 张测试图，保留原划分、原行号和真实标签，共 220 张训练图、440 张测试图。每张图经过各自框架的图像编码器，每域的提示文本也经各自的文本编码器。[样本及输入校验值](../../results/multilayer_full/samples.json)

## 训练和测试

参考端使用 PyTorch 2.7.1。前两条命令分别执行训练、从低秩因子重建模型并测试。第三条在本地重新训练生成的大检查点上独立测试。

```sh
python experiments/multilayer/torch_reference.py train --precision float64 --stable-tail --inputs data/multilayer_full/inputs.npz --out results/multilayer_full/torch_fp64
python experiments/multilayer/torch_reference.py test --precision float64 --compact --inputs data/multilayer_full/inputs.npz --out results/multilayer_full/torch_fp64
python experiments/multilayer/torch_reference.py test --precision float64 --inputs data/multilayer_full/inputs.npz --out results/multilayer_full/torch_fp64
```

计图端使用 Ubuntu、计图 1.3.11.0。在该环境分别启动训练与测试。

```sh
bash experiments/multilayer/run_full_jittor.sh train
bash experiments/multilayer/run_full_jittor.sh test
```

双精度计图使用可求导的 CPU 矩阵乘算子，前向与反向通过 OpenBLAS 计算。脚本会从 NumPy 的 Linux 轮子中定位该库，也可以用 `KEEP_OPENBLAS` 指定兼容共享库。分解回退使用同一库中的 LAPACKE 奇异值分解例程。双精度测试从一份最终因子文件按任务顺序重建模型，在第一和第二个任务完成处各测试全部 440 张图。[算子实现](jittor_double_blas.py)

运行单精度设置时，PyTorch 使用 `--precision float32`，输出目录改为 `results/multilayer_full/torch`。计图运行 `bash experiments/multilayer/run_full_jittor.sh train float32` 和 `bash experiments/multilayer/run_full_jittor.sh test float32`。

每个任务先估计 96 个投影的平均梯度，对已保护的方向做正交投影，从残余梯度求低秩初值。固定 A，反向传播只更新 B。任务开始时扣除初始增量，任务结束时合并最终增量，并将本任务出现的激活方向补入保护空间。两次训练分别保存 A、初始 B 和最终 B，可从原始预训练权重按任务顺序重建模型。[计图双编码器](jittor_towers.py) · [计图训练与重载](jittor_run.py) · [PyTorch 对照](torch_reference.py)

跨框架主实验使用完整奇异值分解。若前 16 个奇异值中有小于等于最大值万分之一的项，两端使用相同的坐标轴顺序，在各自剩余的正交空间内选方向，再从各自的残余梯度计算系数。计图以双精度累加平方和，按 99% 能量阈值更新历史空间。PyTorch 单层对照还运行了作者的随机低秩分解。[低秩初值实现](stable_factors.py) · [单层对照](../expanded/README.md)

## 从随库记录复核

在装有 NumPy 的环境执行。程序读取实际训练保存的分数、损失、每层保护维数和独立测试输出，重新计算两个数据域各阶段的正确数，并输出逐图预测表。

```sh
python experiments/multilayer/compare.py --runs results/multilayer_full --output local-check/multilayer
```

检查逐图预测、两任务的 96 个权重更新、保护维数、分类分数最大绝对差（0.005）、损失最大绝对差（0.0005）与同一框架重载分数差（0.001）。[正式对齐结果](../../results/multilayer_full/alignment.json) · [440 张图逐图结果](../../results/multilayer_full/predictions.csv)
