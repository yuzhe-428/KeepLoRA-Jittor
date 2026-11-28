# KeepLoRA 持续学习的计图实现

郑贺文 · 人工智能实践培育期

模型先识别自然图像中的 100 类物体，再学习十个手写数字。学完第二个任务后，用原来的照片检查遗忘。项目使用 CLIP ViT-B/16，在计图和 PyTorch 中分别完成图文编码、梯度计算、连续训练及重新加载测试。

Mao-Lin Luo、Zi-Hao Zhou、Yi-Lin Zhang、Yuanyu Wan、Min-Ling Zhang、Tong Wei 的 *KeepLoRA: Continual Learning with Residual Gradient Adaptation* 发表于 ICLR 2026。PyTorch 端使用作者 v1 版的 CLIP 和适配器代码。[论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dc3ca8bcd613e43ce540352b58d55d6d-Abstract-Conference.html) · [作者实现](https://github.com/MaolinLuo/KeepLoRA/tree/v1) · [数据来源、固定版本与许可](data/SOURCES.md)

## 实验一　加入旧任务保护，哪些照片保住了？

两组均在视觉末层输出投影更新 12,288 个系数。第一组始终保护预训练方向；第二组在照片任务结束后，将旧任务特征加入保护空间。每类从官方训练集与测试集各取 16 张，各 1,760 张。测试时根据所属域，从 100 个物体类别或 10 个数字中选择。表中记录计图结果，两端逐图给出的类别在全部阶段一致。

| 训练阶段与设置 | 物体照片 | 手写数字 |
| --- | --- | --- |
| 训练前 | 1,099/1,600（68.6875%） | 92/160（57.5%） |
| 学完物体照片 | 1,139/1,600（71.1875%） | 92/160（57.5%） |
| 再学数字，仅初始保护 | 1,138/1,600（71.125%） | 102/160（63.75%） |
| 再学数字，加入历史保护 | 1,139/1,600（71.1875%） | 102/160（63.75%） |

加入旧任务保护后，照片由 1,138 张答对增至 1,139 张，提升 0.0625 个百分点。第 1387 号测试图的真值是桥，预测从“森林”恢复为“桥”。第 2302 号图的真值是碗，两组分别判为“钟”和“盘子”。160 张数字的预测全部相同。[逐图结果](results/expanded/paired_predictions.csv) · [两种保护设置的配对统计](results/expanded/paired_summary.json)

| 单层重载 | 逐图预测一致 | 最终分类分数最大绝对差 | 逐步损失最大绝对差 |
| --- | --- | --- | --- |
| 仅初始保护 | 1,760/1,760 | 8.39e-05 | 4.53e-06 |
| 加入历史保护 | 1,760/1,760 | 6.87e-05 | 4.53e-06 |

PyTorch 主对照使用作者的随机低秩分解，额外做了一组精确分解对照。两种分解分别与计图核对梯度、投影后梯度、初始化增量、权重、损失、预测与保护空间维数。[主对照](results/expanded/alignment.json) · [精确分解对照](results/expanded/alignment-exact.json) · [各自从原图计算的特征](results/expanded/native_features.json)

![两种保护条件的逐轮平均交叉熵与各步框架间损失差](results/expanded/training_curves.png)

## 实验二　让图像与文本的 24 层同时学习

两个 12 层编码器的每层均适配查询、键、值、输出四个投影，共 96 处。每个任务更新 983,040 个 B 系数。每域各训练 2 轮，每批 4 张，总共 110 次更新。样本覆盖同样的 110 类，从实验一清单中每类取 2 张训练图、4 张测试图，合计 220 张训练、440 张测试。下表为双精度连续训练的实测结果。

| 阶段 | PyTorch 照片，数字 | 计图 照片，数字 | 逐图预测一致 | 两端分数最大绝对差 |
| --- | --- | --- | --- | --- |
| 训练前 | 263/400，24/40 | 263/400，24/40 | 440/440 | 1.81e-06 |
| 学完物体照片 | 285/400，26/40 | 285/400，26/40 | 440/440 | 0.00044 |
| 再学数字 | 285/400，34/40 | 285/400，34/40 | 440/440 | 0.000321 |
| 独立进程重载 | 285/400，34/40 | 285/400，34/40 | 440/440 | 0.000321 |

学完照片后，计图在 400 张物体图中答对 285 张。再学数字，其中 285 张继续答对，0 张由对变错。数字由 26/40 变为 34/40，其中 8 张由错变对。两端各任务 96 个投影均产生权重更新，保护空间的 384 次维数核对全部一致。训练损失最大绝对差为 2.54e-05。同一框架最终训练分数与独立重载的最大差为 PyTorch 0、计图 6.39e-14。[分阶段对齐](results/multilayer_full/alignment.json) · [440 张测试图的结果](results/multilayer_full/predictions.csv)

![双塔两域连续训练的实测损失](results/multilayer_full/training_curves.png)

单精度两端的逐步损失最大差为 0.00144，各阶段分类分数最大差为 0.0177，超过预设的 0.0005 和 0.005。两端在双精度设置中重新计算前向、反向、分解和参数更新。将双精度计图与首轮单精度 PyTorch 直接对照，重载后有 440/440 张预测一致，分数最大差 0.00383。保护维数的 384 项核对中，有 3 项相差 1 维。[单精度检查](results/multilayer_full/float32_check/alignment.json) · [单精度 PyTorch 对双精度计图](results/multilayer_full/torch32_jittor64/alignment.json) · [各精度的阶段对照](results/multilayer_full/precision_comparison.json)

两端对各自残余梯度做精确分解，对数值接近零的奇异方向采用相同的正交补全规则。8 类预检发现，历史特征平方和的单精度累加会使 3 层的保护空间各多取 1 个方向。计图改用双精度累加后，两个任务各层的保护维数均与参考一致。在同一 8 类样本上单独运行作者的随机分解，与稳定补全的精确分解最终预测 32/32 相同，最终分类分数最大差为 0.07638。[分解与能量阈值的实现](experiments/multilayer/README.md) · [8 类跨框架预检](results/multilayer/alignment.json) · [同框架分解方法对照](results/multilayer/author_alignment.json)

计图双精度矩阵乘的前向与两侧梯度，在 8 组矩阵形状和转置组合上逐项核对。数字任务中，视觉第 7 层值投影的默认奇异值分解曾未收敛。重载第一任务的 96 个投影并重新计算第二任务梯度后，梯度最大绝对差为 8.74e-15。在原梯度上单独检验备用分解后，96 个矩阵的最大相对重构误差为 9.19e-15。[矩阵乘验证](results/multilayer_full/jittor_fp64/operator_check.json) · [分解与恢复记录](results/multilayer_full/jittor_fp64/svd_recovery_audit.json)

## 安装与运行

1. 参考端使用 Python 3.10 与 PyTorch 2.7.1。执行 `python -m pip install -r requirements-reference.txt`。按[数据说明](data/SOURCES.md)放入原始 ViT-B/16 权重、解压的 CIFAR-100、MNIST。
2. 计图端使用 Ubuntu、Python 3.12.3、g++ 和计图 1.3.11.0。安装系统包 `build-essential python3-dev python3-venv`，在独立环境执行 `python -m pip install -r requirements-jittor.txt`，并将 `KEEP_PYTHON` 设为该环境的 Python 路径。
3. 分别执行[扩容单层训练、测试与检查点重载](experiments/expanded/README.md)和[双塔全层训练、测试与低秩因子重载](experiments/multilayer/README.md)。每次测试从对应框架保存的参数开始。

从随库保存的真实预测与日志复核两个实验，只需要 Python 与 NumPy。在项目根目录执行：

```sh
python experiments/expanded/paired_analysis.py --output local-check/expanded
python experiments/multilayer/compare.py --runs results/multilayer_full --output local-check/multilayer
```

安装 `matplotlib` 后，执行 `python experiments/plot_extended.py` 与 `python experiments/plot_multilayer.py`，可分别从两组实际训练记录重新绘制损失曲线。

## 运行日志及用时

Intel Core Ultra 9 285H，PyTorch 在 Windows 运行，计图在 Ubuntu 的 WSL 2 环境运行。单层时间从读取特征和建立模型计至完成两个任务的训练与保存。双塔按各域记录校准、参数更新、阶段测试与保护空间扩充的实际用时。下表为本轮各进程的墙钟时间。

| 框架 | 单层初始保护（秒） | 单层历史保护（秒） | 双塔照片任务（秒） | 双塔数字任务（秒） |
| --- | --- | --- | --- | --- |
| PyTorch 2.7.1 | 10.00 | 13.05 | 2719.4 | 385.4 |
| 计图 1.3.11.0 | 6.37 | 7.39 | 1381.8 | 279.9 |

[单层计图训练日志](results/expanded/jittor-history/logs.json) · [单层 PyTorch 训练日志](results/expanded/torch-history/logs.json) · [双塔计图训练日志](results/multilayer_full/jittor_fp64/logs.json) · [双塔 PyTorch 训练日志](results/multilayer_full/torch_fp64/logs.json)

早期的八类单层实验还单独测量了末段推理。相同输入、每批 8 张、预热 3 轮后测 7 轮，64 张图的耗时中位数为 PyTorch 20.37 毫秒、计图 25.02 毫秒。[七轮计时](results/timings.json) · [八类单层记录](SMALL_RUN.md)
