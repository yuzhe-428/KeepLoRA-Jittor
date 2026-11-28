# 全类别保护空间消融

任务一包含 CIFAR-100 的 100 个细类别，任务二包含 MNIST 的十个数字。每类从官方训练集和测试集各抽 16 张，固定随机种子 42。每个划分包含 1,600 张自然图像和 160 张数字。两个框架使用同一组原图行号、同一份 CLIP ViT-B/16 预训练权重、同一条类别提示模板。两个框架分别执行冻结图文编码、连续训练和重载测试。

两组都从预训练视觉权重提取保护方向，预训练能量阈值 0.85。`pretrained` 在第二个任务沿用初始方向。`history` 在每个任务结束时依照任务特征补充保护方向，能量阈值 0.99。训练发生在最后一个视觉注意力块的输出投影，适配器秩为 16，仅更新 B。任务内采用 4 轮、每批 16 张、峰值学习率 0.001 的 AdamW 和 OneCycle 调度。冻结特征计算按每批 8 张汇集保护空间所用的全部图像标记。预测在该图所属域的 100 或 10 个候选类别中进行。

## 实测

| 保护设置 | 时点 | CIFAR-100 正确数 | MNIST 正确数 |
|---|---|---:|---:|
| 两组 | 训练开始前 | 1099/1600 | 92/160 |
| 两组 | 学完自然图像 | 1139/1600 | 92/160 |
| 仅预训练方向 | 再学手写数字后 | 1138/1600 | 102/160 |
| 加入任务特征方向 | 再学手写数字后 | 1139/1600 | 102/160 |

两种设置的三个时点，计图与 PyTorch 的 1760 张测试图预测均逐张相同。重新加载权重后，两框架的逐图预测也完全一致。加入旧任务特征后，自然图像最终净多答对 1 张（0.0625 个百分点），数字最终正确数相同。保护子空间的维数分别为 363 → 363 → 363 和 363 → 365 → 369。

每组训练共 440 步。对照原作者分解实现，逐步损失最大绝对差为 4.53 × 10⁻⁶，合并权重最大绝对差为 4.66 × 10⁻⁸。[原作者分解对照](../../results/expanded/alignment.json) · [同算法分解对照](../../results/expanded/alignment-exact.json)

## 从原始文件运行

在项目根目录执行。参考端与计图端的环境及原始文件见根目录 README 和 `data/SOURCES.md`。两个环境使用同一工作目录。

参考端：

```shell
python experiments/expanded/select_samples.py --cifar data/raw/cifar-100-python --mnist data/raw/mnist
python export_clip.py data/raw/ViT-B-16.pt
python experiments/expanded/cache_torch.py --weights data/raw/ViT-B-16.pt
python experiments/expanded/train_torch.py train --policy pretrained
python experiments/expanded/train_torch.py test --policy pretrained
python experiments/expanded/train_torch.py train --policy history
python experiments/expanded/train_torch.py test --policy history
```

计图端：

```shell
bash run_cpu.sh experiments/expanded/cache_jittor.py
bash run_cpu.sh experiments/expanded/train_jittor.py train --policy pretrained
bash run_cpu.sh experiments/expanded/train_jittor.py test --policy pretrained
bash run_cpu.sh experiments/expanded/train_jittor.py train --policy history
bash run_cpu.sh experiments/expanded/train_jittor.py test --policy history
python experiments/expanded/compare.py
```

原始行号、全局类别、所属域和类别提示文字见 `results/expanded/samples.json`。每个条件在 `results/expanded/<框架>-<保护设置>/` 记录每步损失、各阶段各域的正确数与交叉熵，以及重新加载权重后的测试结果。两框架的逐阶段比较保存在 `results/expanded/alignment.json`。运行时生成的归一化图像、特征、检查点和分数保存在 `data/expanded/`。

PyTorch 使用原作者的 KeepLoRA 适配器、保护空间算法和随机低秩奇异值分解。计图从投影后的梯度做奇异值分解后取相同的 16 个方向。

同算法对照在参考端为两种设置分别运行训练与重载命令，并追加参数 `--svd exact`，得到 `torch-exact-history` 和 `torch-exact-pretrained`。运行 `python experiments/expanded/compare.py --reference torch-exact` 将这两组与计图精确分解对照，另存为 `results/expanded/alignment-exact.json`。原作者分解方式的对照仍保存在 `alignment.json`。


## 从随库记录复算与重载

在装有 NumPy 的环境，从项目根目录运行下列命令。程序从归档的分类分数重新计算每张图的预测、相对于上一任务增减的正确样本数以及两框架的一致率，输出进入 `local-check/expanded`。

```shell
python experiments/expanded/paired_analysis.py --output local-check/expanded
```

[随库分数与逐步损失](../../results/expanded/paired_scores.npz) · [原始逐图预测记录](../../results/expanded/paired_predictions.csv) · [配对结果](../../results/expanded/paired_summary.json)

四份便携检查点分别保存 PyTorch 和计图在 `pretrained`、`history` 条件下最终合并的 768 × 768 输出投影。依据前面的数据准备和特征提取步骤生成本框架的 `data/expanded/torch_fixture.npz` 或 `data/expanded/jittor_fixture.npz` 后，可直接重载测试。以下示例检验加入旧任务保护的条件；将两处 `history` 同时替换为 `pretrained` 可检验只保护预训练方向的条件。

```shell
python experiments/expanded/train_torch.py test --policy history --checkpoint results/expanded/torch-history/checkpoint.npz
bash run_cpu.sh experiments/expanded/train_jittor.py test --policy history --checkpoint results/expanded/jittor-history/checkpoint.npz
```
