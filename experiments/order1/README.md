# KeepLoRA 十一域连续训练与双框架核对

## 1. 核对已经保存的结果

在仓库根目录执行。此项检查只使用 Python 标准库。

```bash
python experiments/order1/verify_results.py
```

| 顺序一 | 全程平均 | 最终平均 | 学习前迁移平均 |
| --- | ---: | ---: | ---: |
| 本次计图 · KeepLoRA | 77.37% | 86.07% | 68.75% |
| 此前 PyTorch · KeepLoRA | 77.52% | 85.89% | 69.09% |
| 此前 PyTorch · KeepLoRA+ | 79.00% | 88.22% | 69.80% |

计图数据来自每个阶段保存的分类正确数和测试总数。此前 PyTorch 的两个运行各保存了 11 行 `acc_per_task`，每行对应一个模型在 11 个测试域上的准确率。核验脚本从这两份原始记录分别重算三项平均值。[计图正确数](../../results/order1/cell_counts.csv) · [PyTorch 原始记录](../../results/order1/pytorch_keeplora.jsonl) · [KeepLoRA+ 原始记录](../../results/order1/pytorch_keeplora_plus.jsonl)

飞机逐图文件的 `image_id` 对应原始图片名，保留前导零。`true_class` 和各阶段的预测均为从 0 开始的类别编号，对应首域清单中 `prompts` 的顺序。例如图 1355815 和图 2229397 的标签都是 737-800。核验程序逐张比较首末阶段，并统计由对变错和由错变对的图片数。[逐图文件](../../results/order1/aircraft_predictions.csv) · [首域清单](../../results/order1/records/01-Aircraft/manifest.json)

## 2. 环境、权重和数据

实测采用 Linux、NVIDIA V100、Python 3.10、CUDA 11.8、计图 1.3.11.0 和 PyTorch 2.1.2。训练使用单精度。下面的命令从仓库根目录执行。系统需安装 C++ 编译器和 CUDA 11.8 编译工具。先下载原始权重并保存为 `data/ViT-B-16.pt`。[权重与校验值](../../data/SOURCES.md)

```bash
python3.10 -m venv .venv-order1
source .venv-order1/bin/activate
python -m pip install 'numpy==1.26.4' 'jittor==1.3.11.0' 'cupy-cuda11x==13.6.0' 'Pillow>=9.1' 'scipy>=1.9,<1.16' 'ftfy==6.3.1' regex
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.1.2 torchvision==0.16.2
export nvcc_path="$(command -v nvcc)"
export CUDA_VISIBLE_DEVICES=0
python export_clip.py data/ViT-B-16.pt --output data/clip_weights.npz
```

将下面的 `DATA` 改为本机数据根目录。飞机使用 FGVC-Aircraft 2013b 的 100 种型号划分。解压后 `$AIR` 包含 `variants.txt`、`images_variant_train.txt`、`images_variant_test.txt` 和 `images/`。[Aircraft 官方数据页](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/)

十个后续域的数据目录、训练与测试划分见 [数据清单](MTIL/audit_datasets.py)。数据准备程序按作者固定版本的类别名和提示词建立清单，支持解压后的数据或已登记的原始压缩包。StanfordCars 使用带测试标签的版本。[作者的数据集定义](../../upstream/MTIL/MTIL_datasets/collections.py)

```bash
export DATA=/path/to/datasets
export AIR="$DATA/fgvc-aircraft-2013b/data"
export WORK="$PWD/order1-work"
export EXP="$PWD/experiments/order1"
python "$EXP/data_tools/prepare_data.py" --data-root "$DATA" --output-root "$WORK/prepared" --source "$PWD/upstream/MTIL" --local-only
```

## 3. 计图训练与跨域测试

```bash
python "$EXP/run_order1.py" --aircraft-data "$AIR" --prepared "$WORK/prepared" --work "$WORK"
```

首域复用本次实测的适配器初值和样本次序，文件在 [first_init](first_init/)。在视觉和文本编码器各 12 层，同时适配查询、键、值、输出四种投影，共 96 处，秩为 16。固定 A，更新 B；逻辑批大小为 64，首域图像微批为 2，后十域为 8。前十域各训练 10 轮，SUN397 训练 5 轮。每个域训练后，合并适配器到模型权重，导出历史保护空间，再进入下一个域。

运行目录下每一阶段有 `test.json`（本域测试）、`merged_attention.npz`（合并后的注意力参数）、`history_basis.npz`（历史方向）和 `boundary.json`（训练步数与文件校验值）。同一输入、同一运行目录可重复执行上面的命令，继续未完成的部分。11 个模型各测试全部 11 个域后，`$WORK/matrix/` 生成十一域准确率矩阵与三项指标。

![十一域准确率（%）](../../results/order1/accuracy_matrix.png)

## 4. 首域 PyTorch 独立训练与双向权重检查

以下命令使用计图首域生成的 `$WORK/01-Aircraft`，两端读取相同的初始适配器和样本顺序。每个命令使用一张可见显卡。已保存的结果中，计图答对 1,924 张，PyTorch 答对 1,916 张，3,333 张中有 22 张独立训练后的预测类别不同。

```bash
python "$EXP/Aircraft/torch_reference_cuda.py" --root "$PWD" --initial "$WORK/01-Aircraft" --data "$AIR" --out "$WORK/torch" --weights "$PWD/data/ViT-B-16.pt"
python "$EXP/Aircraft/full_pair.py" export-jittor --stage "$WORK/01-Aircraft" --data "$AIR" --project "$PWD" --out "$WORK/compare"
python "$EXP/Aircraft/jittor_weights_in_torch.py" --work "$WORK" --aircraft-data "$AIR" --base-weights "$PWD/data/ViT-B-16.pt"
python "$EXP/Aircraft/torch_weights_in_jittor.py" --work "$WORK" --aircraft-data "$AIR"
```

独立训练的原始记录在发现 22 张预测不同时写入了 `needs_diagnosis`。随后将计图训练的适配器、合并权重分别交由 PyTorch 推理，两次均有 3,333/3,333 张预测一致。再将 PyTorch 训练的参数交由计图推理，同样有 3,333/3,333 张预测一致。[独立训练原始记录](../../results/order1/independent_training.json) · [计图权重核对结果](../../results/order1/jittor_weights_in_pytorch.json) · [PyTorch 权重核对结果](../../results/order1/pytorch_weights_in_jittor.json)

重新运行后，两个方向的结果分别保存在 `$WORK/compare/same_weights.json` 和 `$WORK/diagnostics/torchB_to_jittor/comparison.json`。
