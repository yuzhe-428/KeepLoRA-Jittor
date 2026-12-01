# 数据、权重与抽样

## 上游模型和代码

本实验使用 OpenAI 的 ViT-B/16 权重 `ViT-B-16.pt`，共 350,837,078 字节，SHA-256 为 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。[CLIP 权重清单](https://github.com/openai/CLIP/blob/main/clip/clip.py) · [对应权重](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)

`upstream/MTIL` 收录 KeepLoRA v1 的图文模型、适配器、分词器和数据加载代码。图文编码用 `clip/model.py`，文本分词用 `clip/simple_tokenizer.py` 和词表 `clip/bpe_simple_vocab_16e6.txt.gz`。十一域划分沿用同版本的 `MTIL_datasets/collections.py`。PyTorch 对照直接调用 `model/peft_modules.py` 的低秩适配器和 `model/prin_subspace.py` 的保护子空间更新。上游提交为 `a17f9c24a4d31593a3792d0db447f5782cdc27e3`。许可文件在 `upstream/LICENSE.KeepLoRA` 和 `upstream/LICENSE.CLIP`。[固定版本源码](https://github.com/MaolinLuo/KeepLoRA/tree/a17f9c24a4d31593a3792d0db447f5782cdc27e3/MTIL)

## 原始数据文件

任务一从 CIFAR-100 Python 版的官方训练集和测试集中分别抽样。使用细粒度标签 0 至 3，对应 apple、aquarium fish、baby、bear。下载并解开 `cifar-100-python.tar.gz` 后，数据目录包含 `train`、`test` 和 `meta`。压缩包 MD5 为 `eb9058c3a382ffc7106e4002c42a8d85`。[数据集作者页面](https://www.cs.toronto.edu/~kriz/cifar.html)

任务二使用 MNIST 的数字 0 至 3。读取官方 IDX 文件，训练集与测试集分开抽样。下表列的是解压后的文件。[TorchVision 公布的 MNIST 文件名、镜像与校验清单](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)

| 数据集 | 输入文件 | SHA-256 |
|---|---|---|
| CIFAR-100 | `meta` | `a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9` |
| CIFAR-100 | `train` | `735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b` |
| CIFAR-100 | `test` | `4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864` |
| MNIST | `train-images-idx3-ubyte` | `ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db` |
| MNIST | `train-labels-idx1-ubyte` | `65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5` |
| MNIST | `t10k-images-idx3-ubyte` | `0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7` |
| MNIST | `t10k-labels-idx1-ubyte` | `ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2` |

## 样本和顺序

`test_labels.npz` 保存本次 64 张测试图的全局类别编号 `y_test` 和任务编号 `task_test`，按原顺序取自 `prepare_data.py` 生成的 `data/fixture.npz`。用来复核对齐记录时，直接传给 `compare_runs.py --fixture`。

每个数据域选 4 类，每类从官方训练集取 8 张，从官方测试集取 8 张。两个数据域合计 64 张训练图、64 张测试图。NumPy 的 `default_rng(42)` 先处理训练集，再处理测试集，各域按类别无放回抽样后打乱。完整行号、类别与提示文字保存在 [samples.json](samples.json)。在每个划分的 64 个行号中，前 32 个来自 CIFAR-100，后 32 个来自 MNIST，行号均从 0 开始。训练批次按文件顺序分组，每批 8 张。

图像统一转为 RGB，双三次插值缩放至 224 × 224。三个通道的归一化均值为 (0.48145466, 0.45782750, 0.40821073)，标准差为 (0.26862954, 0.26130258, 0.27577711)。文本提示沿用作者两个数据域的首个模板。数字 0 对应的实际提示为 `a photo of the number: "0 - zero".`。

## 从原文件重新生成

以下示例以项目根目录为当前目录。实验环境使用 PyTorch 2.7.1、NumPy 1.26.4、Pillow 11.3.0、ftfy 6.3.1 和 regex 2026.9.29。三个输入路径可换成对应的本地路径。

```text
data/raw/
  ViT-B-16.pt
  cifar-100-python/
    meta
    train
    test
  mnist/
    train-images-idx3-ubyte
    train-labels-idx1-ubyte
    t10k-images-idx3-ubyte
    t10k-labels-idx1-ubyte
```

```shell
python prepare_data.py --weights data/raw/ViT-B-16.pt --cifar data/raw/cifar-100-python --mnist data/raw/mnist
python torch_baseline.py train
python torch_baseline.py test
```

`data/inputs.npz` 含归一化图像、文本词元、标签、任务编号和冻结编码器的参考图像特征。`data/fixture.npz` 含末层训练特征、冻结层参数、文本特征和用于保护子空间更新的两个域的特征矩阵。PyTorch 独立测试读取 `torch_results/checkpoint.npz`，将两个域的正确数、样本数和交叉熵写入 `torch_results/test.json`。

## 扩容后的类别与行号

单层消融使用 CIFAR-100 全部 100 个细类别和 MNIST 全部 10 个数字。每类独立抽取 16 张官方训练图和 16 张官方测试图，训练、测试各 1,760 张。全局标签 0–99 对应 CIFAR-100，100–109 对应 MNIST。种子为 42，每张图片的原始行号与英文类别提示保存在[单层抽样清单](../results/expanded/samples.json)。

双塔全层实验也使用这 110 个类别，从同一清单中每类保留 2 张训练图、4 张测试图，共 220 张训练图与 440 张测试图。[双塔抽样清单](../results/multilayer_full/samples.json)

以下命令在项目根目录执行。`select_samples.py` 准备单层实验的原图和归一化输入，双塔脚本按[双塔运行说明](../experiments/multilayer/README.md)从同一清单进一步取样。

```shell
python experiments/expanded/select_samples.py --cifar data/raw/cifar-100-python --mnist data/raw/mnist
```

随库提供的 `results/expanded/paired_scores.npz` 保存四组实际训练的分数和损失，可以直接重新计算跨框架逐图一致率和两种保护设置的逐张变化。四份单层末层权重位于 `results/expanded/<框架>-<保护设置>/checkpoint.npz`。[单层结果与复测步骤](../experiments/expanded/README.md)
