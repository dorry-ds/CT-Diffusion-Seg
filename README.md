# Diffusion-based CT Image Generation & Segmentation Pipeline
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue.svg">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange.svg">
  <img src="https://img.shields.io/badge/License-MIT-green.svg">
  <img src="https://img.shields.io/badge/Domain-Medical_Imaging-red.svg">
</p>

> 本项目实现了一套 **基于条件扩散模型（DDPM / DDIM）+ 超分辨率网络** 的肺部CT图像病灶区域生成与分割推理管线。

## ✨ 核心功能
- 使用 **DDPM / DDIM** 进行条件控制的低分辨率图像与病灶阴影分割图生成
- 使用独立的 **Upsample Network** 对生成结果进行超分辨率增强
- 支持 **类别条件采样**
- 工程化设计，支持配置化推理、权重热更新
- 仅包含推理模块，适合部署与展示

## 🖼️ 生成效果展示 (Image & Segmentation)
| 原始图像 (CT Image) | 分割掩码 (Mask) | 类别 (Class) |
| :---: | :---: | :---: |
| ![consolidationimg](images/143622_0.png) | ![consolidationseg](images/143622_0_seg.png) | **Consolidation** |
| ![GGOimg](images/144237_5.png) | ![GGOseg](images/144237_5_seg.png) | **GGO** |

## 🧠 实现逻辑
```text
  Diffusion Model (EMA) 
          ↓
  Low-resolution Sample (128x128, 2-channel)
          ↓
  Upsample Network (Super-Resolution)
          ↓
  High-resolution Image + Segmentation Mask (512x512)
```

## 🛠️ 安装
1. 克隆项目：
   `git clone https://github.com/dorry-ds/CT-Diffusion-Seg.git`
2. 安装依赖：
   `pip install -r requirements.txt`

## 📂 准备工作

[权重文件](https://pan.baidu.com/s/1TYZn2i1EXHeLukSfxFnjqQ?pwd=w364)
链接:  https://pan.baidu.com/s/1TYZn2i1EXHeLukSfxFnjqQ?pwd=w364  提取码: w364

请将权重文件内容按以下结构放置：
- `checkpoints/ckpt_diff/`: 扩散模型权重
- `checkpoints/ckpt_up/`: 超分模型权重

## 🚀 运行推理
```bash
python infer.py \
  --labels 4 \
  --batch_size 8 \
  --sampler ddim
```
## ⚙️ 配置说明 (infer.yaml)
本项目通过 `configs/infer.yaml` 进行统一管理，核心配置分为 **病灶类别控制** 与 **采样器策略** 两部分。

### 1. 病灶类别 (Condition Labels)
模型支持以下 6 种肺部表现的定向生成，可以通过 `--labels` 参数指定：

| ID | 类别名称 (Name) | 中文说明 | 典型特征描述 |
| :-- | :--- | :--- | :--- |
| **1** | **Consolidation** | 实变 | 肺泡内空气被液体或组织取代，呈现高密度片状影 |
| **2** | **Nodular** | 结节 | 边界清晰、直径 ≤3cm 的类圆形高密度影 |
| **3** | **Emphysema** | 肺气肿 | 肺组织弹性减退，局部含气量异常增多 |
| **4** | **GGO** | 磨玻璃结节 | 模糊的云雾状增高影，不掩盖内部血管走行 |
| **5** | **Honeycombing** | 蜂窝肺 | 间质性肺炎晚期表现，呈多发的小囊状影 |
| **6** | **Normal** | 正常 | 正常的肺部解剖结构，无明显病灶表现 |

### 2. 采样器选择 (Sampler Strategy)
你可以通过 `--sampler` 参数在两种主流扩散采样算法间切换：

| 采样器 | 步数 | 特点 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **DDIM** | **35** | **极速**。利用非马尔可夫链加速，推理效率提升约 20 倍。 | 快速批量生成数据集、实时演示。 |
| **DDPM** | **700** | **高保真**。严格遵循马尔可夫去噪过程，细节表现更细腻。 | 对图像纹理要求极高的学术研究、最终成果输出。 |

> 💡 **自动逻辑**：程序已内置步数匹配逻辑。若需修改请在`configs/infer.yaml`中修改。

---

## 📂 输出说明 (Output Structure)

生成的结果将根据 `infer.yaml` 中的 `root_dir` 设置进行自动归类。默认保存路径为项目根目录下的 `output/` 文件夹。

**文件组织结构如下：**

```text
output/
└── class_GGO/              # 按类别名创建的子目录
    ├── images/             # 存放生成的 512x512 CT 灰度图像 (.png)
    └── masks/              # 存放对应的二值化分割掩码 (.png)
