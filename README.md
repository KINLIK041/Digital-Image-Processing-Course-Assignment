# 停车位占用检测与车牌区域增强系统

<p align="center">
  <img src="data/outputs/photo_tuned/detection_overview.png" alt="Detection Overview" width="80%">
</p>

<p align="center">
  <b>数字图像处理</b> · 课程项目<br>
  基于经典图像处理算法的停车位占用检测与车牌增强系统
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-4.8+-green.svg" alt="OpenCV">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

---

## 项目演示

### 最终检测效果

参数调优后的最佳检测结果，展示了完整处理流水线的输出：

<p align="center">
  <img src="data/outputs/photo_tuned/final_report.png" alt="Final Report" width="90%">
</p>

### 处理流水线各阶段

<p align="center">
  <img src="data/outputs/photo_tuned/all_stages.png" alt="Pipeline Stages" width="90%">
</p>

### 边缘检测方法对比

四种边缘检测算子在停车场场景下的表现对比：

<p align="center">
  <img src="data/outputs/photo_tuned/edge_comparison.png" alt="Edge Detection Comparison" width="85%">
</p>

### 频域滤波对比

不同低通滤波器与高频增强效果对比：

<p align="center">
  <img src="data/outputs/photo_tuned/frequency_comparison.png" alt="Frequency Domain Comparison" width="85%">
</p>

### 参数扫描

关键参数的系统化扫描实验：

<p align="center">
  <img src="data/outputs/photo_tuned/parameter_sweep.png" alt="Parameter Sweep" width="85%">
</p>

---

## 系统架构

```
图像输入 → 灰度化 → 预处理 → 边缘检测 → 图像分割
                                    ↓
      车牌增强 ← 车位占用判断 ← 频域处理 ← 形态学处理
         ↓
    结果可视化
```

## 功能模块

| 模块 | 文件 | 算法 |
|------|------|------|
| **预处理** | `preprocessing.py` | 灰度化、直方图均衡、CLAHE、对比度拉伸、均值/中值/高斯滤波 |
| **边缘检测** | `edge_detection.py` | Sobel、Prewitt、Roberts（手动卷积实现）、Canny（完整 5 步实现） |
| **图像分割** | `segmentation.py` | 固定阈值、Otsu 最大类间方差、自适应阈值、区域生长、连通域分析 |
| **形态学** | `morphological.py` | 腐蚀、膨胀、开运算、闭运算、梯度、顶帽/黑帽变换 |
| **频域处理** | `frequency_domain.py` | 理想/巴特沃斯/高斯低通滤波、高频增强、同态滤波 |
| **占用检测** | `parking_detector.py` | 边缘密度 + 亮度方差联合评分，Otsu 自动阈值 |
| **车牌增强** | `license_plate.py` | 形态学梯度 → 连通域候选提取 → CLAHE → 双边滤波 → 反锐化掩模 → 自适应二值化 |
| **自动调参** | `auto_params.py` | 图像特征分析 → 智能参数推荐（亮度、对比度、阴影、噪声诊断） |
| **交互调参** | `interactive_ui.py` | OpenCV 滑块实时预览，参数即时调整 |
| **评估系统** | `evaluation.py` | 方法对比、参数扫描、失败案例分析 |

## 环境要求

- Python 3.10+
- 依赖安装：

```bash
pip install -r requirements.txt
```

### 依赖项

```
opencv-python>=4.8.0
numpy>=1.24.0
scipy>=1.10.0
matplotlib>=3.7.0
pyyaml>=6.0
scikit-image>=0.20.0
```

## 快速开始

### 1. 准备数据

将停车场照片放入 `data/raw/`：

```
data/raw/photo01.jpg
data/raw/photo02.jpg
```

建议使用斜拍角度的照片（能看清车位布局和车牌），覆盖不同光照条件。

### 2. 图像分析与自动诊断

```bash
python src/main.py --image data/raw/photo01.jpg --analyze
```

输出图像统计指标（亮度、对比度、阴影比例、噪声水平）和智能参数推荐。

### 3. 标注停车位 ROI

```bash
python src/main.py --image data/raw/photo01.jpg --interactive
```

鼠标依次点击每个停车位的 4 个角点，标注结果保存在 `config/parking_rois.yaml`。

### 4. 交互式参数调优（推荐）

```bash
python src/main.py --image data/raw/photo01.jpg --tune
```

实时拖动滑块调整参数，画面即时更新——找到最理想的效果后按 `s` 保存。

### 5. 运行完整流水线

```bash
# 全自动模式
python src/main.py --image data/raw/photo01.jpg --auto

# 手动指定阈值
python src/main.py --image data/raw/photo01.jpg --occupancy-threshold 0.25

# 自动查找最优阈值
python src/main.py --image data/raw/photo01.jpg --auto-threshold
```

所有输出保存在 `data/outputs/<图片名>/`。

## 命令速查

| 命令 | 用途 |
|------|------|
| `--analyze` | 图像质量诊断 + 参数推荐 |
| `--interactive` | 鼠标标注停车位 ROI |
| `--tune` | 交互式参数调优（实时 OpenCV 预览） |
| `--auto` | 全自动运行（智能选择参数） |
| `--compare-edges` | 四种边缘检测方法对比 |
| `--compare-all` | 一键生成所有方法对比图 |
| `--generate-synthetic --num 10` | 生成合成测试数据 |

## 参数调优指南

### 占用检测阈值 `--occupancy-threshold`（核心参数）

| 场景 | 建议阈值 | 说明 |
|------|----------|------|
| 暗色车辆 / 大面积阴影 | `0.20 ~ 0.30` | 降低阈值使检测更敏感 |
| 正常光照 | `0.30 ~ 0.40` | 默认 0.35 适合多数场景 |
| 浅色车辆 / 强光环境 | `0.40 ~ 0.55` | 避免空地误判为占用 |

### 预处理方法选择

| 图像问题 | 推荐预处理 |
|----------|-----------|
| 阴影不均、局部过暗 | `clahe` + `gaussian_filter` |
| 整体偏暗 | `hist_eq` + `gaussian_filter` |
| 噪声较多 | `median_filter` + `clahe` |
| 低对比度 | `contrast_stretch` + `clahe` |
| 存在反光/过曝 | `homomorphic` + `clahe` |

## 自动参数选择

系统自动分析每张图像的以下特征，智能推荐最优参数：

- 亮度均值与标准差
- 对比度范围
- 阴影区域比例（亮度 < 60）
- 高光/反光区域比例（亮度 > 220）
- 边缘能量（Sobel 梯度幅值）
- 噪声水平（Laplacian 方差）
- 图像熵值

## 输出文件说明

`data/outputs/<图片名>/` 目录下的关键输出：

| 文件 | 内容 |
|------|------|
| `final_report.png` | 最终综合结果图（占用标注 + 车牌增强） |
| `all_stages.png` | 处理流水线全部阶段汇总 |
| `edge_comparison.png` | 四种边缘检测方法对比 |
| `frequency_comparison.png` | 频域处理方法对比 |
| `canny_threshold_sweep.png` | Canny 阈值参数扫描 |
| `parking_detection.png` | 停车位占用检测标注图 |
| `plate_P1_0.png` | 车牌区域增强结果 |
| `plate_P1_0_binary.png` | 车牌二值化结果 |

## 实验脚本

```bash
# 实验一：方法对比
python experiment/run_experiment_01_method_comparison.py

# 实验二：参数调优
python experiment/run_experiment_02_parameter_tuning.py

# 实验三：失败案例分析
python experiment/run_experiment_03_failure_cases.py
```

## 关键算法

### 停车位占用检测

采用双特征联合评分机制，无需训练数据：

1. **边缘密度**：ROI 内边缘像素占比 → 空位地面均匀，有车时边缘显著增多
2. **亮度方差**：ROI 内灰度方差 → 有车时纹理丰富、方差大

```
score = 0.5 × edge_score + 0.5 × var_score
```

通过 Otsu 类间方差最大化在分数分布上自动确定最优分类阈值。

### 车牌区域增强

两步走策略：

1. **候选提取**：形态学梯度 → Otsu 二值化 → 闭运算融合 → 连通域分析 → 宽高比过滤（2.0~5.5）
2. **增强流水线**：CLAHE → 双边滤波（保边去噪） → 反锐化掩模（锐化字符） → 顶帽变换（强调细节） → 自适应阈值二值化

## 项目结构

```
shutu-homework/
├── src/
│   ├── main.py              # CLI 入口
│   ├── pipeline.py          # 流水线编排器
│   ├── preprocessing.py     # 预处理模块
│   ├── edge_detection.py    # 边缘检测（手动实现）
│   ├── segmentation.py      # 图像分割
│   ├── morphological.py     # 形态学处理
│   ├── frequency_domain.py  # 频域处理
│   ├── parking_detector.py  # 停车位占用检测
│   ├── license_plate.py     # 车牌提取与增强
│   ├── auto_params.py       # 自动参数选择
│   ├── interactive_ui.py    # 交互式调参界面
│   ├── visualization.py     # 结果可视化
│   ├── evaluation.py        # 评估系统
│   ├── synthetic_data.py    # 合成数据生成
│   └── config_loader.py     # ROI 配置管理
├── experiment/
│   ├── run_experiment_01_method_comparison.py
│   ├── run_experiment_02_parameter_tuning.py
│   └── run_experiment_03_failure_cases.py
├── config/
│   └── parking_rois.yaml
├── photo_tuned/             # 调参后的最佳结果展示
├── requirements.txt
└── README.md
```


## 贡献

欢迎提交 Issue 和 Pull Request！

- 报告 Bug → [Issues](https://github.com/KINLIK041/Digital-Image-Processing-Course-Assignment/issues)
- 提出改进建议 → [Discussions](https://github.com/KINLIK041/Digital-Image-Processing-Course-Assignment/discussions)

---
<p align="center">
  <sub>所有核心算法均采用手动实现（不依赖黑盒调用），代码中包含详细的原理解释。</sub>
</p>
