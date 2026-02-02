# Siena EEG 预处理流水线

本仓库提供了一套针对 **Siena Scalp EEG 数据集** 的标准化且鲁棒的预处理流水线。该工具专为从事癫痫发作检测和预测任务的研究人员设计，确保了数据处理的一致性、信号质量以及客观的数据集划分。

## 🚀 核心特性

- **标准化信号处理**：
  - 自动将录制通道映射到标准 19 通道系统（10-20 导联方案）。
  - 滤波：包含 0.5-70Hz 带通滤波和 50Hz 陷波处理。
  - 重采样：统一至 200Hz。
  - 标准化：对每个录制文件进行 Z-Score 归一化。
- **全局时间轴同步**：
  - 通过为每位患者构建连续的全局时间轴，完美处理跨天录制和跨文件的发作事件。
  - 自动修复原始元数据中的“时间倒流”和录制重叠问题。
- **先进的索引系统**：
  - 自动生成训练、验证和测试集的切片索引。
  - **受试者独立划分**：预置了严格的受试者划分方案，确保不同集合间无患者重叠。
  - **安全缓冲区 (Safety Buffer)**：在发作前后实施 1 小时的“灰色地带”隔离，确保间歇期（Interictal）样本的纯净性。
  - **数据增强**：支持通过调整发作期（Ictal）样本的步长来应对类别不平衡问题。

## 📦 安装说明

确保您的环境已安装 Python 3.8+。安装必要的依赖库：

```bash
pip install numpy mne argparse
```

## 🛠 使用方法

预处理过程分为两个串行步骤：

### 步骤 1：信号处理
将原始 `.edf` 文件转换为标准化的 `.npy` 信号矩阵。

```bash
python process1_siena_signals.py --raw_path /path/to/siena_dataset --output_path ./processed_data --workers 8
```

### 步骤 2：索引生成
构建全局时间轴并生成用于训练和评估的 CSV 索引文件。

```bash
python process2_siena_index.py --raw_path /path/to/siena_dataset --output_path ./processed_data
```

## 📁 输出目录结构

流水线运行后将生成以下结构：

```text
processed_data/
├── signals/              # 标准化后的 .npy 文件
│   ├── PN00-1.npy
│   └── ...
├── train/
│   └── index.csv         # 训练集索引
├── val/
│   └── index.csv         # 验证集索引
└── test/
    └── index.csv         # 测试集索引
```

## 📊 预处理细节

### 标准 19 通道列表
`FP1, FP2, F7, F8, T7, T8, P7, P8, F3, F4, C3, C4, P3, P4, O1, O2, Fz, Cz, Pz`

### 索引 CSV 格式说明
- `filename`: 对应的 `.npy` 文件名。
- `start_index`: 窗口在信号中的起始采样点索引。
- `end_index`: 窗口的结束采样点索引。
- `label`: `0` 代表正常/间歇期 (Interictal)，`1` 代表发作期 (Ictal)。
- `zone`: 
  - `pure_normal`: 纯净间歇期数据（距离任何发作至少 1 小时）。
  - `ictal`: 发作期数据。
  - `gray`: 位于 1 小时缓冲区内的数据（默认从训练集中剔除，但可用于评估）。

## 📝 许可协议
本项目采用 MIT 开源许可协议。

## 🙏 鸣谢
特别鸣谢 Siena Scalp EEG 数据库的创作者以及 `mne-python` 社区的贡献者。
