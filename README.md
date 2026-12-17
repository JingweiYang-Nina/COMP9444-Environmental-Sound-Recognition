# 重叠声源下的环境声音识别

[English](README.en.md) | **中文**

**基于 ESC-50 的 CNN 与 CRNN 对比评估**

> UNSW **COMP9444 — 神经网络与深度学习**（Neural Networks and Deep Learning，2026 年第 3 学期）
> 小组项目 002 · 团队 **Converged**

这个项目研究的是：**多个环境声音同时出现时**，深度学习分类器还能不能把它们都认出来。ESC-50 这类标准数据集里每段音频只有一个标签，但真实场景往往是多个声音叠在一起的（比如下雨声、车流声里夹着狗叫）。我们把 **1、2 或 4 段** ESC-50 录音混合在一起，把任务改成 **50 类多标签预测**，并在几种不同的训练设置下对比了 CNN 和 CRNN。

---

## 主要结果

| | n = 1 | n = 2 | n = 4 |
|---|---|---|---|
| **CRNN**（AdamW，均值池化）—— 整体最佳 | **58.00%** | **43.25%** | **34.70%** |
| CNN（AdamW，相同训练设置） | 36.90% | 25.60% | 23.47% |
| CRNN（注意力池化） | 59.40% | 42.05% | 33.82% |
| CRNN（最初的 SGD 设置） | 13.20% | 12.45% | 15.80% |

*表中为五折交叉验证测试集上的平均 **Recall@n**（n = 混合在一起的声源个数）。*

- **训练设置的影响比预想的大得多：** 同一个 CRNN 只把优化器从 SGD 换成 AdamW（学习率 0.001），Recall@1 就从 13.2% 提升到 58.0%。
- **训练设置相同时，CRNN 在所有混合数量下都优于 CNN。** 双向 GRU 能更好地建模声音事件在时间上的变化。
- **共享时间注意力池化** 对单声源有小幅提升，但没有提高多声源的召回率。
- **把所有声源都认全非常难：** n = 4 时，8 种配置中最好的 Exact Match（完全匹配率）也只有 0.30%。模型通常能认出 *一部分* 声源，很少能全部认出。
- **错误分析**（3,000 个测试混合样本）发现，表现最差的 SGD-CRNN 有 34.7% 的预测集中在 5 个类别上（均匀分布时应为 10%）。

## 方法

**数据集 —— [ESC-50](https://github.com/karolpiczak/ESC-50)：** 2,000 段 5 秒音频，50 个类别，每类 40 段，官方划分为 5 折。

**预处理**
- 单声道，44.1 kHz，统一裁剪/补齐到 5 秒 → 128 维 log-Mel 频谱图（`n_fft=1024`，`hop_length=512`，大小约 128 × 431），归一化到 [0, 1]。
- 混合方式：从不同类别中选取录音，先做 RMS 音量对齐，再随机加 −3 到 +3 dB 的增益，相加后做峰值归一化（0.95）。各段录音的标签组成 multi-hot 目标向量。
- 混合样本在训练 / 验证 / 测试集内部分别生成；出现在多个折中的源录音被剔除，避免数据泄漏。

**模型**
- **CNN：** 3 个卷积块（24 → 48 → 48 通道，BatchNorm + ReLU）→ 全连接分类层。
- **CRNN：** 相同的卷积主干 → 双向 GRU（隐藏层 64）→ 时间维均值池化（或共享注意力池化）。
- 输出 50 个 logits，损失函数 `BCEWithLogitsLoss`，batch size 32，训练 50 个 epoch。

**评估方式**
- 五折协议：一折做测试，下一折做验证，其余三折做训练。
- 每一折：2,400 个训练混合样本（n = 1、2、4 各 800 个）；验证集和测试集每个 n 各 200 个。
- 评估指标：**Recall@n**（模型前 n 个预测中命中真实标签的比例）和 **Exact Match**（n 个标签全部命中的比例）。

**实验流程**
1. 单标签 CNN 基线（改进后的 CNN：准确率 23.65% → 49.10%）
2. 多标签 CNN vs CRNN（SGD）
3. CRNN 优化器修正（AdamW）
4. 相同训练设置下的 CNN vs CRNN（AdamW）
5. 均值池化 vs 注意力池化
6. 学习率、卷积层数和 dropout 对比实验
7. 8 种配置的错误分析

## 仓库内容

| 文件 | 说明 |
|---|---|
| [`Converged_Project002_Notebook.ipynb`](Converged_Project002_Notebook.ipynb) | 完整代码、实验、图表和分析（已保存运行结果，不用重新运行也能直接看） |
| [`Converged_Project002_Report.pdf`](Converged_Project002_Report.pdf) | 最终书面报告（IEEE 格式） |
| [`Converged_Project002_Presentation.pdf`](Converged_Project002_Presentation.pdf) | 展示幻灯片（PDF） |
| [`Converged_Project002_Presentation.pptx`](Converged_Project002_Presentation.pptx) | 展示幻灯片（PowerPoint） |

## 如何运行

```bash
pip install torch librosa numpy pandas matplotlib jupyter
jupyter notebook Converged_Project002_Notebook.ipynb
```

按顺序运行所有单元格即可。Notebook 会自动下载 ESC-50，并把音频、缓存特征、模型权重和结果写到 `new/` 文件夹。已完成的实验会直接复用；如果想全部重新训练，把 `REBUILD_RESULTS` 设为 `True`。五折全部配置在 CPU 上训练耗时很长，建议使用 GPU。

## 技术栈

Python · PyTorch · librosa · NumPy · pandas · Matplotlib · Jupyter

## 团队 Converged

Zhenyi Huang · Chenyu Wu · **Jingwei Yang（杨经纬）** · Zongyang Yao · Chi Zhang

## 参考文献

1. K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," *ACM Multimedia*, 2015.
2. J. Salamon and J. P. Bello, "Deep Convolutional Neural Networks and Data Augmentation for Environmental Sound Classification," *IEEE Signal Processing Letters*, 2017.
3. Z. Zhang et al., "Learning Attentive Representations for Environmental Sound Classification," *IEEE Access*, 2019.
4. V. Boddapati et al., "Classifying Environmental Sounds Using Image Recognition Networks," *Procedia Computer Science*, 2017.

---

*本项目为 UNSW COMP9444 课程作业，仅作作品集展示用途。*
