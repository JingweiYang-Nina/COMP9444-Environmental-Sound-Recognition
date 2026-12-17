# Environmental Sound Recognition with Overlapping Sources

**English** | [中文](README.md)

**CNN and CRNN Evaluation on ESC-50**

> UNSW **COMP9444 — Neural Networks and Deep Learning** (Term 3, 2026)
> Group Project 002 · Team **Converged**

This project looks at how deep-learning classifiers cope when **several environmental sounds play at once**. Standard benchmarks such as ESC-50 give each clip one label, but real scenes (a dog barking over rain and traffic) are polyphonic. We built synthetic mixtures of **1, 2 or 4** ESC-50 recordings, turned the task into **50-class multi-label prediction**, and compared CNN and CRNN models under several training setups.

---

## Highlights

| | n = 1 | n = 2 | n = 4 |
|---|---|---|---|
| **CRNN** (AdamW, mean pooling) — best overall | **58.00%** | **43.25%** | **34.70%** |
| CNN (AdamW, matched training) | 36.90% | 25.60% | 23.47% |
| CRNN (attention pooling) | 59.40% | 42.05% | 33.82% |
| CRNN (initial SGD setup) | 13.20% | 12.45% | 15.80% |

*Mean five-fold held-out **Recall@n** (n = number of overlapping sources).*

- **Training settings matter more than expected:** switching the same CRNN from SGD to AdamW (LR = 0.001) raised Recall@1 from 13.2% to 58.0%.
- **Under matched training, the CRNN beats the CNN at every mixture size.** The bidirectional GRU helps model events over time.
- **Shared temporal attention** gives a small single-source gain but does not improve multi-source recall.
- **Full recovery is very hard:** at n = 4, the best Exact Match across all eight configurations was only 0.30%. The models usually find *some* of the sources, rarely all of them.
- **Error analysis** over 3,000 held-out mixtures shows the weak SGD-CRNN concentrated 34.7% of its predictions on just five classes (uniform would be 10%).

## Method

**Data — [ESC-50](https://github.com/karolpiczak/ESC-50):** 2,000 five-second clips, 50 classes, 40 clips per class, 5 official folds.

**Preprocessing**
- Mono, 44.1 kHz, fixed to 5 s → 128-bin log-Mel spectrogram (`n_fft=1024`, `hop_length=512`, ≈ 128 × 431), scaled to [0, 1].
- Mixtures: recordings from different classes are RMS-balanced, given random gains of −3 to +3 dB, summed and peak-normalised to 0.95. Their labels form a multi-hot target.
- Mixtures are generated separately inside each train / val / test split, and source recordings that appear in more than one fold are excluded to avoid leakage.

**Models**
- **CNN:** 3 conv blocks (24 → 48 → 48 channels, BatchNorm + ReLU) → fully connected classifier.
- **CRNN:** same conv backbone → bidirectional GRU (hidden 64) → temporal mean pooling (or shared attention pooling).
- 50 logits, `BCEWithLogitsLoss`, batch size 32, 50 epochs.

**Evaluation**
- Five-fold protocol: one fold for test, the next for validation, the other three for training.
- Each fold: 2,400 training mixtures (800 each for n = 1, 2, 4); 200 validation and 200 test mixtures per n.
- Metrics: **Recall@n** (share of the n true labels found in the top-n predictions) and **Exact Match** (all n labels recovered).

**Experiments**
1. Single-label CNN baseline (improved CNN: 23.65% → 49.10% accuracy)
2. Multi-label CNN vs CRNN (SGD)
3. CRNN optimisation fix (AdamW)
4. Matched CNN vs CRNN (AdamW)
5. Mean vs attention pooling
6. Learning-rate, convolution-depth and dropout studies
7. Error analysis across eight configurations

## Repository contents

| File | Description |
|---|---|
| [`Converged_Project002_Notebook.ipynb`](Converged_Project002_Notebook.ipynb) | Full implementation, experiments, plots and analysis (outputs saved, so you can read it without rerunning) |
| [`Converged_Project002_Report.pdf`](Converged_Project002_Report.pdf) | Final written report (IEEE format) |
| [`Converged_Project002_Presentation.pdf`](Converged_Project002_Presentation.pdf) | Presentation slides (PDF) |
| [`Converged_Project002_Presentation.pptx`](Converged_Project002_Presentation.pptx) | Presentation slides (PowerPoint) |

## How to run

```bash
pip install torch librosa numpy pandas matplotlib jupyter
jupyter notebook Converged_Project002_Notebook.ipynb
```

Run all cells in order. The notebook downloads ESC-50 automatically and writes audio, cached features, checkpoints and results under `new/`. Finished runs are reused; set `REBUILD_RESULTS = True` to retrain everything. Training all configurations across five folds takes a long time on CPU, so a GPU is recommended.

## Tech stack

Python · PyTorch · librosa · NumPy · pandas · Matplotlib · Jupyter

## Team Converged

Zhenyi Huang · Chenyu Wu · **Jingwei Yang** · Zongyang Yao · Chi Zhang

## References

1. K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," *ACM Multimedia*, 2015.
2. J. Salamon and J. P. Bello, "Deep Convolutional Neural Networks and Data Augmentation for Environmental Sound Classification," *IEEE Signal Processing Letters*, 2017.
3. Z. Zhang et al., "Learning Attentive Representations for Environmental Sound Classification," *IEEE Access*, 2019.
4. V. Boddapati et al., "Classifying Environmental Sounds Using Image Recognition Networks," *Procedia Computer Science*, 2017.

---

*Coursework for UNSW COMP9444. Shared for portfolio purposes.*
