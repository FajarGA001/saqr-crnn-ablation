# Arabic Handwritten Line Recognition on SAQR (CNN-BiLSTM-CTC)

An ablation study of recurrent depth and image augmentation for offline Arabic handwritten text recognition.

**Author:** Fajar Gustri Amanda, Department of Informatics, UIN Sultan Maulana Hasanuddin Banten
**Course:** Deep Learning, final project (2026)

## Research questions
1. Does a second BiLSTM layer reduce CER and WER?
2. Does mild image augmentation improve generalisation to unseen writers?

## Dataset
SAQR (Kasem et al.), CC BY 4.0: https://doi.org/10.5281/zenodo.21800019
The dataset is **not** redistributed here.

| Split | Lines | Writers |
|---|---|---|
| Train | 1,575 | 231 |
| Validation | 335 | 49 |
| Test | 353 | 51 |

Splits are writer-independent, and the script checks this before training.

## Method
- Preprocessing: greyscale, horizontal mirroring (right-to-left script), height 64 px, width up to 1024 px
- Model: 4 convolutional blocks (32, 64, 128, 256), 1 or 2 BiLSTM layers (256 units per direction), linear output, CTC loss
- Training: AdamW (lr 1e-3, weight decay 1e-4), cosine annealing (100 epochs), batch 16, gradient clipping 5, early stopping from epoch 40 (patience 15), seed 42

## Results

| Model | BiLSTM | Augmentation | Epochs | Val CER | Test CER | Test WER |
|---|---|---|---|---|---|---|
| A | 1 | No | 40 | 33.33% | 36.03% | 85.20% |
| B | 2 | No | 40 | 31.09% | 34.09% | 80.97% |
| C | 2 | Yes | 100 | 24.00% | 27.07% | 65.72% |

**Caution:** C trained longer than A and B, so its improvement cannot be attributed to augmentation alone. Each model was run once.

## Reproduce (Google Colab, GPU)
```bash
wget -O saqr.zip "https://zenodo.org/records/21800019/files/SAQR_Dataset.zip?download=1"
unzip -q saqr.zip -d data
pip install -r requirements.txt
python train_saqr.py
```
Exact numbers may differ slightly between GPUs and library versions.

## Repository structure
```
train_saqr.py      training and evaluation
requirements.txt   dependencies
results/           results.json, history_*.csv, pred_*.csv, val_cer.png
```

## Limitations
No multi-seed evaluation, no character-level error analysis, and no comparison with pre-trained Transformer models.

## Citation
Kasem, M. S., et al. (2026). A paired printed-handwritten Arabic line dataset for handwriting recognition and cross-modal retrieval. *Scientific Data*. https://doi.org/10.1038/s41597-026-08545-w
