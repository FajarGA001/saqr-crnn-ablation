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
- Training: AdamW (lr 1e-3, weight decay 1e-4), cosine annealing, 100 epochs for every model, batch 16, gradient clipping 5, seed 42

## Results

| Model | BiLSTM | Augmentation | Best epoch | Val CER | Test CER | Test WER |
|---|---|---|---|---|---|---|
| A | 1 | No | 17 | 33.22% | 36.07% | 86.26% |
| B | 2 | No | 81 | 30.83% | 33.89% | 81.12% |
| C | 2 | Yes | 96 | 23.64% | 26.81% | 66.27% |

Each model was run once.

### Data quality note
23 test lines (CER > 80%) were inspected and none matches its transcript: 15 images contain no handwriting, 5 show different text, and 3 only partly overlap. Without them, test CER is 28.83% (A), 27.12% (B) and 18.70% (C). This is supplementary: only high-error lines were inspected. The list is in `results/verified_lines.csv`.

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
train_saqr.py      training, evaluation and error analysis
requirements.txt   dependencies
results/           results.json, analysis.json, history_*.csv, pred_*.csv,
                   errors_*.csv, verified_lines.csv, val_cer.png, loss.png
```
`pred_*.csv` and `errors_*.csv` contain reference transcripts from SAQR (CC BY 4.0, Kasem et al.).

## Limitations
No multi-seed evaluation and no comparison with pre-trained Transformer models.

## Citation
Kasem, M. S., et al. (2026). A paired printed-handwritten Arabic line dataset for handwriting recognition and cross-modal retrieval. *Scientific Data*. https://doi.org/10.1038/s41597-026-08545-w
