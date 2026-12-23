# CV-097 | PCA vs LDA projections of handwritten digits

**COM404 Computer Vision — Al-Farabi University**  
**Assigned student:** Abdullah Razzaq Hussein Abbas

## Problem
Determine whether supervised LDA or unsupervised PCA gives a more discriminative low-dimensional representation of handwritten digits. Compare classification using two and nine dimensions, and examine a nonlinear visualization.

## Dataset
The [Semeion Handwritten Digit dataset](https://archive.ics.uci.edu/dataset/178/semeion+handwritten+digit) from the UCI Machine Learning Repository contains 1,593 binary 16 x 16 digit images (labels 0–9). The unchanged original files are included in `data/`, with their [CC BY 4.0 attribution](data/SOURCE.md). The first 256 entries represent pixels and the final ten entries are one-hot labels. A stratified 70/30 image-level split (seed 97) produces 1,115 training and 478 test examples.

## Run
Use Python 3 (tested with scikit-learn 1.8.0).
```bash
pip install -r requirements.txt
python compare_projections.py
```
No network download is needed after the dependencies are installed. The script recreates the numerical results and three scatter plots.

## Method
- Fit PCA (maximum variance) and LDA (separation by class labels) on the training set only, each with nine components.
- Evaluate Euclidean 5-nearest-neighbor classifiers using the first two or first nine projected coordinates. All four experiments use identical train/test examples.
- Generate t-SNE on the held-out images for visualization only, with perplexity 30 and seed 97; it is not part of classification.
- Compute Fisher's criterion on the training examples for the first LDA direction: weighted between-class scatter divided by within-class scatter.

## Results
| Projection | Correct / test | Accuracy |
|---|---:|---:|
| PCA-2 | 215 / 478 | 44.98% |
| PCA-9 | 429 / 478 | 89.75% |
| LDA-2 | 236 / 478 | 49.37% |
| LDA-9 | 432 / 478 | 90.38% |

First LDA direction: Fisher J = 7.636328 (training).
LDA-2 improves over PCA-2 by 4.39 percentage points, while LDA-9 has the highest accuracy by a small margin over PCA-9 (0.63 points). Two-dimensional projections overlap substantially.

### Visual comparison
![PCA, two dimensions](results/pca_2d.png)
![LDA, two dimensions](results/lda_2d.png)
![t-SNE visualization](results/tsne_2d.png)

The CSV and JSON files in `results/` include test accuracies, confusion matrices, class counts, and split indices. The [two-page report](report.pdf) discusses the findings.

## Limitations
Single fixed split and k=5; no independent writer-level split is possible using the bundled labels because writer identifiers are not supplied. LDA needs class labels. t-SNE depends on settings and does not give a supervised evaluation or a general out-of-sample projection. Small differences should not be interpreted as statistical significance.

## Sources and assistance
- Semeion Handwritten Digit [Dataset] (1998), UCI. https://doi.org/10.24432/C5SC8V
- scikit-learn documentation: https://scikit-learn.org/stable/
- Matplotlib documentation: https://matplotlib.org/stable/
- Python implementation, plotting, and report drafting were assisted by ChatGPT. The recorded numbers are from a real execution on the original dataset, not invented.
