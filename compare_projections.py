"""CV-097: compare linear digit projections using the same held-out test set.
AI-assisted implementation. See README for references and limitations.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 97

def load_digits():
    raw = np.loadtxt(ROOT / "data" / "semeion.data")
    x, one_hot = raw[:, :256], raw[:, 256:]
    assert x.shape == (1593, 256) and one_hot.shape == (1593, 10)
    assert np.isin(x, [0, 1]).all()
    assert np.isin(one_hot, [0, 1]).all() and (one_hot.sum(axis=1) == 1).all()
    return x, one_hot.argmax(axis=1)

def fisher_ratio(x, y, direction):
    # Project training images onto the first LDA direction and compute
    # between-class scatter / within-class scatter along that direction.
    z = x @ direction
    center = z.mean()
    between, within = 0.0, 0.0
    for digit in np.unique(y):
        group = z[y == digit]
        between += len(group) * (group.mean() - center)**2
        within += np.sum((group - group.mean())**2)
    return float(between / within)

def scatter(z, labels, title, stem):
    fig, ax = plt.subplots(figsize=(5.6, 4.3), layout="constrained")
    colors = plt.get_cmap("tab10")
    for digit in range(10):
        pts = z[labels == digit]
        ax.scatter(pts[:, 0], pts[:, 1], s=15, alpha=.75,
                   color=colors(digit), label=str(digit), linewidths=0)
    ax.set(title=title, xlabel="Component 1", ylabel="Component 2")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, -.17),
              frameon=False, fontsize=9, markerscale=1.3)
    ax.grid(alpha=.18)
    fig.savefig(OUT / f"{stem}.png", dpi=135, facecolor="white")
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    x, y = load_digits()
    train, test = train_test_split(np.arange(len(y)), test_size=.30,
                                   stratify=y, random_state=SEED)
    xtr, xte, ytr, yte = x[train], x[test], y[train], y[test]
    rows, projections, matrices = [], {}, {}
    # Fit both projection families ONLY to training data.
    for name, transformer in [
        ("PCA", PCA(n_components=9, svd_solver="full")),
        ("LDA", LinearDiscriminantAnalysis(n_components=9, solver="svd"))
    ]:
        tr = transformer.fit_transform(xtr, ytr)
        te = transformer.transform(xte)
        projections[name] = te
        if name == "LDA":
            fisher = fisher_ratio(xtr, ytr, transformer.scalings_[:, 0])
        else:
            variance = transformer.explained_variance_ratio_.tolist()
        # Use exactly the first 2 or 9 coordinates of each fitted basis.
        for d in (2, 9):
            knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
            knn.fit(tr[:, :d], ytr)
            pred = knn.predict(te[:, :d])
            key = f"{name}-{d}"
            rows.append({"method": key, "dimensions": d,
                         "correct": int((pred == yte).sum()),
                         "test_count": len(yte),
                         "accuracy": float(accuracy_score(yte, pred))})
            matrices[key] = confusion_matrix(yte, pred, labels=np.arange(10)).tolist()
    # t-SNE is a visualization of the same held-out examples, not a classifier.
    tsne = TSNE(n_components=2, perplexity=30, init="pca",
                learning_rate="auto", random_state=SEED,
                max_iter=1000).fit_transform(xte)
    scatter(projections["PCA"][:, :2], yte, "PCA - 2D (test set)", "pca_2d")
    scatter(projections["LDA"][:, :2], yte, "LDA - 2D (test set)", "lda_2d")
    scatter(tsne, yte, "t-SNE - 2D (visualization only)", "tsne_2d")
    with open(OUT / "accuracy.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(OUT / "split_indices.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index_zero_based", "split", "digit"])
        for split, indices in [("train", train), ("test", test)]:
            writer.writerows((int(i), split, int(y[i])) for i in indices)
    metrics = {"seed": SEED, "training_count": len(train), "test_count": len(test),
               "knn_neighbors": 5, "accuracy": rows, "fisher_j_lda1": fisher,
               "pca_explained_variance_ratio": variance,
               "confusion_matrices": matrices,
               "train_class_counts": np.bincount(ytr, minlength=10).tolist(),
               "test_class_counts": np.bincount(yte, minlength=10).tolist()}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Train: {len(train)} | Test: {len(test)}")
    for row in rows:
        print(f"{row['method']}: {row['correct']}/{row['test_count']} = {100*row['accuracy']:.2f}%")
    print(f"Fisher J for LDA1 (training): {fisher:.6f}")

if __name__ == "__main__":
    main()
