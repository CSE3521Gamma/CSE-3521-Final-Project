"""Final report error analysis across models (ML Engineer).

Refits the tuned classical models (settings from results/baseline/
baseline_results.json, same as the app) and measures where they make mistakes
on the 10,000-review test set:

  - error rate by star rating (1-5)
  - reviews with contrast words (but, however, although, though, yet)
  - reviews with negation (not, no, never)
  - review length quartiles
  - reviews that every trained classical model gets wrong

Run from the repo root:
    python src/error_analysis.py

Outputs go to results/error_analysis/.
"""

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from app_models import SPECS, train
from paths import FEATURES, PROCESSED, RAW_DATA, ROOT

OUT = ROOT / "results" / "error_analysis"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"logreg": "Logistic Regression", "nb": "Naive Bayes", "knn": "KNN"}
CONTRAST = re.compile(r"\b(but|however|although|though|yet)\b")
NEGATION = re.compile(r"\b(not|no|never)\b")


def main():
    y_test = np.load(FEATURES / "y_test.npy")
    test_idx = np.load(PROCESSED / "split_indices_seed44.npz")["test_idx"]
    raw = pd.read_csv(RAW_DATA)
    text = pd.read_csv(PROCESSED / "cleaned_reviews_seed44.csv")["clean_text"].values[test_idx]

    df = pd.DataFrame({
        "Id": raw["Id"].values[test_idx],
        "Score": raw["Score"].values[test_idx],
        "label": y_test,
        "clean_text": text,
    })
    df["words"] = df["clean_text"].str.split().str.len()
    df["length_quartile"] = pd.qcut(df["words"], 4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])
    df["has_contrast"] = df["clean_text"].str.contains(CONTRAST)
    df["has_negation"] = df["clean_text"].str.contains(NEGATION)

    for key, (_, rep, _) in SPECS.items():
        model = train(key)
        pred = model.predict(load_npz(FEATURES / f"X_test_{rep}.npz"))
        df[f"wrong_{key}"] = pred != y_test
        print(f"{NAMES[key]:20s} errors={int(df[f'wrong_{key}'].sum())}", flush=True)
    wrong_cols = [f"wrong_{k}" for k in SPECS]
    df["wrong_all"] = df[wrong_cols].all(axis=1)

    def rates(group_col):
        g = df.groupby(group_col, observed=True)
        table = pd.DataFrame({"reviews": g.size()})
        for key in SPECS:
            table[f"{NAMES[key]} error %"] = (g[f"wrong_{key}"].mean() * 100).round(1)
        table["All models wrong %"] = (g["wrong_all"].mean() * 100).round(1)
        return table

    by_star = rates("Score")
    by_contrast = rates("has_contrast").rename(index={False: "No contrast word", True: "Has contrast word"})
    by_negation = rates("has_negation").rename(index={False: "No negation", True: "Has negation"})
    by_length = rates("length_quartile")
    by_star.to_csv(OUT / "error_by_star.csv")
    pd.concat([by_contrast, by_negation, by_length]).to_csv(OUT / "error_by_pattern.csv")

    print("\nBy star rating\n", by_star.to_string())
    print("\nBy pattern\n", pd.concat([by_contrast, by_negation, by_length]).to_string())
    print(f"\nReviews every classical model got wrong: {int(df['wrong_all'].sum())}")
    print("  by true label:", df.loc[df["wrong_all"], "label"].value_counts().to_dict())
    print("  by star:", df.loc[df["wrong_all"], "Score"].value_counts().sort_index().to_dict())

    df.loc[df["wrong_all"], ["Id", "Score", "label", "words", "clean_text"]].to_csv(
        OUT / "reviews_all_models_wrong.csv", index=False)

    # Error rate by star rating for each model
    fig, ax = plt.subplots(figsize=(8, 4.5))
    stars = by_star.index.to_numpy()
    width = 0.2
    for i, key in enumerate(SPECS):
        ax.bar(stars + (i - 1.5) * width, by_star[f"{NAMES[key]} error %"], width, label=NAMES[key])
    ax.bar(stars + 1.5 * width, by_star["All models wrong %"], width, label="All models wrong", color="gray")
    ax.set_xticks(stars)
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Test reviews misclassified (%)")
    ax.set_title("Error rate by star rating on the test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "error_by_star.png", dpi=200)
    plt.close(fig)
    print("Saved error analysis to", OUT)


if __name__ == "__main__":
    main()
