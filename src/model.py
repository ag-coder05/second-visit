from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest import CUTOFFS


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "backtest.parquet"
REPORT_DIR = ROOT / "reports"
RESULTS_DIR = ROOT / "results"


FEATURES = [
    "recency_days",
    "frequency_90d",
    "frequency_180d",
    "spend_90d",
    "avg_order_value",
    "tenure_days",
    "unique_products",
    "return_rate",
    "is_wholesale",
    "is_uk",
    "is_q4",
]

LOG_FEATURES = [
    "frequency_90d",
    "frequency_180d",
    "spend_90d",
    "avg_order_value",
    "tenure_days",
    "unique_products",
    "return_rate",
]

RECENCY_BINS = [-1, 7, 14, 30, 45, 60, 75, np.inf]


def prepare_features(df):
    features = df[FEATURES].copy().astype(float)

    # A few large buyers account for unusually high spending.
    for column in LOG_FEATURES:
        if (features[column] < 0).any():
            raise ValueError(f"Negative values found in {column}")

        features[column] = np.log1p(features[column])

    return features


def recency_baseline(train, test):
    train_bands = pd.cut(
        train["recency_days"],
        bins=RECENCY_BINS,
        labels=False,
    )

    test_bands = pd.cut(
        test["recency_days"],
        bins=RECENCY_BINS,
        labels=False,
    )

    overall_rate = train["churn"].mean()

    stats = (
        train.groupby(train_bands)["churn"]
        .agg(["sum", "count"])
    )

    # Pull small groups slightly towards the overall training rate.
    smoothing = 10

    rates = (
        stats["sum"] + smoothing * overall_rate
    ) / (
        stats["count"] + smoothing
    )

    probabilities = test_bands.map(rates).fillna(overall_rate)

    return probabilities.to_numpy(dtype=float)


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            alpha=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        )),
    ])


def get_train_test(df, cutoff):
    # Only use training labels whose 90-day window has finished.
    train = df[df["horizon_end"] <= cutoff].copy()

    test = df[df["cutoff"] == cutoff].copy()

    if train.empty or test.empty:
        raise ValueError(f"Empty split for {cutoff.date()}")

    assert train["horizon_end"].max() <= cutoff
    assert train["cutoff"].max() < cutoff

    if train["churn"].nunique() < 2:
        raise ValueError("Training data needs both churn classes.")

    if test["churn"].nunique() < 2:
        raise ValueError("Test data needs both churn classes.")

    return train, test


def evaluate_predictions(y_true, probabilities):
    probabilities = np.asarray(probabilities, dtype=float)

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    return {
        "pr_auc": average_precision_score(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "brier_score": brier_score_loss(y_true, probabilities),
        "mean_prediction": probabilities.mean(),
    }


def reliability_data(y_true, probabilities, model_name, cutoff):
    probabilities = np.asarray(probabilities)

    observed, predicted = calibration_curve(
        y_true,
        probabilities,
        n_bins=10,
        strategy="uniform",
    )

    edges = np.linspace(0, 1, 11)

    bin_ids = np.searchsorted(edges[1:-1], probabilities)

    counts = np.bincount(bin_ids, minlength=10)

    return pd.DataFrame({
        "cutoff": cutoff.date(),
        "model": model_name,
        "predicted_probability": predicted,
        "observed_churn": observed,
        "customers": counts[counts > 0],
    })


def plot_reliability(reliability):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 9),
        sharex=True,
        sharey=True,
    )

    fig.patch.set_facecolor("#FAF8F3")

    colors = {
        "Recency baseline": "#D97745",
        "Logistic regression": "#176B60",
    }

    for ax, cutoff in zip(axes.flat, CUTOFFS[1:]):
        ax.set_facecolor("#FAF8F3")

        window = reliability[
            reliability["cutoff"] == cutoff.date()
        ]

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#999999",
            linewidth=1.2,
            label="Perfect calibration",
        )

        for model_name, color in colors.items():
            points = window[window["model"] == model_name]

            ax.plot(
                points["predicted_probability"],
                points["observed_churn"],
                marker="o",
                markersize=5,
                linewidth=2,
                color=color,
                label=model_name,
            )

        ax.set_title(
            cutoff.strftime("%d %b %Y"),
            fontsize=12,
            fontweight="bold",
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.grid(alpha=0.15)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Do predicted churn probabilities match reality?",
        fontsize=17,
        fontweight="bold",
        color="#202C29",
    )

    fig.supxlabel("Predicted churn probability")
    fig.supylabel("Observed churn rate")

    plt.tight_layout(rect=[0.02, 0.02, 1, 0.95])

    fig.savefig(
        REPORT_DIR / "reliability.png",
        dpi=180,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )

    plt.close(fig)


def train_and_evaluate():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)

    metrics = []
    predictions = []
    reliability_tables = []
    coefficients = []

    for cutoff in CUTOFFS[1:]:
        train, test = get_train_test(df, cutoff)

        print(f"\n--- EVALUATION: {cutoff.date()} ---")
        print(f"Training rows: {len(train):,}")
        print(f"Test customers: {len(test):,}")

        print(f"Training churn rate: {train['churn'].mean():.2%}")
        print(f"Test churn rate: {test['churn'].mean():.2%}")

        x_train = prepare_features(train)
        x_test = prepare_features(test)

        y_train = train["churn"]
        y_test = test["churn"]

        baseline_probs = recency_baseline(train, test)

        model = create_model()

        # The imputer and scaler learn from training rows only.
        model.fit(x_train, y_train)

        model_probs = model.predict_proba(x_test)[:, 1]

        model_predictions = {
            "Recency baseline": baseline_probs,
            "Logistic regression": model_probs,
        }

        for name, probabilities in model_predictions.items():
            scores = evaluate_predictions(y_test, probabilities)

            metrics.append({
                "cutoff": cutoff.date(),
                "model": name,
                "training_rows": len(train),
                "test_customers": len(test),
                "actual_churn_rate": y_test.mean(),
                **scores,
            })

            reliability_tables.append(
                reliability_data(
                    y_test,
                    probabilities,
                    name,
                    cutoff,
                )
            )

            print(f"\n{name}")
            print(f"  PR-AUC:     {scores['pr_auc']:.4f}")
            print(f"  ROC-AUC:    {scores['roc_auc']:.4f}")
            print(f"  Brier:      {scores['brier_score']:.4f}")
            print(f"  Mean risk:  {scores['mean_prediction']:.2%}")

        fold_predictions = test[[
            "customer_id",
            "cutoff",
            "horizon_end",
            "recency_days",
            "frequency_90d",
            "frequency_180d",
            "spend_90d",
            "net_spend_90d",
            "tenure_days",
            "avg_order_value",
            "return_rate",
            "is_wholesale",
            "is_repeat",
            "is_uk",
            "country",
            "churn",
        ]].copy()

        fold_predictions["baseline_probability"] = baseline_probs
        fold_predictions["churn_probability"] = model_probs

        predictions.append(fold_predictions)

        model_coefficients = model.named_steps["model"].coef_[0]

        for feature, coefficient in zip(FEATURES, model_coefficients):
            coefficients.append({
                "cutoff": cutoff.date(),
                "feature": feature,
                "coefficient": coefficient,
            })

    metrics_df = pd.DataFrame(metrics)
    predictions_df = pd.concat(predictions, ignore_index=True)

    reliability_df = pd.concat(
        reliability_tables,
        ignore_index=True,
    )

    coefficients_df = pd.DataFrame(coefficients)

    metrics_df.to_csv(
        REPORT_DIR / "model_metrics.csv",
        index=False,
    )

    reliability_df.to_csv(
        REPORT_DIR / "reliability.csv",
        index=False,
    )

    coefficients_df.to_csv(
        REPORT_DIR / "model_coefficients.csv",
        index=False,
    )

    predictions_df.to_parquet(
        RESULTS_DIR / "predictions.parquet",
        index=False,
    )

    final_test = predictions_df[
        predictions_df["cutoff"] == CUTOFFS[-1]
    ].copy()

    assert final_test["customer_id"].is_unique

    final_test.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )

    plot_reliability(reliability_df)

    print("\n--- AVERAGE OUT-OF-TIME PERFORMANCE ---")

    average_metrics = (
        metrics_df.groupby("model")[
            ["pr_auc", "roc_auc", "brier_score"]
        ]
        .mean()
        .round(4)
    )

    print(average_metrics.to_string())

    print("\n--- FINAL TEST PERFORMANCE ---")

    final_metrics = metrics_df[
        metrics_df["cutoff"] == CUTOFFS[-1].date()
    ]

    print(final_metrics.round(4).to_string(index=False))

    print("\n--- FINAL MODEL COEFFICIENTS ---")

    final_coefficients = coefficients_df[
        coefficients_df["cutoff"] == CUTOFFS[-1].date()
    ].copy()

    final_coefficients["magnitude"] = (
        final_coefficients["coefficient"].abs()
    )

    final_coefficients = final_coefficients.sort_values(
        "magnitude",
        ascending=False,
    )

    print(
        final_coefficients[["feature", "coefficient"]]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- OUTPUT VALIDATION ---")

    print(f"Evaluation windows: {metrics_df['cutoff'].nunique()}")
    print(f"Total out-of-time predictions: {len(predictions_df):,}")
    print(f"Final test predictions: {len(final_test):,}")

    print("\nSaved metrics, predictions and reliability chart.")


if __name__ == "__main__":
    train_and_evaluate()