import json
import os
import sys
from typing import Dict, Any

import numpy as np
import matplotlib.image as mpimg

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras import models
from tensorflow.keras.datasets import mnist


def load_and_preprocess_mnist():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    # Normalize to [0,1]
    x_test = x_test.astype("float32") / 255.0
    # Add channel dimension
    x_test = np.expand_dims(x_test, axis=-1)  # (N, 28, 28, 1)
    return x_test, y_test


def evaluate_saved_model(model_path: str, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = models.load_model(model_path)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    return {"test_loss": float(test_loss), "test_accuracy": float(test_acc)}


def verify_figures(fig_dir: str) -> Dict[str, Any]:
    required = [
        "sample_grid.png",
        "training_curves.png",
        "confusion_matrix.png",
        "misclassified_gallery.png",
    ]
    results = {}
    for fname in required:
        fpath = os.path.join(fig_dir, fname)
        status = {"exists": False, "non_empty": False, "readable": False, "shape": None}
        if os.path.exists(fpath):
            status["exists"] = True
            try:
                if os.path.getsize(fpath) > 0:
                    status["non_empty"] = True
                # Try reading image
                img = mpimg.imread(fpath)
                status["readable"] = True
                # Image shape (H, W, C?) or (H, W)
                try:
                    status["shape"] = list(img.shape)
                except Exception:
                    status["shape"] = None
            except Exception as e:
                status["error"] = str(e)
        results[fname] = status
    return results


def read_final_metrics(metrics_path: str) -> Dict[str, Any]:
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    root_models = os.path.join("models")
    root_reports = os.path.join("reports")
    figures_dir = os.path.join(root_reports, "figures")

    model_path = os.path.join(root_models, "mnist_cnn_best.keras")
    metrics_path = os.path.join(root_reports, "final_metrics.json")

    # Load data
    x_test, y_test = load_and_preprocess_mnist()

    # Evaluate saved model
    eval_res = evaluate_saved_model(model_path, x_test, y_test)

    # Verify figures
    fig_res = verify_figures(figures_dir)

    # Read existing final metrics (if present)
    existing_metrics = {}
    try:
        existing_metrics = read_final_metrics(metrics_path)
    except FileNotFoundError:
        existing_metrics = {}

    # Compare reported vs evaluated accuracy if both available
    comparison = {}
    if "test_accuracy" in existing_metrics:
        reported = float(existing_metrics["test_accuracy"])
        evaluated = float(eval_res["test_accuracy"])
        comparison = {
            "reported_test_accuracy": reported,
            "evaluated_test_accuracy": evaluated,
            "abs_diff": abs(reported - evaluated),
            "within_tolerance_1e-3": abs(reported - evaluated) <= 1e-3,
        }

    # Compose summary
    summary = {
        "model_evaluation": eval_res,
        "figures_check": fig_res,
        "metrics_comparison": comparison,
        "acceptance": {
            "test_accuracy_ge_0_98": eval_res["test_accuracy"] >= 0.98,
        },
    }

    # Persist sanity results
    out_path = os.path.join(root_reports, "sanity_check_results.json")
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    except Exception as e:
        print(f"Failed to write sanity results: {e}", file=sys.stderr)

    # Print a concise human-readable summary
    print("Sanity Check Summary")
    print("====================")
    print(f"- Model file: {model_path}")
    print(f"- Evaluated test accuracy: {summary['model_evaluation']['test_accuracy']:.4f}")
    if comparison:
        print(f"- Reported test accuracy (reports/final_metrics.json): {comparison['reported_test_accuracy']:.4f}")
        print(f"- Accuracy diff: {comparison['abs_diff']:.6f} (within 1e-3? {comparison['within_tolerance_1e-3']})")
    print(f"- Acceptance (>= 0.98): {summary['acceptance']['test_accuracy_ge_0_98']}")
    print("- Figures:")
    for k, v in fig_res.items():
        print(f"  * {k}: exists={v['exists']}, non_empty={v['non_empty']}, readable={v['readable']}, shape={v['shape']}")

    # Exit code: 0 if all checks passed; 1 otherwise
    all_figs_ok = all(v["exists"] and v["non_empty"] and v["readable"] for v in fig_res.values())
    if summary["acceptance"]["test_accuracy_ge_0_98"] and all_figs_ok:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
