import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, '..', 'models', 'cnn_lstm_model.h5')
DATASET_DIR = os.path.join(HERE, '..', 'dataset')
TEST_PATH = os.path.join(DATASET_DIR, 'mitbih_test.csv')
TRAIN_PATH = os.path.join(DATASET_DIR, 'mitbih_train.csv')
OUT_PATH = os.path.join(HERE, 'metrics.json')

CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
CLASS_FULL = ['Normal', 'Supraventricular ectopic', 'Ventricular ectopic',
              'Fusion', 'Unknown / unclassifiable']
N_CLASSES = 5


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_scores(cm):
    n = cm.shape[0]
    precision = np.zeros(n)
    recall = np.zeros(n)
    f1 = np.zeros(n)
    support = cm.sum(axis=1)
    for c in range(n):
        tp = cm[c, c]
        predicted_c = cm[:, c].sum()
        actual_c = cm[c, :].sum()
        precision[c] = tp / predicted_c if predicted_c else 0.0
        recall[c] = tp / actual_c if actual_c else 0.0
        if precision[c] + recall[c] > 0:
            f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c])
    return precision, recall, f1, support


def load_test_data():
    if os.path.exists(TEST_PATH):
        df = pd.read_csv(TEST_PATH, header=None)
        print(f"Test set: mitbih_test.csv  ({len(df)} heartbeats)")
        return df, True

    print("WARNING: mitbih_test.csv not found in the dataset folder.")
    print("         Falling back to the last 20% of mitbih_train.csv.")
    print("         If the model was trained on the whole training file,")
    print("         these rows were already seen and the scores will be")
    print("         optimistic. Say so in your report, or download the")
    print("         test file from the same Kaggle dataset.")
    df = pd.read_csv(TRAIN_PATH, header=None)
    cut = int(len(df) * 0.8)
    df = df.iloc[cut:].reset_index(drop=True)
    print(f"Evaluation rows: {len(df)} (held-out slice of train)")
    return df, False


def main():
    print("=" * 62)
    print("CardioSense AI - model evaluation")
    print("=" * 62)

    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    df, is_real_test = load_test_data()

    X = df.iloc[:, :187].values.astype(np.float32).reshape(-1, 187, 1)
    y_true = df.iloc[:, -1].values.astype(int)

    print("Predicting...")
    probs = model.predict(X, batch_size=512, verbose=1)
    y_pred = np.argmax(probs, axis=1)

    cm = confusion_matrix(y_true, y_pred, N_CLASSES)
    precision, recall, f1, support = per_class_scores(cm)
    accuracy = float(np.mean(y_true == y_pred))

    print()
    print("-" * 62)
    print(f"Accuracy         {accuracy * 100:.2f}%   ({int((y_true == y_pred).sum())} of {len(y_true)} correct)")
    print(f"Macro precision  {precision.mean() * 100:.2f}%")
    print(f"Macro recall     {recall.mean() * 100:.2f}%")
    print(f"Macro F1         {f1.mean() * 100:.2f}%")
    print("-" * 62)

    print()
    print("Confusion matrix   (rows = true class, columns = predicted)")
    print("        " + "".join(f"{c:>9s}" for c in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:<5s} " + "".join(f"{cm[i, j]:>9d}" for j in range(N_CLASSES)))

    print()
    print("Per-class report")
    print(f"  {'Class':<8s}{'Precision':>11s}{'Recall':>10s}{'F1':>10s}{'Support':>10s}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:<8s}{precision[i]:>11.3f}{recall[i]:>10.3f}{f1[i]:>10.3f}{support[i]:>10d}")

    print()
    print("Note: macro scores average all five classes equally, so the rare")
    print("      classes (F especially) pull them well below the accuracy.")

    results = {
        "evaluated": True,
        "test_source": "mitbih_test.csv" if is_real_test else "held-out 20% of mitbih_train.csv",
        "is_true_holdout": bool(is_real_test),
        "n_samples": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(precision.mean()), 4),
        "macro_recall": round(float(recall.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "confusion_matrix": cm.tolist(),
        "class_names": CLASS_NAMES,
        "class_full_names": CLASS_FULL,
        "per_class": [
            {
                "class": CLASS_NAMES[i],
                "full_name": CLASS_FULL[i],
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i in range(N_CLASSES)
        ],
    }

    with open(OUT_PATH, 'w') as fh:
        json.dump(results, fh, indent=2)

    print()
    print(f"Saved to {OUT_PATH}")


if __name__ == '__main__':
    main()