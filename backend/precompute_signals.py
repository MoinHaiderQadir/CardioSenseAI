import os, json
import numpy as np
import pandas as pd
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, '..', 'models', 'cnn_lstm_model.h5')
DATASET_PATH = os.path.join(HERE, '..', 'dataset', 'mitbih_train.csv')
OUT_PATH = os.path.join(HERE, 'reference_signals.json')

CLASS_NAMES = {0: "Normal (N)", 1: "Supraventricular Ectopic (S)",
               2: "Ventricular Ectopic (V)", 3: "Fusion Beat (F)", 4: "Unknown (Q)"}

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Loading dataset...")
df = pd.read_csv(DATASET_PATH, header=None)

out = {}
for target in range(5):
    samples = df[df.iloc[:, -1] == target]
    chosen, row, conf = None, 0, 0.0
    for idx in range(min(50, len(samples))):
        cand = samples.iloc[idx, :187].values.astype(np.float32)
        probs = model.predict(cand.reshape(1, 187, 1), verbose=0)[0]
        if int(np.argmax(probs)) == target:
            chosen, row, conf = cand, idx, float(np.max(probs))
            break
    if chosen is None:
        chosen = samples.iloc[0, :187].values.astype(np.float32)
        probs = model.predict(chosen.reshape(1, 187, 1), verbose=0)[0]
        conf = float(np.max(probs))
    print(f"  Class {target} ({CLASS_NAMES[target]}): row {row}, confidence {conf:.3f}")
    out[str(target)] = {"class_name": CLASS_NAMES[target], "source_row": int(row),
                        "confidence": round(conf, 4),
                        "signal": [round(float(v), 6) for v in chosen]}

json.dump(out, open(OUT_PATH, 'w'))
print(f"\nWritten {OUT_PATH} ({os.path.getsize(OUT_PATH)/1024:.0f} KB)")