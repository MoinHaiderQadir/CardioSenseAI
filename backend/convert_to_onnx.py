import os, sys, json, shutil, subprocess
import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
H5_PATH = os.path.join(HERE, '..', 'models', 'cnn_lstm_model.h5')
SAVED_DIR = os.path.join(HERE, '_saved_tmp')
ONNX_PATH = os.path.join(HERE, '..', 'models', 'model.onnx')
REF_PATH = os.path.join(HERE, 'reference_signals.json')

print("Loading Keras model...")
model = tf.keras.models.load_model(H5_PATH)

if os.path.exists(SAVED_DIR):
    shutil.rmtree(SAVED_DIR)
print("Exporting SavedModel...")
model.export(SAVED_DIR)

print("Converting to ONNX...")
result = subprocess.run(
    [sys.executable, '-m', 'tf2onnx.convert', '--saved-model', SAVED_DIR,
     '--output', ONNX_PATH, '--opset', '15'],
    capture_output=True, text=True)

if result.returncode != 0:
    print("\nCONVERSION FAILED:\n")
    print(result.stderr[-2000:])
else:
    shutil.rmtree(SAVED_DIR, ignore_errors=True)
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_PATH, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    refs = json.load(open(REF_PATH))
    print("\nChecking ONNX against Keras on the five reference signals:")
    all_match = True
    for cls in sorted(refs, key=int):
        sig = np.array(refs[cls]['signal'], dtype=np.float32).reshape(1, 187, 1)
        kp = model.predict(sig, verbose=0)[0]
        op = sess.run(None, {input_name: sig})[0][0]
        same = int(np.argmax(kp)) == int(np.argmax(op))
        all_match = all_match and same
        print(f"  Class {cls}: same prediction = {same}, max difference = {float(np.abs(kp-op).max()):.2e}")
    mb = os.path.getsize(ONNX_PATH) / (1024*1024)
    print()
    print(f"{'SUCCESS' if all_match else 'WARNING: predictions differ'} - model.onnx is {mb:.2f} MB, input name '{input_name}'")