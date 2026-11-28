# CardioSense AI

AI-Based System for Early Detection of Heart Attack Risk Using ECG Data (Web-Based Application)

Final Year Project, Department of Software Engineering, Mehran University of Engineering & Technology, Jamshoro.

**Team**
- Parkash (22SW054)
- Muhammad Ali (22SW133)
- Ghulam Murtaza (22SW012)

**Supervisor:** Sir Salahuddin Saddar

This is a university project. It is not approved for clinical use and should not be used to make medical decisions.

## About the project

We trained a CNN-LSTM model to classify ECG heartbeats into five types and report a risk level for each one. The model sits behind a Flask API and the interface is built in React.

The five classes are N (normal), S (supraventricular ectopic), V (ventricular ectopic), F (fusion) and Q (unknown or unreadable). N maps to Low Risk, S and F to Moderate, and V to High Risk, since ventricular beats are the most serious of the five.

There are two ways to give the system an ECG. You can paste 187 signal values, which the model classifies directly. Or you can upload an ECG image, in which case the system first checks the picture really contains an ECG trace, then extracts the waveform using OpenCV and matches it against a reference beat.

## Results

We tested on 21,892 heartbeats that the model had not seen during training.

- Accuracy: 98.08%
- Macro precision: 87.92%
- Macro recall: 92.65%
- Macro F1: 89.87%

Per class:

| Class | Precision | Recall | F1 | Test samples |
|---|---|---|---|---|
| N | 0.991 | 0.990 | 0.991 | 18,118 |
| S | 0.779 | 0.826 | 0.802 | 556 |
| V | 0.974 | 0.931 | 0.952 | 1,448 |
| F | 0.659 | 0.907 | 0.764 | 162 |
| Q | 0.993 | 0.978 | 0.986 | 1,608 |

The macro score is well below the accuracy, and that comes down to class imbalance. The training set has 72,471 normal beats but only 641 fusion beats. Accuracy mostly reflects how well the model does on normal beats, so we report the macro scores alongside it to show how the rarer classes actually perform. Fusion is clearly the weakest class.

You can regenerate all of these numbers by running `python evaluate_model.py` from the backend folder.

## Dataset

We used the pre-processed MIT-BIH Arrhythmia Database from Kaggle:
https://www.kaggle.com/datasets/shayanfazeli/heartbeat

The CSV files are not in this repository because they are larger than GitHub's 100 MB limit. Download them and put `mitbih_train.csv` and `mitbih_test.csv` in a `dataset` folder at the project root.

## Running it

You need Python 3.11 and Node.js.

Backend:

    python -m venv venv
    venv\Scripts\activate
    pip install flask flask-cors tensorflow opencv-python scipy pandas numpy
    cd backend
    python app.py

Frontend, in a second terminal:

    cd frontend/cardiosense
    npm install
    npm start

The backend runs on port 5000 and the frontend on port 3000.

## API endpoints

- `GET /health` — check the server and model are up
- `POST /predict` — classify a 187-value signal
- `POST /process-image` — validate and classify an ECG image
- `GET /metrics` — evaluation results

## What it does not do

A few things worth being clear about:

Image upload does not run the CNN on the picture itself. It measures features from the extracted trace and matches those to a reference beat, and the network classifies that. Because of this, the confidence shown in image mode is not meaningful — the signal being classified is one the model was trained on.

Fusion beats are under-represented in the data, so the model struggles with that class.

The system works one heartbeat at a time. It does not look at rhythm over a longer recording and it does not diagnose heart attack directly.

## References

1. Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. IEEE ICHI, 443–444.
2. Goldberger, A., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. Circulation, 101(23), e215–e220.
3. Kiranyaz, S., Ince, T., & Gabbouj, M. (2016). Real-time patient-specific ECG classification by 1-D convolutional neural networks. IEEE TBME, 63(3), 664–675.
4. Yildirim, O. (2018). A novel wavelet sequence based on deep bidirectional LSTM network model for ECG signal classification. Computers in Biology and Medicine, 96, 189–202.
