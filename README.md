# EEG Signal Imputation and Seizure Detection

A local research prototype using real CHB-MIT EEG, linear interpolation, a small 1D CNN, a Random Forest comparison model, five-window voting, and a Streamlit replay dashboard.

## Install and launch

Install Python 3.11 or newer. From the project folder, install dependencies and download the selected recordings.

```powershell
python -m pip install -r requirements.txt
python download_data.py
```

Trained models, predictions and metrics are included in `outputs/`. The downloaded EDF recordings are excluded from Git. The downloader retrieves about 202 MB of EEG recordings and reuses existing files.

On Windows, double-click `run_dashboard.bat` and keep its terminal open. On other systems, run the following command from the project folder.

```powershell
python -m streamlit run dashboard.py
```

Visit http://localhost:8501 in your browser. Initial recording loading can take several seconds.

For a demonstration, select CNN or Random Forest, choose `chb03_01`, choose Clean, press Jump near seizure, and press Play. The expert seizure annotation spans 362–414 seconds. Switch to Interpolated with 20% missing samples to see reconstructed segments. Compare the models using the Detection model selector.

## Reproduce the results

On Windows, double-click `run_pipeline.bat`. It downloads any missing selected recordings, trains both models and evaluates full recordings. It can take a few minutes and replaces the saved models, predictions and metrics in `outputs/`.

Alternatively, from this folder in PowerShell, run these commands separately.

```powershell
python download_data.py
python pipeline.py
python train_cnn.py
```

The original development machine uses a local `vendor/` folder because its normal pip installation encountered temporary-directory permissions. The scripts automatically include that folder when present, and Git excludes it. The fallback `setup_dependencies.py` downloads compatible wheels directly from PyPI and reuses installed dependencies. Run it only if normal installation fails. The dataset downloader uses direct HTTPS connections to PhysioNet.

## Data and split

The source is [CHB-MIT on PhysioNet](https://physionet.org/content/chbmit/1.0.0/). The downloader places five EDF files and two original seizure summaries in `data/`. Download URLs, byte counts, and local SHA-256 fingerprints are recorded in `data/manifest.json`. The fingerprints document downloaded files and have not been compared to an upstream checksum manifest.

| Purpose | Recordings | Seizure intervals in seconds |
| --- | --- | --- |
| Training | chb01_03, chb01_04 | 2996–3036, 1467–1494 |
| Validation | chb01_15 | 1732–1772 |
| Held-out patient | chb03_01, chb03_02 | 362–414, 731–796 |

Both models use the same 67 seizure seconds and 670 randomly sampled normal seconds. Random Forest uses balanced class weights. CNN uses weighted binary cross entropy with a positive weight of 10. Evaluation includes every second of each complete recording. Probability and voting thresholds are fixed. CNN checkpoint selection uses the highest clean validation F1 among 40 epochs, choosing the earliest epoch in a tie. Patient chb03 contributes no training windows, normalization statistics or checkpoint selection measurements.

## Method

1. MNE reads EDF signals in volts, and the pipeline converts them to microvolts.
2. Select 18 shared longitudinal bipolar channels. The source files contain repeated derivations, so the first matching occurrence is selected consistently.
3. Apply a fourth-order causal Butterworth low-pass filter at 40 Hz. A new filter state begins at each recording boundary.
4. Fit per-channel mean and standard deviation on the complete training recordings. Apply those saved statistics to all subsequent windows.
5. Split signals into non-overlapping one-second windows of shape 18 × 256. Seizure labels come from the original summary intervals.
6. Simulate a contiguous gap per channel in every window. The rounded sample counts are 26, 51, 77 and 128 at the nominal 10%, 20%, 30% and 50% levels. Both window endpoints remain observed.
7. Compare normalized zero filling and linear temporal interpolation between the observed endpoints. Interpolation uses a buffered second, including samples later in that second.
8. Extract eight features per channel, giving 144 columns. Four describe waveform amplitude and changes, and four describe relative frequency-band power.
9. Train 200 Random Forest trees with depth limited to 12 and at least two samples per leaf. Use fixed seed 42 and one execution worker for host compatibility.
   The CNN learns directly from the same normalized waveforms through two Conv1D layers with 16 and 32 output channels, ReLU activations, max pooling, adaptive average pooling, dropout of 0.2 and a single dense output. Training uses Adam at learning rate 0.001, batches of 64 and 40 epochs. Validation chooses the saved checkpoint. Inference applies sigmoid to the output logit.
10. Threshold probability at 0.5, then require three positive predictions among five consecutive windows. Alert decisions start after five seconds. The probability is an uncalibrated model score.

The features are log(1 + standard deviation), log(1 + RMS), log(1 + peak-to-peak range), log(1 + mean absolute successive difference), and relative delta, theta, alpha and beta power. FFT uses a Hann window. Relative power divides band power by total power from 0.5 Hz to below 40 Hz. Frequency resolution is 1 Hz.

## Results and definitions

`outputs/results.json` and `outputs/metrics.csv` contain Random Forest measurements for all nine conditions. CNN measurements are in `outputs/cnn_results.json` and `outputs/cnn_metrics.csv`. The Random Forest model is `outputs/feature_classifier.joblib`, and CNN weights are `outputs/seizure_classifier.pt`. CNN epoch loss and validation F1 are saved in `outputs/cnn_training_history.json`. Load model files from a trusted source.

Window accuracy, F1, ROC-AUC and confusion matrices use the individual predictions. Event metrics use the voted alerts. An event is detected when an alert decision occurs within the expert interval. Decision availability is at the end of the one-second window. Mean latency includes detected events only. Each contiguous run of alert decisions forms one episode. An episode is counted as a false alarm if none of its decisions overlap an expert seizure interval. False alarms/hour divides by non-seizure recording hours. Voting state resets at each EDF boundary. An alert already active at seizure onset can produce zero latency under this overlap-based event definition.

Reconstruction MSE and MAE are calculated only over artificially hidden samples in training-normalized units. Lower reconstruction error does not guarantee better classification.

The following results aggregate the two complete clean held-out recordings.

| Metric | Random Forest | CNN |
| --- | --- | --- |
| Window F1 | 0.3807 | 0.0813 |
| ROC-AUC | 0.9460 | 0.6531 |
| Events detected | 2/2 | 2/2 |
| False alert episodes per background hour | 9.66 | 65.06 |
| Mean detection latency | 13.0 s | 14.5 s |

The CNN checkpoint is epoch 34, selected using clean validation F1. This small-data CNN has weak generalization to the held-out patient.

## Scope and limitations

This project implements interpolation, a 1D CNN and Random Forest. It uses 18 selected channels. E2GAN, full leave-one-patient-out cross-validation, whole-electrode reconstruction and broader clinical validation remain future work.

There are only two held-out seizure events, from selected seizure-containing recordings. A 2/2 detection result provides very limited evidence about generalization. One held-out recording has frequent false alerts. The simulation represents short gaps with observed endpoints. Training on clean data and evaluating damaged signals introduces a distribution change. The replay dashboard reads complete recorded EDF files and simulates playback. The interface is intended for a research demonstration.

## Files to understand first

| File | Purpose |
| --- | --- |
| `download_data.py` | Fetch official recordings and summaries |
| `pipeline.py` | Read, preprocess, reconstruct, train and evaluate |
| `cnn_model.py` | CNN layers, weight loading and waveform inference |
| `train_cnn.py` | CNN training, validation checkpoint selection and evaluation |
| `dashboard.py` | Replay the signals and display predictions |
| `requirements.txt` | Pinned Python dependencies |
| `outputs/` | Trained models, predictions and measured results |

Data attribution and licensing are provided on the [official dataset page](https://physionet.org/content/chbmit/1.0.0/). Relevant software documentation includes [MNE EDF loading](https://mne.tools/stable/generated/mne.io.read_raw_edf.html) and [scikit-learn Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
