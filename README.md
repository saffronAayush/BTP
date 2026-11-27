# EEG Signal Imputation and Seizure Detection

## Teacher evaluation guide

This guide gives the commands to obtain the project, download the real EEG recordings, reproduce training and evaluation, and open the dashboard.

**Project team**

- Aayush Soni — S20230030362
- Ansh Mishra — S20230030367
- Group B27SSR02 · BTP Semester 7

The project evaluates short-gap reconstruction and seizure detection on CHB-MIT EEG using 18 selected channels, linear interpolation, Random Forest and a 1D CNN. The dashboard replays recordings and displays reconstructed signals, model scores, votes, alerts and evaluation metrics. E2GAN is a proposed extension, and the current saved CHB-MIT measurements use interpolation and zero filling.

## 1. Prerequisites

The commands below are for **Windows PowerShell or Command Prompt**. The development environment used **64-bit Python 3.14** and CPU execution. Install Git and Python before starting, and make Python available in the terminal.

An internet connection is required to clone the repository, install packages and download the EEG files. The five EEG recordings total approximately **212 MB, or 202 MiB**. Python packages require additional disk space. A GPU is unnecessary for this workflow.

Open a terminal in the parent folder where you want to place the project. Check the installed tools.

```powershell
git --version
python --version
```

The second command should identify the Python installation you intend to use. Python 3.14 matches the development environment.

## 2. Download the project from GitHub

```powershell
git clone https://github.com/saffronAayush/BTP.git
cd BTP
```

For an existing clone, open its project folder and continue with the next step.

## 3. Create a separate Python environment

```powershell
python -m venv .venv
```

Every remaining command explicitly uses the Python executable inside `.venv`. This avoids requiring environment activation or changes to PowerShell execution policy.

Confirm that this environment is available.

```powershell
.\.venv\Scripts\python.exe --version
```

## 4. Install the required packages

Run these commands from the `BTP` folder.

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Wait for installation to finish before continuing. The requirements include the EEG reader, numerical processing libraries, scikit-learn, PyTorch, Streamlit and Plotly.

## 5. Download the EEG dataset

```powershell
.\.venv\Scripts\python.exe download_data.py
```

This downloads the selected original recordings from the public CHB-MIT dataset on PhysioNet. The raw EDF files are excluded from GitHub, so this step is required on a new machine. Existing nonempty files are reused on later runs.

Expected dataset files are shown below.

```text
data/
├── chb01/
│   ├── chb01-summary.txt
│   ├── chb01_03.edf
│   ├── chb01_04.edf
│   └── chb01_15.edf
├── chb03/
│   ├── chb03-summary.txt
│   ├── chb03_01.edf
│   └── chb03_02.edf
└── manifest.json
```

The summaries contain the expert seizure timestamps. The manifest records the source URLs, downloaded file sizes and local fingerprints. A successful run ends with `Real EEG download complete.`

| Purpose | Recordings |
| --- | --- |
| Training | chb01_03 and chb01_04 |
| Validation | chb01_15 |
| Held-out patient evaluation | chb03_01 and chb03_02 |

Dataset source — [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/).

## 6. Train and evaluate Random Forest

```powershell
.\.venv\Scripts\python.exe pipeline.py
```

This command reads the EDF files, selects the channels, filters and normalizes the signals, and trains Random Forest using the selected training windows. It then evaluates full recordings under the clean, zero-filled and interpolated conditions.

The command regenerates these outputs.

- `outputs/feature_classifier.joblib`
- `outputs/results.json`
- `outputs/metrics.csv`
- Random Forest prediction archives ending in `_predictions.npz`

Wait for `Model, predictions and measured metrics saved in outputs/.` before continuing.

## 7. Train and evaluate CNN

```powershell
.\.venv\Scripts\python.exe train_cnn.py
```

Run this after the Random Forest pipeline because CNN training reuses its saved preprocessing statistics and evaluation configuration.

The CNN trains for 40 epochs. The checkpoint with the highest clean validation F1 is selected, and the selected model is evaluated on the full recordings and missing-data conditions. This regenerates these outputs.

- `outputs/seizure_classifier.pt`
- `outputs/cnn_training_history.json`
- `outputs/cnn_results.json`
- `outputs/cnn_metrics.csv`
- CNN prediction archives ending in `_cnn_predictions.npz`

The original experiment selected epoch 34. Rerunning with different hardware or library behavior may produce small numerical differences. Wait for the final CNN weights-and-results message before opening the dashboard.

The training commands replace existing model and result artifacts in `outputs/`. The repository includes an original set of artifacts, while the sequence above reproduces the experiment from the downloaded recordings.

## 8. Open the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Keep this terminal open. Enter the following address in a web browser.

**http://localhost:8501**

The configuration uses headless mode, so open the address manually if a browser tab does not appear. The first recording load can take several seconds while the application loads signals and runs inference.

## 9. Inspect the demonstration

1. Select recording `chb03_01`.
2. Select `Random Forest` or `CNN` under Detection model.
3. Choose the `Clean` signal condition.
4. Click `Jump near seizure`, then `Play`.
5. Observe the EEG traces, model score, five-window vote and alert status. This recording's expert seizure interval is 362–414 seconds.
6. Pause playback and choose `Interpolated` with 20% missing samples to inspect reconstructed segments.
7. Compare with `Zero filled` and switch between the two detectors.
8. Inspect the Measured results, Alert log and Method tabs.

The Measured results tab covers the complete selected recording. Its values may differ from the pooled two-recording results below. The interface performs recorded-data replay and uses expert annotations for comparison.

To stop the server, press **Ctrl+C** in its terminal.

## 10. All commands in order

The following sequence assumes Git and Python are already installed and that the project has not yet been cloned into the current parent folder. Run one line at a time and allow each command to finish. The final server command stays active until stopped.

```powershell
git clone https://github.com/saffronAayush/BTP.git
cd BTP
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe pipeline.py
.\.venv\Scripts\python.exe train_cnn.py
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Then visit **http://localhost:8501**.

## 11. Open the dashboard again later

From the existing project folder, run the following command.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

The downloaded recordings and saved models are reused. Retraining is only needed when reproducing the experiment or changing the models or their preprocessing.

## 12. Original measured results

These results aggregate the two complete clean held-out recordings. Window metrics use individual predictions, and event metrics use the three-positive-windows-out-of-five voting rule.

| Metric | Random Forest | CNN |
| --- | --- | --- |
| Window accuracy | 96.61% | 85.57% |
| Window F1 | 0.3807 | 0.0813 |
| ROC-AUC | 0.9460 | 0.6531 |
| Seizure events detected | 2/2 | 2/2 |
| False alert episodes per background hour | 9.66 | 65.06 |
| Mean detection latency | 13.0 s | 14.5 s |

The experiment uses a small subset with two held-out seizure events. False-alert burden remains substantial, especially for CNN. Full patient-wise cross-validation, long electrode-failure reconstruction and broader validation remain further work.

## 13. Troubleshooting

### Python is unavailable or points to a different version

If the Windows Python launcher is installed, create the environment with the requested interpreter.

```powershell
py -3.14 -m venv .venv
```

Then continue with the `.venv` commands above. If the launcher reports that Python 3.14 is missing, install the 64-bit interpreter first.

### A required Python module is missing

Use the same project environment for installation and execution.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### A dataset download was interrupted

Rerun the downloader. Completed files are reused and incomplete transfers are downloaded again.

```powershell
.\.venv\Scripts\python.exe download_data.py
```

### CNN training reports a missing Random Forest artifact

Generate the shared preprocessing and Random Forest outputs first, then train CNN.

```powershell
.\.venv\Scripts\python.exe pipeline.py
.\.venv\Scripts\python.exe train_cnn.py
```

### Port 8501 is already in use

Stop the earlier server or use another port.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8502
```

Then visit **http://localhost:8502**.

### The dashboard still shows an older model after retraining

Stop the server with Ctrl+C and start it again. This clears its in-memory model and inference caches.
