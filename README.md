# EEG Signal Imputation and Seizure Detection

**Aayush Soni — S20230030362**  
**Ansh Mishra — S20230030367**  
**Group B27SSR02 · BTP Semester 7**

This project studies seizure detection in multi-channel EEG when short parts of the signal are missing. We used real EEG recordings, simulated gaps, reconstructed the missing samples, and compared a 1D CNN with Random Forest. We then combined consecutive predictions into alerts and displayed the results in a recorded-data dashboard.

The explanation below follows the order of the experiment and can be used to prepare the presentation.

## 1. We selected the CHB-MIT EEG dataset

EEG stands for electroencephalography. Electrodes on the scalp record electrical activity over time. A bipolar EEG channel measures the voltage difference between two electrode locations. Multiple channels provide different views of the recorded activity.

We used the CHB-MIT Scalp EEG Database, which contains recordings from children with epilepsy. The recordings include seizure periods and periods without annotated seizures. The signals are stored in European Data Format, or EDF. Separate patient summary files provide expert seizure start and end times. [Official CHB-MIT dataset](https://physionet.org/content/chbmit/1.0.0/)

For the current experiment, we selected five one-hour recordings from two patients.

| Property | Current experiment |
| --- | --- |
| Patients | chb01 and chb03 |
| Recordings | Five EDF files |
| Total duration | Approximately five hours |
| Sampling rate | 256 samples per second per channel |
| Selected EEG channels | 18 |
| Annotation source | Original patient summary files |

For example, recording chb03_01 contains an annotated seizure from 362 to 414 seconds after the recording begins. These timestamps allow us to assign seizure labels to the corresponding signal windows.

The selected source recordings contain 23 signal entries, including repeated derivations. Our implementation uses 18 selected longitudinal bipolar channels consistently across the recordings. All current model inputs and experimental results use this 18-channel configuration.

**Presentation explanation**

> We used real CHB-MIT scalp EEG recordings and expert seizure annotations. We selected a small five-hour subset and used 18 consistent channels for both classifiers.

## 2. We separated training, validation and evaluation recordings

We assigned different recordings to different stages of the experiment.

| Purpose | Recording | Annotated seizure interval | Seizure duration |
| --- | --- | --- | --- |
| Training | chb01_03 | 2996–3036 seconds | 40 seconds |
| Training | chb01_04 | 1467–1494 seconds | 27 seconds |
| Validation | chb01_15 | 1732–1772 seconds | 40 seconds |
| Held-out evaluation | chb03_01 | 362–414 seconds | 52 seconds |
| Held-out evaluation | chb03_02 | 731–796 seconds | 65 seconds |

Training teaches the models to distinguish seizure and non-seizure activity. Validation selects the CNN checkpoint during learning. Held-out evaluation measures the final models on a different patient.

All training examples come from patient chb01. Patient chb03 contributes no training windows, normalization statistics or CNN checkpoint-selection measurements. This separation helps assess whether the learned patterns transfer to another patient.

The experiment performs one patient holdout. Full leave-one-patient-out cross-validation would repeat the experiment across multiple held-out patients and aggregate the results.

**Presentation explanation**

> We trained on patient chb01 and evaluated on patient chb03. This gives a more demanding assessment of patient generalization than mixing related windows across the data split.

## 3. We filtered and normalized the EEG

First, we selected the 18 channels and expressed their amplitudes in microvolts.

We applied a fourth-order causal Butterworth low-pass filter with a cutoff of 40 Hz. It suppresses faster fluctuations and follows the selected preprocessing recipe. Causal filtering uses current and earlier samples. The filter starts with a fresh state at each recording boundary.

Next, we normalized every channel by subtracting its training mean and dividing by its training standard deviation. We calculated those statistics from the two complete training recordings and reused them for validation and held-out evaluation.

Normalization makes channel scales more consistent. Using training-derived statistics prevents held-out recordings from determining the preprocessing parameters. The same preprocessing is used by both classifiers.

**Presentation explanation**

> We applied a 40 Hz low-pass filter and normalized each channel using statistics calculated from the training recordings.

## 4. We divided recordings into one-second windows

Each channel provides 256 samples every second. We divided the recordings into non-overlapping one-second windows, giving each input the shape **18 channels × 256 samples**.

We labeled a window as seizure when its second falls inside an expert seizure interval. Seconds outside the intervals receive the non-seizure label. A non-seizure label describes an unannotated-seizure period in these epilepsy recordings.

The two complete held-out recordings contain 7,200 windows, consisting of 117 seizure windows and 7,083 non-seizure windows.

One-second windows give the models short, consistent inputs and allow predictions at one-second intervals. This choice also limits the amount of temporal context available to each individual prediction.

**Presentation explanation**

> We converted the continuous recordings into one-second windows. Each window contains 18 channels and receives a label from the expert seizure timestamps.

## 5. We simulated missing EEG samples

To study reconstruction, we deliberately hid samples from the real EEG. Keeping the original values available gives us ground truth against which to measure the reconstructed values.

Each channel receives one contiguous gap inside each one-second window. Both window endpoints remain observed. Gap positions are generated reproducibly using a fixed seed.

| Nominal missingness | Hidden samples per channel per window |
| --- | --- |
| 10% | 26 |
| 20% | 51 |
| 30% | 77 |
| 50% | 128 |

The counts are rounded because each window contains 256 samples. This simulation represents short gaps with observed temporal endpoints. Longer electrode outages require additional reconstruction methods and evaluation.

**Presentation explanation**

> We artificially hid short segments in real EEG at four missingness levels. The original samples remained available for measuring reconstruction error.

## 6. We reconstructed the missing values

The current experiment uses per-channel linear interpolation. It estimates the hidden values along a straight line between the observed samples surrounding a gap.

For example, values of `2, missing, missing, 8` become `2, 4, 6, 8` after interpolation.

We compared three signal conditions.

| Condition | Meaning |
| --- | --- |
| Clean | Original filtered and normalized EEG |
| Zero filled | Hidden normalized samples replaced with zero |
| Interpolated | Hidden samples estimated using observed temporal endpoints |

A zero-filled normalized sample corresponds to the training channel mean. Interpolation uses observations within the buffered second, including samples later in that second. A classification decision therefore becomes available after that second has been collected.

For each evaluated recording, we studied nine conditions, comprising clean data and the two filling methods at four missingness levels.

### Reconstruction measurements

We measured mean squared error, or MSE, and mean absolute error, or MAE, only on the artificially hidden samples. Both use training-normalized signal units. MSE penalizes large errors more strongly because it squares each error.

The following MSE values are the arithmetic mean of the two held-out recordings' missing-sample MSE values.

| Missingness | Zero-filling MSE | Interpolation MSE |
| --- | --- | --- |
| 10% | 1.722581 | 0.453433 |
| 20% | 1.716919 | 0.847183 |
| 30% | 1.713363 | 1.232919 |
| 50% | 1.710712 | 1.769068 |

Interpolation reduces MSE at the three smaller missingness levels. At 50%, interpolation produces higher MSE than zero filling. The result shows why the effectiveness of a reconstruction method needs to be measured at different gap sizes.

**Presentation explanation**

> We used interpolation as an understandable reconstruction baseline and compared it with zero filling. Its effectiveness varied with the amount of missing data.

## 7. We prepared the training examples

Seizure seconds are much less common than non-seizure seconds. A classifier trained without considering this imbalance can favor the majority class.

Both models used the same selected examples.

| Training class | Windows used |
| --- | --- |
| Seizure | 67 |
| Non-seizure | 670 |
| Total | 737 |

We retained every seizure window from the training recordings and randomly sampled non-seizure windows at approximately a 10-to-1 ratio. A fixed seed of 42 makes this selection reproducible.

Random Forest uses balanced class weights. CNN uses a positive-class loss weight of 10. These settings increase the influence of seizure examples during learning.

Both models were trained using clean windows. The missing-data conditions were evaluated afterward to measure robustness. Evaluation retains every second of the selected recordings, including their long non-seizure periods.

**Presentation explanation**

> We handled class imbalance using non-seizure subsampling and class weighting. Both models learned from the same training windows, and evaluation used complete recordings.

## 8. We trained the Random Forest detector

For Random Forest, we explicitly calculated eight features from each channel, giving **18 × 8 = 144 features per window**.

| Feature | Information captured |
| --- | --- |
| Log standard deviation | Signal variation |
| Log RMS amplitude | Overall amplitude magnitude |
| Log peak-to-peak range | Maximum-to-minimum amplitude difference |
| Log mean absolute successive difference | Average sample-to-sample change |
| Relative delta power | Power from 0.5 Hz to below 4 Hz |
| Relative theta power | Power from 4 Hz to below 8 Hz |
| Relative alpha power | Power from 8 Hz to below 13 Hz |
| Relative beta power | Power from 13 Hz to below 30 Hz |

The first four features use log(1 + value) to compress their scale. Frequency features use a Hann-tapered FFT. Each band is divided by total power from 0.5 Hz to below 40 Hz. A one-second window gives 1 Hz frequency resolution.

A Random Forest combines multiple decision trees to classify these feature vectors. We used 200 trees, a maximum depth of 12, at least two samples per leaf, balanced class weights and random seed 42.

**Presentation explanation**

> Random Forest uses 144 calculated features that describe waveform amplitude, signal changes and frequency content. Multiple decision trees combine their predictions into a seizure score.

## 9. We trained the 1D CNN detector

The CNN receives the normalized waveform directly. Its convolution filters move along time and combine information from the input EEG channels.

| Stage | Output per window | Purpose |
| --- | --- | --- |
| Input | 18 × 256 | One second of multi-channel EEG |
| Conv1D, kernel size 7 | 16 × 256 | Learn short waveform patterns |
| ReLU and max pooling | 16 × 64 | Add nonlinear behavior and reduce temporal size |
| Conv1D, kernel size 5 | 32 × 64 | Learn additional temporal patterns |
| ReLU and max pooling | 32 × 16 | Reduce temporal size further |
| Adaptive average pooling | 32 × 4 | Summarize the learned patterns |
| Flatten and dropout | 128 values | Form and regularize the feature representation |
| Dense layer and sigmoid | One score | Produce a seizure probability score |

The 16 and 32 convolution outputs are learned feature maps. Dropout randomly removes some values during training, with probability 0.2, to reduce dependence on individual learned features.

### Training settings

| Setting | Value |
| --- | --- |
| Epochs | 40 |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Weighted binary cross entropy with logits |
| Positive-class weight | 10 |
| Random seed | 42 |
| Selected checkpoint | Epoch 34 |

An epoch is one pass through the selected training examples. After each epoch, we measured clean F1 on the validation recording. We saved the checkpoint with the highest validation F1, choosing the earliest epoch in a tie. Epoch 34 achieved validation F1 of approximately 0.4773.

The held-out patient's measurements were calculated after checkpoint selection. The probability threshold remained fixed at 0.5.

**Presentation explanation**

> The CNN learns features directly from the EEG waveform. We selected its checkpoint using a separate validation recording and evaluated the selected model on the held-out patient.

## 10. We combined consecutive predictions into alerts

Each model produces a seizure score for every second. A score of at least 0.5 makes that window positive.

We then examine the latest five binary predictions. An alert requires at least three positive windows. For example, `positive, negative, positive, positive, negative` produces an alert.

The first alert decision is available after five seconds of recording. Voting can reduce isolated positive decisions, but it can also delay or suppress seizure detection. Consecutive alert decisions form a single alert episode, and voting state starts fresh at each recording boundary.

**Presentation explanation**

> We used a three-out-of-five voting rule to combine consecutive decisions before raising an alert.

## 11. We evaluated detection on complete held-out recordings

We measured both individual window classification and voted event detection.

| Metric | What it measures |
| --- | --- |
| Accuracy | Fraction of correctly classified windows |
| F1 | Balance between precision and recall for seizure windows |
| ROC-AUC | Ability to rank seizure windows above non-seizure windows across thresholds |
| Event detection | Whether an alert decision occurs during an annotated seizure |
| False alerts per hour | Incorrect alert episodes divided by non-seizure recording hours |
| Detection latency | Time from annotated seizure onset to the first alert decision during that event |

Window metrics use individual predictions at threshold 0.5. Event metrics use the three-out-of-five alerts. Mean latency includes detected events only, and decision time is the end of the buffered second.

An alert episode is counted as false when none of its decision times overlap an annotated seizure. The two held-out recordings contain 1.9675 hours of non-seizure background. An alert already active when a seizure starts can receive zero latency under this overlap-based definition.

### Clean held-out results

These values aggregate the two complete recordings from patient chb03. Window predictions are pooled, while alert counts and latency retain the recording boundaries.

| Metric | Random Forest | CNN |
| --- | --- | --- |
| Window accuracy | 96.61% | 85.57% |
| Window F1 | 0.3807 | 0.0813 |
| ROC-AUC | 0.9460 | 0.6531 |
| Seizure events detected | 2/2 | 2/2 |
| False alert episodes | 19 | 128 |
| False alert episodes per background hour | 9.66 | 65.06 |
| Mean event detection latency | 13.0 seconds | 14.5 seconds |

Random Forest achieved higher F1 and fewer false alerts. Both models produced alerts during the two annotated seizures. They also produced incorrect alerts outside the seizure intervals, which explains how event detection can be 2/2 while F1 remains low.

CNN training contained only 67 seizure seconds from one patient. The CNN's weak held-out performance is consistent with limited generalization. This experiment alone cannot determine every contributing cause.

**Presentation explanation**

> Both models detected the two annotated events, but Random Forest achieved stronger window-level performance and lower false-alert burden. The small held-out sample limits the conclusions we can draw.

## 12. We measured robustness under missing data

We repeated detection on the zero-filled and interpolated signals at each missingness level.

| Missingness | RF zero-filled F1 | RF interpolated F1 | CNN zero-filled F1 | CNN interpolated F1 |
| --- | --- | --- | --- | --- |
| Clean | 0.3807 | 0.3807 | 0.0813 | 0.0813 |
| 10% | 0.3611 | 0.3581 | 0.0841 | 0.0823 |
| 20% | 0.3444 | 0.3500 | 0.0839 | 0.0885 |
| 30% | 0.3167 | 0.3256 | 0.0890 | 0.0842 |
| 50% | 0.1538 | 0.2151 | 0.0900 | 0.0828 |

The paired clean entries refer to the same original predictions for each model. At 50% missingness, Random Forest detected one of the two events with zero filling and both events with interpolation.

These results show that waveform reconstruction error and classification performance capture different effects. At 50%, interpolation had a higher reconstruction MSE than zero filling while still producing a higher Random Forest F1.

**Presentation explanation**

> We evaluated the effect of missing samples on both models. Reconstruction quality and seizure detection need separate measurements because improving one does not guarantee improving the other.

## 13. We built a dashboard to inspect the experiment

The Streamlit dashboard displays recorded EEG and allows comparison of the model outputs. It includes waveform traces, reconstructed segments, seizure scores, the latest five decisions, alert episodes, expert annotations and complete-recording metrics.

Users can select the recording, classifier, missingness level and signal condition. The display uses grey reference waveforms, green interpolated segments, red/pink zero-filled segments and yellow annotation shading.

The dashboard replays existing recordings. Its annotation display supports comparison with expert labels, while model inference uses the prepared EEG. The selected recording's metrics cover its complete duration and may differ from the pooled results shown above.

**Presentation explanation**

> We created a dashboard to inspect the relationship between EEG waveforms, reconstructed gaps, model scores and voted alerts.

## 14. How E2GAN relates to this project

The supplied previous-phase project summary reported a best E2GAN imputation MSE of **0.4280** on the single-channel Bonn EEG dataset. That is a reported historical benchmark from a different experiment.

The current CHB-MIT reconstruction measurements come from linear interpolation and zero filling. Multi-channel E2GAN is a proposed extension. Its future evaluation would need its own trained model, predictions and reconstruction measurements on the CHB-MIT setup.

The Bonn figure should be labeled as a previous-phase reported result whenever it appears in the presentation. Its dataset, signal dimensionality and evaluation differ from the current experiment.

## 15. What the work establishes and what remains

We completed the sequence from real EDF signals and expert annotations through preprocessing, simulated gaps, reconstruction, CNN and Random Forest training, continuous-recording evaluation and dashboard visualization.

The experiment is limited to two patients, five selected seizure-containing recordings and two held-out seizure events. It uses 18 selected channels and short simulated gaps with observed endpoints. The CNN generalizes weakly in this setup, and the false-alert burden remains substantial.

Further work includes more training patients, additional seizure-free recordings, a consistent 23-channel configuration, learned reconstruction such as E2GAN, realistic long electrode failures and full leave-one-patient-out evaluation. Threshold selection and broader validation are also needed to study false-alert control.

## 16. A presentation sequence to follow

1. Introduce the missing-EEG and seizure-detection problem.
2. Explain the CHB-MIT dataset, selected channels and expert annotations.
3. Explain the patient split, preprocessing and one-second windows.
4. Describe simulated gaps and the measured reconstruction experiment.
5. Explain the Random Forest and CNN approaches.
6. Describe class imbalance, training and five-window voting.
7. Present the clean held-out model comparison.
8. Explain detection performance under missing data.
9. Show the dashboard and connect its outputs to the pipeline.
10. Close with the limitations, the historical E2GAN context where relevant, and further work.

A concise introduction for the presentation is given below.

> We used real multi-channel CHB-MIT EEG to study seizure detection when short segments are missing. We reconstructed simulated gaps using interpolation, compared a CNN with Random Forest, and evaluated their predictions on a separate patient. We also built a dashboard to inspect the waveforms and alerts. Random Forest performed better in this small experiment, while false-alert control and broader patient validation remain further work.
