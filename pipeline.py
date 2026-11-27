"""Small, reproducible multi-channel EEG baseline. Run with python pipeline.py."""
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))

import joblib
import mne
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

FS = 256
SEED = 42
CHANNELS = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
            'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
            'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2', 'FZ-CZ', 'CZ-PZ']
FEATURES = ['log_std', 'log_rms', 'log_range', 'log_line_length',
            'delta_power', 'theta_power', 'alpha_power', 'beta_power']
TRAIN = ['chb01_03', 'chb01_04']
VALIDATION = ['chb01_15']
EVALUATION = ['chb03_01', 'chb03_02']
OUT = ROOT / 'outputs'


def seizure_intervals(record):
    patient = record.split('_')[0]
    text = (ROOT / 'data' / patient / f'{patient}-summary.txt').read_text()
    block = text.split(f'File Name: {record}.edf', 1)[1].split('File Name:', 1)[0]
    starts = re.findall(r'Seizure(?: \d+)? Start Time: (\d+) seconds', block)
    ends = re.findall(r'Seizure(?: \d+)? End Time: (\d+) seconds', block)
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def load_record(record):
    path = ROOT / 'data' / record.split('_')[0] / f'{record}.edf'
    raw = mne.io.read_raw_edf(path, preload=False, verbose='ERROR')
    if raw.info['sfreq'] != FS:
        raise ValueError(f'{record} must have a {FS} Hz sampling rate')
    # EDF includes repeated T8-P8 derivations. Choose its first occurrence.
    selected = [next(i for i, name in enumerate(raw.ch_names)
                     if name == ch or name.startswith(ch + '-')) for ch in CHANNELS]
    signal = raw.get_data(picks=selected).astype(np.float32) * 1e6
    raw.close()
    filtered = sosfilt(butter(4, 40, fs=FS, output='sos'), signal, axis=-1).astype(np.float32)
    seconds = filtered.shape[1] // FS
    windows = filtered[:, :seconds * FS].reshape(len(CHANNELS), seconds, FS).transpose(1, 0, 2)
    labels = np.zeros(seconds, dtype=np.uint8)
    intervals = seizure_intervals(record)
    for start, end in intervals:
        labels[start:end] = 1
    return windows, labels, intervals


def normalize(windows, model):
    return (windows - model['mean'][None, :, None]) / model['scale'][None, :, None]


def extract_features(windows):
    """Eight readable features per channel, yielding 144 columns."""
    std = windows.std(axis=-1)
    rms = np.sqrt(np.mean(windows ** 2, axis=-1))
    amplitude = np.ptp(windows, axis=-1)
    line_length = np.mean(np.abs(np.diff(windows, axis=-1)), axis=-1)
    taper = np.hanning(FS)
    power = np.abs(np.fft.rfft(windows * taper, axis=-1)) ** 2
    frequencies = np.fft.rfftfreq(FS, 1 / FS)
    total = power[..., (frequencies >= 0.5) & (frequencies < 40)].sum(axis=-1) + 1e-12
    bands = [power[..., (frequencies >= lo) & (frequencies < hi)].sum(axis=-1) / total
             for lo, hi in [(0.5, 4), (4, 8), (8, 13), (13, 30)]]
    values = [np.log1p(std), np.log1p(rms), np.log1p(amplitude), np.log1p(line_length), *bands]
    return np.stack(values, axis=-1).reshape(len(windows), -1).astype(np.float32)


def missing_mask(shape, fraction, seed=SEED):
    """One short contiguous gap per channel and second; preserve endpoints."""
    mask = np.zeros(shape, dtype=bool)
    count = int(round(shape[-1] * fraction))
    if count == 0:
        return mask
    rng = np.random.default_rng(seed)
    starts = rng.integers(1, shape[-1] - count, size=shape[:2])
    time = np.arange(shape[-1])
    return (time >= starts[..., None]) & (time < starts[..., None] + count)


def interpolate(windows, mask):
    filled = windows.copy()
    time = np.arange(windows.shape[-1])
    for window, channel in np.argwhere(mask.any(axis=-1)):
        missing = mask[window, channel]
        filled[window, channel, missing] = np.interp(time[missing], time[~missing],
                                                   windows[window, channel, ~missing])
    return filled


def decisions(probabilities):
    positive = probabilities >= 0.5
    votes = np.convolve(positive.astype(int), np.ones(5, dtype=int), mode='full')[:len(positive)]
    alert = votes >= 3
    alert[:4] = False
    return votes, alert


def alert_episodes(alert):
    padded = np.r_[False, alert, False].astype(int)
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    return list(zip(starts, ends))


def score(labels, probabilities, intervals):
    votes, alert = decisions(probabilities)
    decision_times = np.arange(len(labels)) + 1
    latencies = []
    for start, end in intervals:
        hits = decision_times[alert & (decision_times >= start) & (decision_times < end)]
        if len(hits):
            latencies.append(float(hits[0] - start))
    false_alarms = 0
    for first, last in alert_episodes(alert):
        times = decision_times[first:last]
        overlaps = any(np.any((times >= start) & (times < end)) for start, end in intervals)
        false_alarms += int(not overlaps)
    background_hours = (len(labels) - sum(b - a for a, b in intervals)) / 3600
    return dict(accuracy=float(accuracy_score(labels, probabilities >= .5)),
                f1=float(f1_score(labels, probabilities >= .5, zero_division=0)),
                roc_auc=float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else None,
                confusion_matrix=confusion_matrix(labels, probabilities >= .5, labels=[0, 1]).tolist(),
                events=len(intervals), detected_events=len(latencies), false_alarms=false_alarms,
                background_hours=background_hours, latencies_seconds=latencies,
                event_sensitivity=len(latencies) / len(intervals) if intervals else None,
                false_alarms_per_hour=false_alarms / background_hours if background_hours else None,
                mean_latency_seconds=float(np.mean(latencies)) if latencies else None)


def main():
    OUT.mkdir(exist_ok=True)
    print('Loading training recordings...', flush=True)
    train_parts = [load_record(record) for record in TRAIN]
    all_windows = np.concatenate([part[0] for part in train_parts])
    all_labels = np.concatenate([part[1] for part in train_parts])
    model = dict(mean=all_windows.mean(axis=(0, 2)), scale=all_windows.std(axis=(0, 2)) + 1e-6,
                 channels=CHANNELS, features=FEATURES, sampling_rate=FS,
                 train_records=TRAIN, validation_records=VALIDATION, evaluation_records=EVALUATION)
    positive = np.flatnonzero(all_labels)
    rng = np.random.default_rng(SEED)
    negative = rng.choice(np.flatnonzero(all_labels == 0), min(10 * len(positive), int((all_labels == 0).sum())), replace=False)
    selected = np.sort(np.r_[positive, negative])
    classifier = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=2,
                                        class_weight='balanced', random_state=SEED, n_jobs=1)
    classifier.fit(extract_features(normalize(all_windows[selected], model)), all_labels[selected])
    model['classifier'] = classifier
    joblib.dump(model, OUT / 'feature_classifier.joblib')
    print(f'Trained on {len(positive)} seizure and {len(negative)} normal windows.', flush=True)
    results = dict(seed=SEED, channels=CHANNELS, features=FEATURES, training=TRAIN,
                   validation=VALIDATION, evaluation=EVALUATION,
                   training_seizure_windows=len(positive), training_normal_windows=len(negative),
                   normalization='Training recordings only, per-channel mean and standard deviation',
                   dropout='Contiguous short gap in every channel in every 1-second window; endpoints retained',
                   voting='3 of last 5 binary predictions at probability >= 0.5; first decision at 5 seconds',
                   latency='Decision time at end of 1-second buffered window minus annotated onset', records=[])
    for record in VALIDATION + EVALUATION:
        print(f'Evaluating full continuous recording {record}...', flush=True)
        windows, labels, intervals = load_record(record)
        normalized = normalize(windows, model)
        cache = dict(labels=labels)
        scenarios = []
        clean_probabilities = classifier.predict_proba(extract_features(normalized))[:, 1]
        cache['clean'] = clean_probabilities
        scenarios.append(dict(condition='clean', dropout=0, mse=None, mae=None,
                              **score(labels, clean_probabilities, intervals)))
        for level in [.1, .2, .3, .5]:
            mask = missing_mask(normalized.shape, level)
            zeroed = normalized.copy()
            zeroed[mask] = 0
            filled = interpolate(normalized, mask)
            for condition, values in [('zero_filled', zeroed), ('interpolated', filled)]:
                probabilities = classifier.predict_proba(extract_features(values))[:, 1]
                cache[f'{condition}_{int(level * 100)}'] = probabilities
                error = values[mask] - normalized[mask]
                scenarios.append(dict(condition=condition, dropout=level,
                                      mse=float(np.mean(error ** 2)), mae=float(np.mean(np.abs(error))),
                                      **score(labels, probabilities, intervals)))
        np.savez_compressed(OUT / f'{record}_predictions.npz', **cache)
        results['records'].append(dict(record=record, split='validation' if record in VALIDATION else 'held_out_patient',
                                      seconds=len(labels), intervals=intervals, scenarios=scenarios))
        (OUT / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    import csv
    with (OUT / 'metrics.csv').open('w', newline='') as handle:
        rows = [dict(record=r['record'], split=r['split'], **s) for r in results['records'] for s in r['scenarios']]
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Model, predictions and measured metrics saved in outputs/.', flush=True)


if __name__ == '__main__':
    main()
