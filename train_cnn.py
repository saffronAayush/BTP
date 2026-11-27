"""Train and evaluate the CNN with the existing patient split and preprocessing."""
import copy
import csv
import json

from pipeline import (ROOT, OUT, CHANNELS, SEED, TRAIN, VALIDATION, EVALUATION,
                      load_record, normalize, missing_mask, interpolate, score)
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from cnn_model import SeizureCNN, predict_cnn


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    preprocessing = joblib.load(OUT / 'feature_classifier.joblib')
    parts = [load_record(record) for record in TRAIN]
    windows = np.concatenate([p[0] for p in parts])
    labels = np.concatenate([p[1] for p in parts])
    rng = np.random.default_rng(SEED)
    positive = np.flatnonzero(labels)
    negative = rng.choice(np.flatnonzero(labels == 0), min(10 * len(positive), int((labels == 0).sum())), replace=False)
    selected = np.sort(np.r_[positive, negative])
    x = torch.from_numpy(np.ascontiguousarray(normalize(windows[selected], preprocessing)))
    y = torch.from_numpy(labels[selected].astype(np.float32))
    validation_parts = [load_record(record) for record in VALIDATION]
    validation_x = normalize(np.concatenate([p[0] for p in validation_parts]), preprocessing)
    validation_y = np.concatenate([p[1] for p in validation_parts])
    network = SeizureCNN(len(CHANNELS))
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(len(negative) / len(positive)))
    history = []
    best_f1 = -1
    best_epoch = 0
    best_weights = None
    for epoch in range(1, 41):
        network.train()
        order = torch.randperm(len(x))
        total_loss = 0.0
        for indices in order.split(64):
            optimizer.zero_grad()
            loss = criterion(network(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        validation_p = predict_cnn(network, validation_x)
        validation_f1 = float(f1_score(validation_y, validation_p >= .5, zero_division=0))
        history.append(dict(epoch=epoch, training_loss=total_loss / len(x), validation_f1=validation_f1))
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_epoch = epoch
            best_weights = copy.deepcopy(network.state_dict())
        print(f'Epoch {epoch:02d}/40 loss={total_loss / len(x):.4f} validation F1={validation_f1:.3f}', flush=True)
    network.load_state_dict(best_weights)
    checkpoint = dict(state_dict=best_weights, channels=CHANNELS, mean=preprocessing['mean'].tolist(),
                      scale=preprocessing['scale'].tolist(), seed=SEED, selected_epoch=best_epoch,
                      selection='Highest clean validation F1 at fixed probability threshold 0.5; earliest tie',
                      training=TRAIN, validation=VALIDATION, evaluation=EVALUATION)
    torch.save(checkpoint, OUT / 'seizure_classifier.pt')
    (OUT / 'cnn_training_history.json').write_text(json.dumps(history, indent=2))
    results = json.loads((OUT / 'results.json').read_text())
    results.update(detector='CNN', prediction_suffix='_cnn', selected_epoch=best_epoch,
                   validation_selection=checkpoint['selection'], records=[])
    for record in VALIDATION + EVALUATION:
        print(f'CNN evaluating full recording {record}...', flush=True)
        windows, labels, intervals = load_record(record)
        normalized = normalize(windows, preprocessing)
        clean = predict_cnn(network, normalized)
        predictions = dict(labels=labels, clean=clean)
        scenarios = [dict(condition='clean', dropout=0, mse=None, mae=None, **score(labels, clean, intervals))]
        for level in [.1, .2, .3, .5]:
            mask = missing_mask(normalized.shape, level)
            zeroed = normalized.copy()
            zeroed[mask] = 0
            filled = interpolate(normalized, mask)
            for condition, values in [('zero_filled', zeroed), ('interpolated', filled)]:
                p = predict_cnn(network, values)
                predictions[f'{condition}_{int(level * 100)}'] = p
                error = values[mask] - normalized[mask]
                scenarios.append(dict(condition=condition, dropout=level, mse=float(np.mean(error ** 2)),
                                      mae=float(np.mean(np.abs(error))), **score(labels, p, intervals)))
        np.savez_compressed(OUT / f'{record}_cnn_predictions.npz', **predictions)
        results['records'].append(dict(record=record, split='validation' if record in VALIDATION else 'held_out_patient',
                                      seconds=len(labels), intervals=intervals, scenarios=scenarios))
    (OUT / 'cnn_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    rows = [dict(record=r['record'], split=r['split'], **s) for r in results['records'] for s in r['scenarios']]
    with (OUT / 'cnn_metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'CNN weights and continuous-recording results saved. Selected epoch {best_epoch}.', flush=True)


if __name__ == '__main__':
    main()
