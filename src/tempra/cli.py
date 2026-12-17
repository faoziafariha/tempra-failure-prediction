import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, TensorDataset

from .data import fit_scaler, load_jsonl, split, synthetic
from .model import TEMPRA
from .policy import recommend


def metrics(y, probabilities, threshold):
    pred = probabilities >= threshold
    return dict(accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
                roc_auc=float(roc_auc_score(y, probabilities)),
                average_precision=float(average_precision_score(y, probabilities)),
                brier=float(brier_score_loss(y, probabilities)),
                confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())


def choose_threshold(y, probabilities):
    candidates = np.linspace(.05, .95, 91)
    return float(max(candidates, key=lambda t: f1_score(y, probabilities >= t, zero_division=0)))


def baseline_features(x, e):
    return np.concatenate([x.mean(1), x.std(1), x[:, -1], x[:, -1] - x[:, 0],
                           (e == 11).mean(1)[:, None]], axis=1)


def train(args):
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = load_jsonl(args.data) if args.data else synthetic(seed=args.seed)
    train_idx, val_idx, test_idx = split(data)
    x, e, y = data['resources'], data['events'], data['labels']
    mean, std = fit_scaler(x[train_idx])
    resources = torch.from_numpy(((x - mean) / std).astype(np.float32))
    events = torch.from_numpy(e)
    labels = torch.from_numpy(y)
    model = TEMPRA()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    positive_weight = float((1 - y[train_idx]).sum() / y[train_idx].sum())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight))
    dataset = TensorDataset(resources[train_idx], events[train_idx], labels[train_idx])
    batches = DataLoader(dataset, batch_size=64, shuffle=True,
                         generator=torch.Generator().manual_seed(args.seed))
    best_loss, best_state, history = float('inf'), None, []
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for xb, eb, yb in batches:
            optimizer.zero_grad()
            logits, _ = model(xb, eb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(yb)
        model.eval()
        with torch.no_grad():
            logits, _ = model(resources[val_idx], events[val_idx])
            val_loss = loss_fn(logits, labels[val_idx]).item()
        history.append(dict(epoch=epoch + 1, train_loss=total / len(train_idx), validation_loss=val_loss))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = model(resources[val_idx], events[val_idx])[0].sigmoid().numpy()
        tp = model(resources[test_idx], events[test_idx])[0].sigmoid().numpy()
    threshold = choose_threshold(y[val_idx], vp)
    features = baseline_features(((x - mean) / std), e)
    baseline = LogisticRegression(max_iter=500, random_state=args.seed, class_weight='balanced')
    baseline.fit(features[train_idx], y[train_idx])
    bvp = baseline.predict_proba(features[val_idx])[:, 1]
    btp = baseline.predict_proba(features[test_idx])[:, 1]
    bt = choose_threshold(y[val_idx], bvp)
    report = dict(dataset=data['source'], seed=args.seed, epochs=args.epochs,
                  prediction_horizon=data.get('horizon', 'synthetic next-interval label; no physical time unit'),
                  partitions=dict(train=len(train_idx), validation=len(val_idx), test=len(test_idx),
                                  dropped=len(y)-sum(map(len, [train_idx, val_idx, test_idx]))),
                  failure_prevalence=float(y[test_idx].mean()), threshold=threshold,
                  tempra=metrics(y[test_idx], tp, threshold), baseline_threshold=bt,
                  logistic_regression=metrics(y[test_idx], btp, bt),
                  majority_accuracy=float(max(y[test_idx].mean(), 1-y[test_idx].mean())),
                  history=history, recovery_actions_executed=False,
                  caveat='Synthetic metrics do not validate Google trace performance or recovery effectiveness.')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_state, mean=mean.tolist(), std=std.tolist(),
                    threshold=threshold, steps=x.shape[1], source=data['source']), output / 'model.pt')
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as f:
        for i, p in zip(test_idx, tp):
            f.write(json.dumps(dict(group=str(data['groups'][i]), label=int(y[i]), probability=float(p),
                                    policy=recommend(float(p)))) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'history'}, indent=2))


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = TEMPRA()
    model.load_state_dict(checkpoint['state'])
    model.eval()
    return model, checkpoint


def infer(model, checkpoint, resources, events):
    x = np.asarray(resources, dtype=np.float32)
    e = np.asarray(events)
    from .data import ALLOWED_TOKENS
    if x.shape != (checkpoint['steps'], 2) or e.shape != (checkpoint['steps'],):
        raise ValueError('Input must match checkpoint window length and two resource channels')
    if not np.isfinite(x).all() or not np.isin(e, list(ALLOWED_TOKENS)).all():
        raise ValueError('Invalid resources or event tokens')
    normalized = ((x - np.asarray(checkpoint['mean'])) / np.asarray(checkpoint['std'])).astype(np.float32)
    with torch.no_grad():
        logits, attention = model(torch.from_numpy(normalized)[None], torch.from_numpy(e.astype(np.int64))[None])
    probability = float(logits.sigmoid()[0])
    return dict(probability=probability, predicted_failure=probability >= checkpoint['threshold'],
                classification_threshold=checkpoint['threshold'], policy=recommend(probability),
                attention=attention[0].tolist(), training_source=checkpoint['source'])


def main():
    parser = argparse.ArgumentParser(description='TEMPRA research prototype')
    sub = parser.add_subparsers(dest='command', required=True)
    training = sub.add_parser('train')
    training.add_argument('--data', help='Prepared JSONL; omit for explicitly synthetic demo')
    training.add_argument('--epochs', type=int, default=20)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--output', default='runs/demo')
    prediction = sub.add_parser('predict')
    prediction.add_argument('--checkpoint', default='runs/demo/model.pt')
    prediction.add_argument('--input', required=True, help='JSON with resources and events')
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
    else:
        sample = json.loads(Path(args.input).read_text(encoding='utf-8'))
        model, checkpoint = load_model(args.checkpoint)
        print(json.dumps(infer(model, checkpoint, sample['resources'], sample['events']), indent=2))


if __name__ == '__main__':
    main()
