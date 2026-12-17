"""Export the trained synthetic checkpoint and independent parity fixtures for the website."""
import json
from pathlib import Path
import numpy as np
import torch
from tempra.cli import load_model
from tempra.data import synthetic

root = Path(__file__).resolve().parents[1]
model, checkpoint = load_model(root / 'runs/demo/model.pt')
if checkpoint['source'] != 'synthetic':
    raise ValueError('Only explicitly synthetic checkpoints may be published by this script')
torch.set_num_threads(2)
bundle = {k: v for k, v in checkpoint.items() if k != 'state'}
bundle['weights'] = {k: v.tolist() for k, v in checkpoint['state'].items()}
bundle['format_version'] = 1
bundle['provenance'] = 'Synthetic training run: seed 42, 20 epochs. Not Google trace validation.'
(root / 'web/model.json').write_text(json.dumps(bundle, separators=(',', ':')), encoding='utf-8')
data = synthetic(n=100, steps=checkpoint['steps'], seed=17)
x = ((data['resources'] - np.asarray(checkpoint['mean'])) / np.asarray(checkpoint['std'])).astype(np.float32)
with torch.no_grad():
    logits, attention = model(torch.from_numpy(x), torch.from_numpy(data['events']))
cases = [dict(id=f'TASK-{i+1:03d}', resources=data['resources'][i].tolist(),
              events=data['events'][i].tolist(), label=int(data['labels'][i]),
              expected_probability=float(logits[i].sigmoid()), expected_attention=attention[i].tolist())
         for i in range(100)]
(root / 'web/cases.json').write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
report = json.loads((root / 'docs/demo-results.json').read_text(encoding='utf-8'))
(root / 'web/metrics.json').write_text(json.dumps(report, separators=(',', ':')), encoding='utf-8')
print('Exported synthetic weights, 100 held-out-seed fixtures, and measured metrics')
