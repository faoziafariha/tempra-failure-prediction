import json
import numpy as np
import pytest
import torch
from failbudget.data import fit_scaler, load_jsonl, split
from fixture_data import synthetic, write_jsonl
from failbudget.model import SequenceModel, CausalBlock
from failbudget.policy import recommend
from failbudget.cli import infer, load_model, main


def test_model_backward_and_attention():
    torch.manual_seed(1)
    model = SequenceModel()
    logits, weights = model(torch.randn(4, 32, 2), torch.zeros(4, 32, dtype=torch.long))
    assert logits.shape == (4,) and weights.shape == (4, 32)
    torch.testing.assert_close(weights.sum(1), torch.ones(4))
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1., 0., 1.])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_convolution_is_causal():
    block = CausalBlock(2, 4, 2).eval()
    a = torch.randn(1, 2, 32)
    b = a.clone()
    b[:, :, 16:] += 100
    torch.testing.assert_close(block(a)[:, :, :16], block(b)[:, :, :16])


@pytest.mark.parametrize('p,band', [(0,0),(.3,1),(.5,2),(.7,3),(.9,4),(1,4)])
def test_policy_boundaries(p, band):
    result = recommend(p)
    assert result['risk_band'] == band
    assert result['executed'] is False


@pytest.mark.parametrize('p', [-1, 2, float('nan'), float('inf')])
def test_policy_invalid_probability(p):
    with pytest.raises(ValueError):
        recommend(p)


def test_policy_invalid_thresholds():
    with pytest.raises(ValueError):
        recommend(.5, (.5, .4, .7, .9))


def test_split_group_and_time_isolation():
    data = synthetic()
    # A group spanning a boundary must be dropped.
    data['groups'][540] = data['groups'][0]
    parts = split(data)
    assert all(0 not in p and 540 not in p for p in parts)
    for a, b in zip(parts, parts[1:]):
        assert data['cutoffs'][a].max() < data['cutoffs'][b].min()
        assert not set(data['groups'][a]) & set(data['groups'][b])


def test_training_scaler_not_test_statistics():
    data = synthetic()
    train, _, test = split(data)
    mean, std = fit_scaler(data['resources'][train])
    data['resources'][test] += 1000
    new_mean, new_std = fit_scaler(data['resources'][train])
    np.testing.assert_array_equal(mean, new_mean)
    np.testing.assert_array_equal(std, new_std)


def prepared_rows():
    data = synthetic(n=60)
    return [dict(group=str(i), cutoff=i*100, horizon=10, observed_until=i*100+10,
                 resources=data['resources'][i].tolist(), events=data['events'][i].tolist(),
                 label=int(data['labels'][i])) for i in range(60)]


@pytest.mark.parametrize('kind', ['terminal', 'fractional', 'censored', 'nonfinite'])
def test_bad_prepared_windows_rejected(tmp_path, kind):
    rows = prepared_rows()
    if kind == 'terminal': rows[0]['events'][4] = 6  # FAIL token
    if kind == 'fractional': rows[0]['events'][4] = 4.5
    if kind == 'censored': rows[0]['observed_until'] = 5
    if kind == 'nonfinite': rows[0]['observed_until'] = float('nan')
    path = tmp_path / 'windows.jsonl'
    path.write_text('\n'.join(map(json.dumps, rows)))
    with pytest.raises(ValueError): load_jsonl(path)


def test_horizon_purge():
    data = synthetic()
    data['horizon'] = 10
    train, validation, test = split(data)
    assert data['cutoffs'][train].max() + 10 < data['cutoffs'][validation].min()
    assert data['cutoffs'][validation].max() + 10 < data['cutoffs'][test].min()


def test_cli_train_reload_predict(tmp_path, monkeypatch):
    write_jsonl(tmp_path / 'fixture.jsonl', synthetic())
    monkeypatch.setattr('sys.argv', ['failbudget', 'train', '--data', str(tmp_path / 'fixture.jsonl'), '--epochs', '1', '--output', str(tmp_path)])
    main()
    report = json.loads((tmp_path / 'metrics.json').read_text())
    assert report['dataset'] == 'prepared-jsonl'
    assert sum(map(sum, report['sequence']['confusion_matrix'])) == report['partitions']['test']
    model, checkpoint = load_model(tmp_path / 'model.pt')
    data = synthetic()
    output = infer(model, checkpoint, data['resources'][0], data['events'][0])
    assert 0 <= output['probability'] <= 1
    assert output['policy']['executed'] is False
    assert abs(sum(output['attention']) - 1) < 1e-5
