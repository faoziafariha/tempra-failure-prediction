import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {predict, recommend} from './inference.mjs';
const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));
const bundle = read('./model.json'), cases = read('./cases.json');

test('JavaScript forward pass matches PyTorch on 100 independent-seed windows', () => {
  let maxError = 0;
  for (const sample of cases) {
    const result = predict(bundle, sample);
    maxError = Math.max(maxError, Math.abs(result.probability - sample.expected_probability));
    assert.ok(Math.abs(result.probability - sample.expected_probability) < 1e-5);
    result.attention.forEach((v, i) => assert.ok(Math.abs(v - sample.expected_attention[i]) < 1e-5));
    assert.ok(Math.abs(result.attention.reduce((a, b) => a + b, 0) - 1) < 1e-10);
    assert.equal(result.policy.executed, false);
  }
  console.log(`Maximum probability difference from PyTorch: ${maxError}`);
});
test('Reject invalid shapes, terminal event tokens, strings and nonfinite resources', () => {
  assert.throws(() => predict(bundle, {resources: [], events: []}));
  for (const invalid of [6, 7, 8, 9, 1.5, '4']) {
    const sample = structuredClone(cases[0]); sample.events[0] = invalid;
    assert.throws(() => predict(bundle, sample));
  }
  const sample = structuredClone(cases[0]); sample.resources[0][0] = Infinity;
  assert.throws(() => predict(bundle, sample));
});
test('Policy boundaries match the Python policy', () => {
  [0, .3, .5, .7, .9].forEach((p, band) => assert.equal(recommend(p).risk_band, band));
  assert.throws(() => recommend(NaN));
});
