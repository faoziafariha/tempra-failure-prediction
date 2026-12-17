// Dependency-free forward pass for the exact PyTorch checkpoint in model.json.
const sigmoid = x => 1 / (1 + Math.exp(-x));
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const linear = (x, weights, bias) => weights.map((row, i) => dot(row, x) + bias[i]);
const allowed = new Set([0, 1, 2, 3, 4, 5, 10, 11]);

export function validateInput(sample, steps) {
  if (!Array.isArray(sample.resources) || sample.resources.length !== steps ||
      !sample.resources.every(row => Array.isArray(row) && row.length === 2 && row.every(Number.isFinite))) {
    throw new Error(`Resources must contain ${steps} rows of two finite numbers: CPU and memory.`);
  }
  if (!Array.isArray(sample.events) || sample.events.length !== steps ||
      !sample.events.every(e => Number.isInteger(e) && allowed.has(e))) {
    throw new Error(`Events must contain ${steps} allowed integer tokens (0, 1, 2, 3, 4, 5, 10, 11).`);
  }
}

export function recommend(p) {
  if (!Number.isFinite(p) || p < 0 || p > 1) throw new Error('Invalid probability');
  const risk_band = [.3, .5, .7, .9].filter(t => p >= t).length;
  return {risk_band, recommendation: ['Routine monitoring', 'Increase monitoring',
    'Consider saving task state', 'Review workload migration',
    'Investigate node; review isolation'][risk_band], executed: false};
}

function convolutionBlock(sequence, w, prefix, dilation) {
  const kernel = w[`${prefix}.conv.weight`], bias = w[`${prefix}.conv.bias`];
  return sequence.map((input, t) => kernel.map((channels, out) => {
    let sum = bias[out];
    for (let c = 0; c < channels.length; c++) {
      for (let k = 0; k < 3; k++) {
        const source = t - 2 * dilation + k * dilation;
        if (source >= 0) sum += sequence[source][c] * channels[c][k];
      }
    }
    if (w[`${prefix}.skip.weight`]) {
      sum += w[`${prefix}.skip.bias`][out];
      input.forEach((v, c) => { sum += v * w[`${prefix}.skip.weight`][out][c][0]; });
    } else sum += input[out];
    return Math.max(0, sum);
  }));
}

export function predict(bundle, sample) {
  validateInput(sample, bundle.steps);
  const w = bundle.weights, hidden = w['head.weight'][0].length;
  let usage = sample.resources.map(row => row.map((v, c) => (v - bundle.mean[c]) / bundle.std[c]));
  [1, 2, 4].forEach((d, i) => { usage = convolutionBlock(usage, w, `tcn.${i}`, d); });
  let state = Array(hidden).fill(0);
  const encodedEvents = sample.events.map(token => {
    const x = linear(w['embedding.weight'][token], w['gru.weight_ih_l0'], w['gru.bias_ih_l0']);
    const h = linear(state, w['gru.weight_hh_l0'], w['gru.bias_hh_l0']);
    state = state.map((previous, i) => {
      const reset = sigmoid(x[i] + h[i]);
      const update = sigmoid(x[hidden + i] + h[hidden + i]);
      const candidate = Math.tanh(x[2 * hidden + i] + reset * h[2 * hidden + i]);
      return (1 - update) * candidate + update * previous;
    });
    return state;
  });
  const fused = usage.map((row, t) => linear([...row, ...encodedEvents[t]],
    w['fusion.weight'], w['fusion.bias']).map(Math.tanh));
  const scores = fused.map(row => linear(row, w['attention.weight'], w['attention.bias'])[0]);
  const max = Math.max(...scores), exp = scores.map(s => Math.exp(s - max));
  const denominator = exp.reduce((a, b) => a + b, 0), attention = exp.map(v => v / denominator);
  const pooled = Array.from({length: hidden}, (_, c) => fused.reduce((s, row, t) => s + row[c] * attention[t], 0));
  const probability = sigmoid(linear(pooled, w['head.weight'], w['head.bias'])[0]);
  return {probability, predicted_failure: probability >= bundle.threshold,
    classification_threshold: bundle.threshold, attention, policy: recommend(probability),
    training_source: bundle.source};
}
