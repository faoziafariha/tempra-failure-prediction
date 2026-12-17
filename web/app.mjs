import {predict} from './inference.mjs';
const $ = id => document.getElementById(id);
const percent = v => `${(v * 100).toFixed(1)}%`;
const eventNames = {1:'SUBMIT',2:'QUEUE',3:'ENABLE',4:'SCHEDULE',5:'EVICT',10:'UPDATE_PENDING',11:'UPDATE_RUNNING'};
let bundle, cases, selected, result;

function svgChart(resources) {
  const width = 700, height = 180, left = 32, right = 12, top = 12, bottom = 26;
  const plotWidth = width-left-right, plotHeight = height-top-bottom;
  const ceiling = Math.max(.8, Math.ceil(Math.max(...resources.flat()) * 5) / 5);
  const floor = Math.min(0, Math.floor(Math.min(...resources.flat()) * 5) / 5);
  const x = t => left + t / (resources.length - 1) * plotWidth;
  const y = v => top + (ceiling - v) / (ceiling - floor) * plotHeight;
  let lines = '';
  for (let i = 0; i <= 4; i++) {
    const value = floor+(ceiling-floor)*i/4, yy = y(value);
    lines += `<line x1="${left}" x2="${width-right}" y1="${yy}" y2="${yy}" stroke="#e8ece3" stroke-dasharray="3 4"/><text x="0" y="${yy+3}" fill="#87917f" font-size="9">${value.toFixed(1)}</text>`;
  }
  [0, 7, 15, 23, 31].forEach(t => { lines += `<text x="${x(t)}" y="${height-5}" fill="#87917f" font-size="9" text-anchor="middle">t${t+1}</text>`; });
  const paths = [0,1].map((c) => {
    const points = resources.map((row,t) => `${x(t)},${y(row[c])}`).join(' ');
    const color = c === 0 ? '#699f46' : '#a28bc3';
    return `<polygon points="${left},${y(floor)} ${points} ${width-right},${y(floor)}" fill="${color}" fill-opacity=".055"/><polyline fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" points="${points}"/>`;
  }).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" aria-hidden="true">${lines}${paths}</svg>`;
}

function show(sample, custom=false) {
  const prediction = predict(bundle, sample);
  selected = sample; result = prediction;
  $('task-title').textContent = custom ? 'Custom window' : sample.id;
  $('probability').textContent = percent(prediction.probability);
  const high = prediction.probability >= .7;
  $('risk-fill').style.width = percent(prediction.probability);
  $('risk-fill').style.background = high ? '#ce783d' : '#82b94b';
  $('classification').textContent = prediction.predicted_failure ? 'Failure' : 'No failure';
  $('classification').style.color = prediction.predicted_failure ? '#a65d32' : '#244d36';
  $('outcome').textContent = custom ? 'Unknown / not supplied' : sample.label ? 'Failure' : 'No failure';
  $('recommendation').textContent = prediction.policy.recommendation;
  $('resource-chart').innerHTML = svgChart(sample.resources);
  $('resource-chart').setAttribute('aria-label', `CPU and memory over ${bundle.steps} observed steps for ${custom ? 'custom window' : sample.id}`);
  const max = Math.max(...prediction.attention);
  $('attention-chart').replaceChildren(...prediction.attention.map((weight,t) => {
    const bar = document.createElement('span');
    bar.style.height = `${Math.max(2, weight/max*100)}%`;
    bar.title = `Step ${t+1}: ${weight.toFixed(4)}`;
    return bar;
  }));
  const events = sample.events.map((token,t) => ({token,t})).filter(e=>e.token);
  $('event-count').textContent = events.length;
  $('events').replaceChildren(...events.map(({token,t}) => {
    const row = document.createElement('div'); row.className='event';
    const time = document.createElement('time'); time.textContent=`t${String(t+1).padStart(2,'0')}`;
    const dot = document.createElement('i');
    const name = document.createElement('span'); name.textContent=eventNames[token];
    row.append(time,dot,name); return row;
  }));
  if (!events.length) $('events').textContent = 'No new events in this window.';
  document.querySelectorAll('.task-item').forEach(button => {
    const active = !custom && button.dataset.task === sample.id;
    button.classList.toggle('active', active); button.setAttribute('aria-pressed', String(active));
  });
}

function renderTasks() {
  const filter = $('risk-filter').value;
  const filtered = cases.filter(sample => filter === 'all' || (filter === 'low' && sample.probability < .3) ||
    (filter === 'medium' && sample.probability >= .3 && sample.probability < .7) ||
    (filter === 'high' && sample.probability >= .7));
  $('task-count').textContent=filtered.length;
  $('task-list').replaceChildren(...filtered.map(sample => {
    const button = document.createElement('button'); button.className='task-item';button.dataset.task=sample.id;
    button.type='button';button.setAttribute('aria-pressed', String(selected?.id===sample.id));
    const text = document.createElement('span');text.textContent=sample.id;
    const caption = document.createElement('small');caption.textContent='32-step resource window';text.append(caption);
    const score = document.createElement('span');score.className=`task-score${sample.probability>=.7?' high':''}`;
    score.textContent=percent(sample.probability);button.append(text,score);
    button.addEventListener('click',()=>{ $('input-error').textContent='';show(sample); });
    if (selected?.id===sample.id) button.classList.add('active');
    return button;
  }));
  if (!filtered.length) $('task-list').textContent='No tasks in this band.';
}

$('risk-filter').addEventListener('change',renderTasks);
$('download').addEventListener('click',()=>{
  if (!result) return;
  const blob = new Blob([JSON.stringify({...result, task_id:selected.id || 'custom',
    note:'Synthetic-trained prototype. Recommendations only; no actions executed.'},null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob), anchor=document.createElement('a');anchor.href=url;
  anchor.download=`tempra-${selected.id || 'custom'}.json`;anchor.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
$('fill-example').addEventListener('click',()=>{
  $('custom-json').value=JSON.stringify({resources:selected.resources,events:selected.events},null,2);
});
$('run-custom').addEventListener('click',()=>{
  try {
    const sample=JSON.parse($('custom-json').value);show(sample,true);$('input-error').textContent='';
  } catch(error) { $('input-error').textContent=error.message; }
});

try {
  const responses=await Promise.all(['model.json','cases.json'].map(path=>fetch(new URL(path,import.meta.url))));
  if(responses.some(r=>!r.ok)) throw new Error('The model files could not be loaded. Please refresh.');
  [bundle,cases]=await Promise.all(responses.map(r=>r.json()));
  // Compute every displayed score from the weights, never from fixture expectations.
  cases=cases.map(sample=>({...sample,probability:predict(bundle,sample).probability}));
  // Start with an elevated-risk example so both temporal streams can be explored.
  selected=cases.find(s=>s.probability>=.7&&s.probability<.9)||cases[0];
  renderTasks();show(selected);
  $('binary-threshold').textContent=`Decision threshold ${(bundle.threshold*100).toFixed(0)}%`;
  document.querySelector('.binary-cutoff').style.left=percent(bundle.threshold);
  $('load-status').textContent='';
  ['download','run-custom','fill-example'].forEach(id=>$(id).disabled=false);
} catch(error) {
  $('load-status').textContent=`Demo unavailable: ${error.message} The source and measured report are available below.`;
}
