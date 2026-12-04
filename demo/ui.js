const data = JSON.parse(document.getElementById('trained-forest').textContent);
const controls = document.getElementById('controls');
const threshold = document.getElementById('threshold');
const exact = document.getElementById('cutoff-value');
const error = document.getElementById('cutoff-error');
const presets = document.querySelectorAll('button[data-cutoff]');
const samples = Array.from(controls.elements.sample);
const scoreText = document.getElementById('score');
const decision = document.getElementById('decision');
const comparison = document.getElementById('comparison');
const outcome = document.getElementById('outcome');
const zone = document.getElementById('zone');
const cutoffMarker = document.getElementById('cutoff-marker');
const scoreMarker = document.getElementById('score-marker');
const vector = document.getElementById('feature-vector');
const vectorError = document.getElementById('vector-error');
const customDetails = document.getElementById('custom-input');
const scores = data.samples.map(sample => ForestFilter.predict(data.trees, sample.features));
const outcomes = [['True negative', 'False positive'], ['False negative', 'True positive']];
let customScore = null;

data.samples.forEach((sample, index) => {
  document.getElementById('sample-row-' + index).textContent = 'Row ' + sample.row;
});
document.getElementById('feature-order').textContent = data.features.join(', ');
const selectedCutoff = document.getElementById('selected-cutoff');
selectedCutoff.dataset.cutoff = data.selectedCutoff;
selectedCutoff.textContent = String(data.selectedCutoff);

function update() {
  const selection = Number(controls.elements.sample.value);
  const cutoff = threshold.valueAsNumber;
  const score = customScore ?? scores[selection];
  const flagged = score >= cutoff;
  const cutoffLabel = cutoff.toFixed(3);
  let scoreLabel = score.toFixed(3);
  if (scoreLabel === cutoffLabel && score !== cutoff) {
    scoreLabel = String(score);
  }

  exact.value = cutoffLabel;
  exact.removeAttribute('aria-invalid');
  exact.removeAttribute('aria-describedby');
  error.hidden = true;
  for (const preset of presets) {
    preset.setAttribute('aria-pressed', String(Number(preset.dataset.cutoff) === cutoff));
  }
  scoreText.textContent = scoreLabel;
  decision.textContent = flagged ? 'Flag as spam' : 'Allow through';
  decision.dataset.spam = String(flagged);
  comparison.textContent = scoreLabel + (flagged ? ' ≥ ' : ' < ') + cutoffLabel;
  outcome.textContent = customScore === null
    ? outcomes[data.samples[selection].label][Number(flagged)]
    : 'Custom input';
  zone.style.left = (cutoff * 100) + '%';
  cutoffMarker.style.left = zone.style.left;
  scoreMarker.style.left = (score * 100) + '%';
}

function applyExactCutoff() {
  const value = exact.value.trim().replace(',', '.');
  if (!/^(?:\d+(?:\.\d{0,3})?|\.\d{1,3})$/.test(value) || Number(value) > 1) {
    exact.setAttribute('aria-invalid', 'true');
    exact.setAttribute('aria-describedby', error.id);
    error.hidden = false;
    return;
  }
  threshold.value = Number(value).toFixed(3);
  update();
}

function clearVectorError() {
  vectorError.hidden = true;
  vector.removeAttribute('aria-invalid');
}

document.getElementById('score-vector').addEventListener('click', () => {
  try {
    const features = ForestFilter.readVector(vector.value, data.features.length);
    customScore = ForestFilter.predict(data.trees, features);
  } catch (failure) {
    vector.setAttribute('aria-invalid', 'true');
    vectorError.textContent = failure.message;
    vectorError.hidden = false;
    return;
  }
  samples.forEach(sample => { sample.checked = false; });
  clearVectorError();
  update();
});
document.getElementById('copy-example').addEventListener('click', () => {
  vector.value = data.samples[0].features.join(',');
  clearVectorError();
  vector.focus();
});
vector.addEventListener('input', clearVectorError);
samples.forEach(sample => sample.addEventListener('change', () => {
  customScore = null;
  update();
}));
threshold.addEventListener('input', update);
presets.forEach(preset => preset.addEventListener('click', () => {
  threshold.value = preset.dataset.cutoff;
  update();
}));
controls.addEventListener('submit', event => {
  event.preventDefault();
  applyExactCutoff();
});
exact.addEventListener('change', applyExactCutoff);
exact.addEventListener('keydown', event => {
  if (event.key === 'Enter') {
    event.preventDefault();
    applyExactCutoff();
  }
});
document.getElementById('reset').addEventListener('click', () => {
  controls.reset();
  customScore = null;
  customDetails.open = false;
  clearVectorError();
  update();
});
update();
