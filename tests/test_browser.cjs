const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {predict, readVector} = require('../demo/forest.js');

const root = path.join(__dirname, '..');
const results = process.argv[2] || path.join(root, 'results');
const demo = process.argv[3] || path.join(root, 'demo/index.html');
const fixture = JSON.parse(fs.readFileSync(path.join(results, 'inference_parity.json'), 'utf8'));
const html = fs.readFileSync(demo, 'utf8');
const modelData = JSON.parse(html.match(/id="trained-forest">([^<]+)<\/script>/)[1]);
assert.equal(modelData.trees.length, 200);
assert.equal(modelData.features.length, 57);

fixture.X.forEach((features, index) => {
  const actual = predict(modelData.trees, features);
  const expected = fixture.expected['Random forest'][index];
  assert.ok(Math.abs(actual - expected) < 1e-12, 'Prediction ' + index);
});
const example = modelData.samples[0];
assert.deepEqual(readVector(example.features.join(','), 57), example.features);
assert.throws(() => readVector('1,2', 57), /57 comma-separated values/);
assert.throws(() => readVector('1,', 2), /Check value 2/);
assert.throws(() => readVector('1,-1', 2), /Check value 2/);
assert.throws(() => readVector('1,1e60', 2), /Check value 2/);
assert.throws(() => readVector('1,0x20', 2), /Check value 2/);
console.log('Forest scores match scikit-learn on ' + fixture.X.length + ' held-out rows.');
