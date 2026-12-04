const ForestFilter = (() => {
  function readVector(csv, featureCount) {
    const fields = csv.trim().split(',');
    if (fields.length !== featureCount) {
      throw new Error('Enter ' + featureCount + ' comma-separated values.');
    }
    return fields.map((field, index) => {
      const number = Number(field.trim());
      const isDecimal = /^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(field.trim());
      if (!isDecimal || number < 0 || !Number.isFinite(Math.fround(number))) {
        throw new Error('Check value ' + (index + 1) + '. Use a finite, nonnegative number.');
      }
      return number;
    });
  }

  function predict(trees, features) {
    // The fitted forest evaluates its input features at float32 precision.
    const input = Float32Array.from(features);
    let total = 0;
    for (const tree of trees) {
      let node = 0;
      while (tree.left[node] !== -1) {
        const goesLeft = input[tree.feature[node]] <= tree.threshold[node];
        node = goesLeft ? tree.left[node] : tree.right[node];
      }
      total += tree.probability[node];
    }
    return total / trees.length;
  }

  return {readVector, predict};
})();

if (typeof module === 'object') {
  module.exports = ForestFilter;
}
