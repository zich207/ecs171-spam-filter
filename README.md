# Choosing a Decision Threshold for Spam Filtering on Spambase

ECS 171 final project by Can Ye, Zichao Wang, and Junchen Jiang.

We compare four classifiers on [UCI Spambase](data/README.md). A separate
validation split selects each cutoff under a higher penalty for flagging
legitimate mail. We also compare Bernoulli naive Bayes before and after
sigmoid calibration.

## Browser demo

Open [demo/index.html](demo/index.html) from the extracted source ZIP. The
file contains the fitted random forest and runs offline.

- For the legitimate example, move the cutoff from 0.65 to 0.66.
- For the spam example, compare the decisions at 0.81 and 0.999.
- To score a new email vector, open **Custom input** and paste its 57
  Spambase measurements. **Use example** fills the field with a sample row.

## Reproduce the results

Use Python 3.12. Run these commands from the project folder.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
~~~

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv`
and activate it with `.\.venv\Scripts\Activate.ps1` before installing the
dependencies.

~~~sh
python -m spamfilter.train --seed 171
python -m scripts.analyze_final
python -m scripts.plot_results
python -m scripts.build_demo --output results/demo.html
python -m pytest -q
~~~

Training uses the included data file. See `results/test_metrics.csv` for
held-out results and `results/figures/` for the plots. At a 10-to-1 error
cost, the validation-selected forest cutoff is 0.81. The test set has 2
legitimate messages flagged and 88 spam messages missed out of 841 emails.

To score a headerless CSV with columns in [Spambase order](spamfilter/data.py),
run `python -m spamfilter.predict features.csv`. The scorer uses the model
bundle saved by training.

With Node.js, run `node tests/test_browser.cjs results results/demo.html`
to compare the browser and Python forest scores on 50 held-out vectors.
