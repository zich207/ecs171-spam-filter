# Choosing a Decision Threshold for Spam Filtering on Spambase

ECS 171 final project by Can Ye, Zichao Wang, and Junchen Jiang.

How much spam would we let through to keep a legitimate email out of the
spam folder? We compared four classifiers on [UCI Spambase](data/README.md)
and chose their cutoffs on validation. We also checked whether calibrating
Bernoulli naive Bayes changed which emails it flagged.

## Browser demo

Unzip the source package and open [demo/index.html](demo/index.html) in a
browser. The fitted forest runs offline in that file.

- Raise the cutoff from 0.65 to 0.66 to let the legitimate example through.
- Select the spam example and compare its decisions at 0.81 and 0.999.
- To score another row, open **Custom input** and paste its 57 Spambase
  measurements. **Use example** fills the field with a sample row.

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

Training reads the included data file. The held-out results are in
`results/test_metrics.csv` and the plots are in `results/figures/`.
At a 10-to-1 cost ratio, validation picks a cutoff of 0.81 for the forest.
On 841 test emails, that cutoff flags 2 legitimate emails and misses 88 spam
emails.

After training, run `python -m spamfilter.predict features.csv` to score a
CSV with no header and columns in [Spambase order](spamfilter/data.py).

With Node.js, run `node tests/test_browser.cjs results results/demo.html`
to check the browser forest scores against Python on 50 test rows.
