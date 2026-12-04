# Choosing a Decision Threshold for Spam Filtering on Spambase

ECS 171 final project by Can Ye, Zichao Wang, and Junchen Jiang.

We compare Bernoulli naive Bayes, Gaussian naive Bayes, logistic regression,
and a random forest on UCI Spambase. A sigmoid-calibrated Bernoulli variant
tests the effect of calibration. Model settings are selected by average
precision in training folds. A separate validation split selects each
decision cutoff under a weighted loss.
