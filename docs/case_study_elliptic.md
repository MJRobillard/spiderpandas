# Case study: illicit Bitcoin transactions

Do hop features built with spiderpandas improve a fraud model? This study
uses the Elliptic dataset (Weber et al., 2019), the standard public benchmark
for illicit-transaction detection, and is reproduced by
`benchmarks/case_study_elliptic.py`.

## Data

203,769 Bitcoin transactions in 49 time steps, connected by 234,355 directed
payment flows. 4,545 transactions are labeled illicit and 42,019 licit; the
rest are unlabeled. Each transaction has 165 anonymized features: 93 *local*
features of the transaction itself (LF) and 72 features aggregated over its
neighbors, which together with the local ones make *all features* (AF). The
dataset is available from Kaggle and is not distributed with spiderpandas.

## Protocol

**Why not the usual split.** The standard evaluation trains on time steps
1-34 and tests on 35-49. In Elliptic no payment flow crosses time steps, so
test transactions cannot reach any training label, and any feature built from
labels through the graph would be empty for every test row.

**Partial labels instead.** The study models the situation a fraud team is
actually in: some transactions are already known to be illicit or licit when
the rest are scored.

1. In every time step, a random share of the labeled transactions is
   *revealed*. Revealed labels are the anchors; the remaining *hidden* labeled
   transactions are the rows to predict.
2. Hop features are computed from revealed labels only, so a hidden
   transaction's own label never enters its features. For known illicit and
   known licit anchors, following payments forward and backward: hop
   distance, whether an anchor is within 1, 2 and 3 hops, and how many
   distinct anchors are within 1, 2 and 3 hops. That is 28 features:

   ```python
   g.features({"illicit_out": illicit, "licit_out": licit},
              ks=[1, 2, 3], counts=True, direction="out")
   # and the same with direction="in"
   ```

3. A gradient-boosted classifier (scikit-learn's
   `HistGradientBoostingClassifier`, default settings) is trained on hidden
   transactions from time steps 1-34 and tested on hidden transactions from
   35-49, with and without the hop features. The time step itself is not a
   feature.
4. Metrics are the illicit class's F1 at a 0.5 threshold and average
   precision (PR-AUC), averaged over 5 random reveals for each of 25%, 50%
   and 75% revealed.

**Sanity check.** With half the labels revealed and no hop features, the
model reaches an illicit F1 of 0.78-0.79 on all features, in line with the
0.788 reported for a random forest on all features in the original paper.

## Results

Mean (standard deviation) over 5 seeds, test time steps 35-49:

| revealed | features | illicit F1 | PR-AUC |
|---|---|---|---|
| 25% | AF | 0.810 (0.008) | 0.802 (0.003) |
| | AF + hops | 0.813 (0.009) | 0.822 (0.004) |
| | LF | 0.754 (0.010) | 0.781 (0.002) |
| | LF + hops | 0.785 (0.009) | 0.809 (0.004) |
| 50% | AF | 0.792 (0.017) | 0.788 (0.013) |
| | AF + hops | 0.821 (0.019) | 0.844 (0.018) |
| | LF | 0.751 (0.014) | 0.775 (0.016) |
| | LF + hops | 0.803 (0.012) | 0.831 (0.013) |
| 75% | AF | 0.785 (0.017) | 0.783 (0.018) |
| | AF + hops | 0.831 (0.011) | 0.853 (0.022) |
| | LF | 0.758 (0.019) | 0.771 (0.015) |
| | LF + hops | 0.823 (0.008) | 0.851 (0.010) |

Paired by seed, adding hop features raised PR-AUC in all 30 runs and F1 in
29 of 30.

- **The gain grows with the labels known.** With all features, PR-AUC rises
  by 0.020, 0.056 and 0.069 at 25%, 50% and 75% revealed; F1 by 0.003, 0.028
  and 0.046. With a quarter of the labels known, the F1 gain on all features
  is within seed-to-seed noise.
- **Label-aware hops beat hand-built aggregates.** At 50% and 75% revealed,
  the 93 local features plus 28 hop features outperform all 165 original
  features, including the 72 neighborhood aggregates engineered for the
  dataset.
- **The features are cheap.** All 28 hop features for 203,769 transactions
  take under 0.7 s.

## Limitations

- Labels are revealed uniformly at random. Real investigations reveal labels
  selectively, often around already-suspicious activity, which can make
  graph features look better or worse than here.
- Revealed test-period labels are assumed to be available when the hidden
  test transactions are scored, as in ongoing monitoring. Under a strict
  forecast setting with no current labels, the hop features are empty.
- Fewer rows remain to train on as more labels are revealed (22,385 training
  rows at 25%, 7,358 at 75%), so the baselines also shift across columns;
  compare rows within a revealed share.
- One model family with default settings and a fixed threshold; the study
  measures the value of the features, not the best attainable model.

Per-seed results are in `benchmarks/results/case_study_elliptic.csv`.

## Reference

M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson,
C. E. Leiserson. *Anti-money laundering in Bitcoin: experimenting with graph
convolutional networks for financial forensics.* KDD Workshop on Anomaly
Detection in Finance (2019).
