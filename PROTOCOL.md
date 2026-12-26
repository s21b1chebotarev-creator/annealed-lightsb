# Reproduction protocol

## Source boundary

The source is the eight-page SAPFIR AI Intensive draft *The Effect of ε Annealing
on LightSB Accuracy at Low Regularization*, Team EpsiLonely, table 12.
The task descriptions are on pp. 2–3, training details on p. 4, synthetic
aggregates on pp. 5–6 and validation scores on p. 7. Files starting with
`draft_` transcribe those values. The name `staged` in the historical FFHQ file
means the draft's unspecified annealing procedure. No run logs or original
training code accompanied the document.

The synthetic table does not identify which of two tasks it summarizes, the
normalization of its proxy, or individual pairings. Its empirical conditional
transport metric, loss and gradient diagnostics cannot be reconstructed from the
reported means. The reference mixture for Problem B, optimizer settings,
epsilon transitions and FFHQ validation protocol are incomplete. These choices
below define an independent test. Direct numerical equivalence is not assumed.

## Shared implementation

We implement the diagonal LightSB objective in NumPy float64. Parameters are
log mixture weights, unconstrained centers and log diagonal scales. The log
weights need no explicit normalization because the two log normalizers cancel
a common additive constant. See the paper for the equations. No clipping,
parameter rescaling, moment reset, early stopping or model selection is used.
Each run draws 128 samples with replacement from each marginal per update.
Adam uses beta values 0.9 and 0.999, bias correction and denominator offset 1e-8.
The direct and staged fits start from the same random state and draw the same
training indices. The generator is NumPy default_rng (PCG64). The reported
budget counts optimizer updates. Wall time was not a comparison endpoint.

| Regime | Updates at 10×, 5×, 2× and 1× target ε |
|---|---|
| direct | 0 / 0 / 0 / 10,000 |
| staged | 2,000 / 2,000 / 2,000 / 4,000 |
| short | 1,000 / 1,000 / 1,000 / 7,000 |

Synthetic CSVs record checkpoints at 3,000, 6,000 and 10,000, all **evaluated
at the target**. Only final steps enter the summaries. The two score components
measure squared conditional mean error and covariance discrepancy in percentage
points of total target variance. The covariance of a mixture includes variation
between centers. Analytic model moments avoid conditional sampling noise.

## Synthetic studies

All use 50,000 unpaired points per marginal and 1,000 held-out queries.
The 16D reference uses standard normal inputs, four equal potential weights,
the first four standard basis vectors as centers and 0.65 I as every scale.
It draws targets at ε = 0.01 using independent normal inputs. Target variance
is the sum of training coordinate variances (ddof 0). The fitted model has
four components and learning rate 0.003. These are reconstruction choices.

* **pilot** fits seeds 0–9 on one dataset (20261217), including the short
  schedule. Centers start as independent N(0, 0.25²) entries, scales as I,
  and log weights as zero.
* **fresh** uses seeds 10–29, each with a separate dataset (30000 + seed)
  and pilot initialization. This exploratory follow-up was chosen after the
  initial pilot pairs were inspected.
* **target** reuses the fresh datasets, drawing centers from the target
  training sample with replacement, scales 0.1 I and weights 1/K, following
  LightSB Appendix D. The two studies share data and must not be pooled.
* **benchmark** uses the official 64D archive, ε = 0.1, K = 50, learning rate
  0.001 and target initialization. Data seed 20261217, training seeds 0–9.
  Use the supplied test_inputs array and y_vars denominator. benchmark.py
  reads raw tensor storage only after checking the exact archive digest. The
  reference weights are proportional to p_k N(x; μ_k, Σ_k + εI). Component
  means are x − ε(Σ_k + εI)⁻¹(x − μ_k), covariances εI − ε²(Σ_k + εI)⁻¹.
  The official evaluator samples predictions. We integrate their moments.

## FFHQ/ALAE

Use the [authors' arrays](https://github.com/ngushchin/LightSB/blob/main/notebooks/LightSB_alae.ipynb).
The first 60,000 entries supply 26,732 source and 32,816 target codes using
the dataset's male and female labels. Empty labels are excluded. The remaining
10,000 entries supply the first 4,351 codes per group in file order. These
labels describe a benchmark partition and may misrepresent individuals.
Use raw 512D codes, K = 10, target initialization and learning rate 0.001.
Fit seeds 41–43 at ε = 0.001, 0.01, 0.1. Fix evaluation RNG 815 across runs,
drawing one target per source with Gumbel-max and Gaussian noise. SWD is the
root mean squared difference of sorted projections across 256 random unit
directions. BW²-UVP uses marginal Gaussian moments (sample covariance, ddof 1)
and target trace. Cosine averages input/output latent cosines. It does not
measure identity preservation. No human assessment or image decoding was done.

## Inference and reuse

Negative annealed-minus-direct changes favor annealing for errors. Intervals
are nominal two-sided paired Student intervals for the mean difference.
Skew, few seeds and multiple exploratory comparisons limit interpretation.
See medians, counts and raw pairs alongside means. Latent results are descriptive.
The historical synthetic SDs alone do not identify uncertainty in a paired
difference. Reproducing the original tables would require their actual seeds,
configs, splits, metric code and logs.

Original computations used Linux, Intel i5-9400F, Python 3.12.3, NumPy 1.26.4,
SciPy 1.11.4 and one BLAS thread per worker. For synthetic runs we used system BLAS and for FFHQ the OpenBLAS wheels. Plotting used system Matplotlib
3.6.3. The install file selects 3.8.4 for Python 3.12 wheels. Small numerical
differences across BLAS libraries can grow over 10,000 optimization steps.
