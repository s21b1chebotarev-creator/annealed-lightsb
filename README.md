# Does ε annealing improve LightSB?

**English** · [Русский](README.ru.md) · [Demo notebook](demo.ipynb) · [English PDF](paper/main.pdf) · [PDF на русском](paper/main-ru.pdf) · [Protocol](PROTOCOL.md) · [Prior work](PRIOR_WORK.md) · [Run files](results/)

A paired replication study of the SAPFIR AI Intensive project by Team EpsiLonely.
We train diagonal LightSB for 10,000 updates at constant regularization or with
an initial sequence of larger values. Every pair shares the same initialization,
data and minibatches. No GPU or experiment tracking service is required.

**At update 10,000, mean error on a single 64D dataset fell by 37.1%**
(0.387% to 0.243%). With fixed ε it was already 0.257% at update 3,000.
The endpoint comparison does not establish faster learning.

![Ten paired endpoint errors and three measured checkpoints](results/benchmark.png)

## Contributors

The original SAPFIR study was a team project by Artyom Sorokin, Makar Marochko,
Ivan Chebotaryov and Nikita Andriyanov. **Ivan Chebotaryov** reviewed the
materials, wrote the original text and prepared the presentation. His teammates
ran the original tests. The original draft acknowledges GPT and DeepSeek.

OpenAI Codex implemented the independent replication, ran the 148 fits,
analyzed the results and prepared the revised manuscript for author review.

## Explore the model

The [offline notebook](demo.ipynb) trains a separate 2D example and analyzes
the recorded 64D and 16D pairs. Color tracks each input's original quadrant.

![Source points, reference transport, fixed and annealed models](results/transport.png)

## Findings

On one **64D EntropicOTBenchmark** dataset, annealing lowered conditional
moment error in all ten pairs. On the **16D reconstruction**, large gains in
a few runs outweighed more frequent small increases. The median change and
win count show why the mean alone can mislead.

| Task | Direct (%) | Annealed (%) | Pairs improved | Mean change in percentage points (95% paired interval) |
|---|---:|---:|---:|---:|
| 16D pilot | 2.392 | 1.848 | 3/10 | −0.544 [−1.380, 0.292] |
| 16D pilot, short schedule | 2.392 | 1.839 | 4/10 | −0.553 [−1.386, 0.281] |
| 16D fresh samples | 2.428 | 2.056 | 5/20 | −0.371 [−0.792, 0.049] |
| 16D target initialization | 4.463 | 4.282 | 6/20 | −0.180 [−0.461, 0.100] |
| 64D benchmark | 0.387 | 0.243 | 10/10 | −0.143 [−0.184, −0.103] |

![Paired changes by seed. The 64D panel shows ten negative changes.](results/pairs.png)

Points below zero favor annealing. The vertical scale is linear near zero and
logarithmic outside ±0.01 pp. The two pilot rows reuse the same direct runs.
Intervals are exploratory, with no adjustment for multiple comparisons.

On **FFHQ/ALAE** both SWD and marginal BW²-UVP decreased in all nine
pairs (three training seeds × three target values). The relative reduction in
mean BW²-UVP was 0.46%, 0.45% and 3.91% at ε = 0.001, 0.01 and 0.1,
respectively. Seed 42 accounts for most of the last effect. The historical
9.12–9.22% reduction was not reproduced. See the [score comparison](results/latent_summary.csv).

## Reproduce

Use Python 3.12 and GNU Make from the project root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make test          # numerical checks and 100-step smoke test
make report        # rebuild tables and figure from committed CSVs
make paper         # build both PDFs with pdfLaTeX
```

Open the [executed notebook](demo.ipynb) on GitHub or run
`python3 -m pip install jupyterlab` and `python3 -m jupyter lab demo.ipynb` in the same environment.

Training commands overwrite the corresponding result CSVs. Run them in a
clean checkout to compare against the committed measurements with git diff.

```sh
make synthetic WORKERS=4   # three 16D studies, no external inputs
make benchmark WORKERS=4   # fetch the official mixture archive (~81 MiB)
make ffhq WORKERS=4        # fetch latent codes and split labels (~139 MiB)
make report paper
```

Alternatively use `make all WORKERS=4`. For the PDF, install TeX Live with
lmodern, tex-gyre, booktabs, fancyhdr, geometry, hyperref and microtype. The Russian PDF also
requires Cyrillic support (texlive-lang-cyrillic and cm-super on Debian).
External files are checked against SHA-256 digests and excluded from Git.
See the [official benchmark](https://github.com/ngushchin/EntropicOTBenchmark),
[LightSB notebook](https://github.com/ngushchin/LightSB/blob/main/notebooks/LightSB_alae.ipynb)
and [FFHQ data terms](https://github.com/NVlabs/ffhq-dataset#licenses).
No images, individual latent codes or labels are included.

## What the repository contains

* `experiment.py` implements the model, Adam updates, synthetic tasks and analytic conditional metrics.
* `benchmark.py`, `ffhq.py` and `fetch_data.py` implement the external tasks and verified downloads.
* `figures.py` draws the benchmark checkpoints and runs the teaching example.
* `analyze.py` regenerates CSV summaries, the plot and both LaTeX tables. Interpretive text is edited separately.
* `results/draft_*.csv` transcribes historical values. All other measurement files come from this implementation.
* `paper/` contains the English and Russian revisions for author review, including source attribution and AI disclosure.

The supplied draft omits the original schedule, synthetic task assignment,
proxy normalization and exact image evaluation procedure. This repository
tests the same question with explicit choices. It cannot certify the original
numbers. The [overlap audit](PRIOR_WORK.md) explains which results and methods
were already known.
