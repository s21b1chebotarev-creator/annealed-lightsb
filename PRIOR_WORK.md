# Prior work and overlap audit

The question here is whether replacing the first part of a fixed 10,000-update
LightSB run with larger regularization values changes the **final** error at the
same target. There are several distinct precedents.

| Source | What is already established | What is tested here |
|---|---|---|
| [Schmitzer, SIAM J. Sci. Comput. (2019)](https://doi.org/10.1137/16M1106018) and [Chizat, Annealed Sinkhorn](https://arxiv.org/abs/2408.11620) | Epsilon scaling, annealed Sinkhorn and its convergence analysis. | A finite schedule for stochastic optimization of a continuous mixture model. The Sinkhorn guarantees do not transfer automatically. |
| [Gushchin et al., NeurIPS (2023)](https://arxiv.org/abs/2306.10161) and [benchmark code](https://github.com/ngushchin/EntropicOTBenchmark) | Known conditional couplings, mixture benchmark and moment-based error. | A paired schedule comparison on an existing 64-dimensional task. |
| [Korotin, Gushchin and Burnaev, ICLR (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/43333a68bffa9097c1733463f4d22dea-Paper-Conference.pdf) and [code](https://github.com/ngushchin/LightSB) | LightSB, its loss, diagonal parameterization, benchmark and FFHQ/ALAE application. Appendix D supplies initialization and hyperparameters. | Matched initialization, minibatch indices and evaluation randomness within each pair. The fixed-epsilon fit is a baseline replication. |
| [Light and Optimal Schrödinger Bridge Matching](https://github.com/SKholkin/LightSB-Matching) | A related solver with a different training objective. | No claims about LightSBM or other solvers. |

### How to interpret the search

A targeted search of web-indexed papers, arXiv and public repositories used
LightSB with “annealing”, “epsilon scaling”, “regularization schedule”, “FFHQ”,
the draft title and the combination of “0.0824” and “12.4256”.
The ICLR paper and the authors' ALAE notebook were checked against the draft.
The occurrence of “annealed” in the ICLR bibliography concerns annealed flows.
The upstream notebook sets one epsilon. No matching published table or identical
paired comparison was identified in the sources reviewed. This is a limited
search, not a priority claim or a plagiarism certificate. Supplementary files,
private repositories and papers using other terms may contain related tests.

The SAPFIR draft already asked the scheduling question. Its rows are explicitly
marked as historical across this repository. The additional observations concern
the distribution of paired changes, duration of the schedule, resampling of
training and test sets, sensitivity to initialization and variation across latent
training seeds. None establishes a new solver or a general convergence result.
