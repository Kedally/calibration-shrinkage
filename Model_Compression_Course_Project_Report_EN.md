# Diagonal Shrinkage for Low-Rank Language Model Compression with Limited Calibration Data

## Abstract

Calibration-based low-rank compression relies on activation statistics that degrade when calibration data are scarce. We evaluate diagonal shrinkage on uncentered activation second moments in an SVD-LLM-inspired pipeline on OPT-125M, compressing all 48 attention projections to rank 214 (a 10.0% reduction in total parameters). Using a 2×2 factorial design to separate diagonal shrinkage from isotropic damping, we evaluate initialization across three calibration budgets and three seeds, and run 18 full sequential $U/V$ LoRA recovery trajectories on 50,000 Alpaca examples. Under low damping, diagonal shrinkage improves final WikiText-2 and Penn Treebank (PTB) perplexity across every calibration seed at both 4-block and 16-block budgets; at four blocks, geometric-mean paired reductions reach 5.17% on WikiText-2 and 17.17% on PTB, and Alpaca holdout perplexity improves in all six seed–budget pairs. Under high damping, final outcomes on WikiText-2 and PTB are mixed across seeds. Directly comparing the two tuned configurations after recovery at 16 blocks, high-damping without shrinkage wins on WikiText-2 in every seed, whereas low-damping shrinkage wins on PTB in every seed. Reference-data diagnostics show that output reconstruction error can decrease even as off-diagonal moment estimation error increases. Two-fold block cross-validation automatically selects stronger shrinkage at smaller budgets and outperforms fixed shrinkage at four blocks, though not uniformly at larger budgets. Measured inference speedups on an RTX 3050 Laptop GPU are modest and batch-dependent (2.1%–2.5% at batch size 4, slower at batch size 1).

## 1. Motivation and Research Questions

SVD-LLM [1] constructs a whitening transformation from calibration activation statistics before applying truncated singular value decomposition, aligning low-rank truncation error with the calibration input distribution. It combines two stages: truncation-aware data whitening at compression time, followed by sequential low-rank parameter updates to recover accuracy. While the original paper evaluates calibration sensitivity starting at 32 sequences of 2,048 tokens, we examine much smaller budgets of 1,024–16,384 tokens on OPT-125M, where sample second moments are substantially noisier. Our reduced-scale pipeline mirrors this two-stage design using sequential LoRA [5] updates on the left and right factors.

Numerical regularization also becomes critical in this regime. The official SVD-LLM implementation [1] attempts a Cholesky decomposition directly and adds a diagonal shift only after failure. Following the mean-diagonal damping used in GPTQ [2] and SparseGPT [3], our implementation applies explicit relative damping before factorization and tests whether adding diagonal shrinkage further improves low-budget compression.

We address three questions:

1. Does diagonal shrinkage improve low-rank compression when calibration data are limited?
2. How does its effect depend on damping scale, calibration budget, and evaluation corpus?
3. Do pre-recovery gains survive sequential $U/V$ fine-tuning, and what changes in moment estimation, conditioning, and weight updates accompany them?

### 1.1 Contributions

- **Low-budget calibration through full recovery.** We evaluate calibration budgets down to 1,024 tokens for 768-dimensional inputs ($n/d=1.33$), tracking four-block compression through complete sequential recovery across three seeds.
- **Disentangling shrinkage from isotropic damping.** A $2\times2$ factorial design isolates diagonal shrinkage at fixed damping, revealing consistent low-damping gains, mixed high-damping outcomes after recovery, and a corpus-dependent trade-off between independently tuned settings.
- **Separating moment estimation from compression quality.** At 16 blocks with low damping, all three seeds show higher off-diagonal moment error $E_C$ alongside lower reconstruction error $E_W$ and validation perplexity, pointing to regularization of the low-rank projection objective rather than simple covariance denoising.
- **Calibration-only shrinkage selection.** Two-fold block cross-validation adapts $\lambda$ to calibration budget without language-model validation data, outperforming fixed $\lambda=0.3$ at initialization in the 4-block regime.

While diagonal shrinkage is an established statistical estimator [4], our focus is on characterizing its behavior, interaction with damping, and failure boundaries in low-budget LLM compression.

## 2. Method

For a linear projection, let $X\in\mathbb{R}^{n\times d}$ contain $n$ calibration-token activation vectors of input dimension $d$, and let $W\in\mathbb{R}^{d_{\mathrm{out}}\times d}$ be its weight matrix. We compute the uncentered second moment

$$C = X^T X / n$$

and regularize it as

$$C_{\lambda,\epsilon} = (1-\lambda)C + \lambda\operatorname{Diag}(C) + \epsilon\frac{\operatorname{tr}(C)}{d}I,$$

where $\operatorname{Diag}(C)$ retains the diagonal entries of $C$, $I$ is the $d\times d$ identity matrix, $\operatorname{tr}$ denotes the trace, $0\leq\lambda\leq1$, and $\epsilon>0$. Shrinkage $\lambda$ scales down off-diagonal entries (e.g., $\lambda=0.3$ retains 70% of off-diagonal values), while damping $\epsilon$ adds a uniform shift proportional to the mean diagonal.

Given the Cholesky factor $LL^T = C_{\lambda,\epsilon}$, we compute the rank-$r$ truncated SVD of $WL$ and map the right factor back via triangular solves:

$$WL \approx P_r\Sigma_r Q_r^T,\qquad \widehat W=(P_r\Sigma_r)(Q_r^T L^{-1}),$$

where $P_r\in\mathbb{R}^{d_{\mathrm{out}}\times r}$ and $Q_r\in\mathbb{R}^{d\times r}$ hold the top-$r$ singular vectors and $\Sigma_r\in\mathbb{R}^{r\times r}$ holds the corresponding singular values. Defining $U=P_r\Sigma_r\in\mathbb{R}^{d_{\mathrm{out}}\times r}$ and $V=Q_r^T L^{-1}\in\mathbb{R}^{r\times d}$ gives $\widehat W=UV$. The forward pass applies $V$ then $U$; sequential recovery updates $U$ first and $V$ second. Original projection biases remain unchanged.

**Why shrinkage differs from damping.** Writing $C_\lambda=(1-\lambda)C+\lambda\operatorname{Diag}(C)$, pure diagonal shrinkage preserves every channel's diagonal energy exactly ($(C_\lambda)_{jj}=C_{jj}$) while uniformly attenuating off-diagonal cross-channel terms. By contrast, isotropic damping adds $\delta=\epsilon\operatorname{tr}(C)/d$ to every channel, so its relative perturbation $\delta/C_{jj}$ is disproportionately large on low-energy channels (quantified empirically in Section 6).

For $\Delta W=W-\widehat W$, the unregularized calibration reconstruction objective is

$$\frac{1}{n}\Vert{}\Delta W X^T\Vert{}_F^2=\operatorname{tr}(\Delta W C\Delta W^T).$$

Replacing $C$ with $C_{\lambda,\epsilon}$ minimizes $\operatorname{tr}(\Delta W C_{\lambda,\epsilon}\Delta W^T)$ over rank-at-most-$r$ approximations. In this objective, damping adds an isotropic weight penalty $\delta\Vert{}\Delta W\Vert{}_F^2$, whereas diagonal shrinkage downweights cross-channel interaction terms without altering the original per-channel diagonal energies. Because the regularized objective alters the approximation metric directly, compression accuracy can improve even when off-diagonal moment estimates become biased.

To separate shrinkage from damping, we use a $2\times2$ factorial grid:

| Configuration | λ | ε | Paired shrinkage comparison |
|---|---:|---:|---|
| A | 0 | 0.3 | A vs. D |
| B | 0.3 | 0.0001 | C vs. B |
| C | 0 | 0.0001 | Low-damping baseline |
| D | 0.3 | 0.3 | Shrinkage with high damping |

Because comparing A and B varies both $\lambda$ and $\epsilon$ simultaneously, we isolate shrinkage through fixed-damping pairs: $B - C$ at low damping and $D - A$ at high damping.

### 2.1 Hyperparameter Search and Frozen Settings

We initially swept six damping candidates at $\lambda=0$, $\epsilon \in \{0.01, 0.1, 0.3, 1, 3, 10\}$, and six shrinkage candidates at $\epsilon=0.0001$, $\lambda \in \{0.1, 0.3, 0.5, 0.7, 0.9, 1\}$, selecting the settings that minimized WikiText-2 validation NLL on blocks 80–143. On seed 0, this search selected $A=(0, 0.3)$ and $B=(0.3, 0.0001)$. We froze these values across all recovery seeds (per-seed tuning preferred $\lambda=0.5$ on seed 2, while controlled recovery uses $\lambda=0.3$) and added C and D to complete the $2\times2$ grid without further tuning (see Appendix B for search logs).

## 3. Experimental Setup

### 3.1 Model and Compression Budget

All experiments use OPT-125M [6] (revision `27dcfa74d334bc871f3234de431e71c6eeba5dd6`). We compress the query, key, value, and output projections across all 12 attention layers, replacing each $768 \times 768$ weight matrix with rank-214 factors. This reduces parameters in the targeted projections by 44.3% and total model parameters from 125,239,296 to 112,705,536 (10.0%). All compressed models share the same architecture and parameter count.

### 3.2 Calibration and Evaluation

We use WikiText-2 [7] for calibration and in-corpus evaluation, and Penn Treebank (PTB) [8] as a second evaluation corpus. Calibration sets consist of 4, 16, or 64 blocks of 256 tokens sampled from the WikiText-2 training split across calibration seeds 0, 1, and 2, yielding 36 initialization conditions (4 configurations × 3 budgets × 3 seeds).

Validation uses WikiText-2 validation blocks 80–143, and final WikiText-2 evaluation uses test blocks 128–255. PTB evaluation strips each line, joins lines with newline characters, tokenizes with the OPT tokenizer, and evaluates 397 complete 256-token blocks. Each block is scored independently with incomplete tail tokens discarded, and perplexity is computed as the exponential of mean token NLL.

### 3.3 Sequential Recovery

Starting from each compressed initialization, we apply LoRA [5] sequentially—updating $U$ while freezing $V$, then updating $V$ while freezing $U$—using 50,000 fixed examples from Stanford Alpaca [9]. We run 18 full recovery trajectories: 12 at 16 calibration blocks (all four configurations × three seeds) and 6 at 4 calibration blocks (the two low-damping configurations × three seeds). The 64-block settings are evaluated at initialization only.

| Recovery setting | Value |
|---|---|
| Training data | 50,000 fixed Alpaca examples |
| Sampling seed | 4242 |
| Training seed | 0 |
| Factor update order | Left factor U, then right factor V |
| Epochs | 2 per factor |
| LoRA rank and alpha | 8 and 16 |
| Learning rate | 0.0001 |
| Gradient accumulation | 64 |
| Maximum sequence length | 512 |
| Loss coverage | Full prompt and response |

Approximately 2.33% of training examples are truncated at the 512-token limit. Each factor stage performs 1,564 optimizer updates ($2 \times \lceil 50000 / 64 \rceil$).

## 4. Results

### 4.1 Comparison with Unweighted Truncated SVD

At 16 calibration blocks before recovery, all whitened configurations substantially outperform unweighted truncated SVD at identical rank and parameter count, though a gap to the dense model remains.

| Model before recovery | WikiText-2 PPL | PTB PPL |
|---|---:|---:|
| Dense model | 53.019 | 54.872 |
| Unweighted truncated SVD | 122.002 | 127.546 |
| A–D (16 blocks, range across three seeds) | 67.378–71.802 | 84.502–102.793 |

### 4.2 Fixed-Damping Comparisons after Recovery

Table values show final (after-$V$) perplexity changes from enabling shrinkage at 16 calibration blocks (negative values indicate improvement): $B - C$ at low damping and $D - A$ at high damping.

| Corpus | Fixed ε | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| WikiText-2 | 0.0001 | −1.405 | −1.007 | −2.015 |
| PTB | 0.0001 | −6.846 | −9.546 | −8.396 |
| WikiText-2 | 0.3 | +1.084 | +0.591 | −0.421 |
| PTB | 0.3 | +0.756 | −1.164 | +0.571 |

At low damping, shrinkage improves final perplexity in every seed on both corpora. At high damping, the final effect varies in sign across seeds.

**Direct comparison of the tuned A and B settings.** While fixed-damping pairs isolate the effect of shrinkage, a practical question is whether tuned shrinkage (B) outperforms tuned high damping alone (A). Final after-$V$ absolute perplexities at 16 blocks are:

| Corpus | Seed | A: no shrinkage, high damping | B: shrinkage, low damping | Lower PPL |
|---|---:|---:|---:|---|
| WikiText-2 | 0 | 61.417 | 63.974 | A |
| WikiText-2 | 1 | 61.860 | 62.368 | A |
| WikiText-2 | 2 | 64.082 | 64.904 | A |
| PTB | 0 | 80.587 | 79.571 | B |
| PTB | 1 | 80.944 | 79.816 | B |
| PTB | 2 | 79.898 | 76.519 | B |

Before recovery, B beats A across all three seeds on both corpora (Appendix A). After recovery, however, A wins all three seeds on WikiText-2 while B wins all three seeds on PTB. Thus, B is not a strict replacement for A: its initialization advantage holds on the out-of-calibration corpus (PTB), whereas high-damping A recovers better on the calibration corpus (WikiText-2). Tuning isotropic damping alone is therefore a strong alternative, though because A and B differ in both $\lambda$ and $\epsilon$, this comparison reflects their combined trade-off rather than the isolated effect of shrinkage.

### 4.3 Stability across Recovery Stages

Across the three calibration seeds at 16 blocks, the number of seeds benefiting from shrinkage at each stage is summarized below (full numbers in Appendix A).

| Corpus | Fixed ε | Before recovery | After U | After V |
|---|---:|---:|---:|---:|
| WikiText-2 | 0.0001 | 3/3 | 3/3 | 3/3 |
| PTB | 0.0001 | 3/3 | 3/3 | 3/3 |
| WikiText-2 | 0.3 | 0/3 | 1/3 | 1/3 |
| PTB | 0.3 | 3/3 | 1/3 | 1/3 |

Under high damping on PTB, shrinkage helps all three seeds before recovery, but seeds 0 and 2 lose that advantage during stage $U$. Pre-recovery perplexity alone therefore does not reliably predict post-recovery ordering when damping is large.

![Paired recovery trajectories](figures/recovery_trajectories.png)

*Figure 1. Paired shrinkage effects across recovery stages at 16 calibration blocks. Each line corresponds to one calibration seed; low damping plots $\ln(\mathrm{PPL}_B/\mathrm{PPL}_C)$ and high damping plots $\ln(\mathrm{PPL}_D/\mathrm{PPL}_A)$. Values below zero favor shrinkage. Vertical scales differ across panels.*

### 4.4 Four-Block Recovery across Three Calibration Seeds

To test whether low-damping gains survive recovery in the most data-scarce regime, we ran the same 50K sequential $U/V$ recovery pipeline on all six 4-block low-damping runs ($\epsilon=0.0001$).

| Corpus | Seed | Stage | Without shrinkage | With shrinkage | PPL change |
|---|---:|---|---:|---:|---:|
| WikiText-2 | 0 | before | 95.026 | 80.418 | −15.37% |
| WikiText-2 | 0 | after_U | 74.713 | 71.323 | −4.54% |
| WikiText-2 | 0 | after_V | 74.047 | 70.879 | −4.28% |
| PTB | 0 | before | 127.924 | 95.315 | −25.49% |
| PTB | 0 | after_U | 100.697 | 82.945 | −17.63% |
| PTB | 0 | after_V | 99.974 | 82.428 | −17.55% |
| WikiText-2 | 1 | before | 90.233 | 76.854 | −14.83% |
| WikiText-2 | 1 | after_U | 72.635 | 67.677 | −6.83% |
| WikiText-2 | 1 | after_V | 71.961 | 67.358 | −6.40% |
| PTB | 1 | before | 136.370 | 96.638 | −29.14% |
| PTB | 1 | after_U | 98.395 | 85.909 | −12.69% |
| PTB | 1 | after_V | 97.904 | 85.318 | −12.86% |
| WikiText-2 | 2 | before | 92.000 | 78.650 | −14.51% |
| WikiText-2 | 2 | after_U | 73.867 | 69.710 | −5.63% |
| WikiText-2 | 2 | after_V | 72.851 | 69.346 | −4.81% |
| PTB | 2 | before | 131.109 | 93.999 | −28.30% |
| PTB | 2 | after_U | 106.641 | 84.427 | −20.83% |
| PTB | 2 | after_V | 106.015 | 83.862 | −20.90% |

Shrinkage improves final perplexity across every seed on both corpora, with geometric-mean paired reductions of 5.17% on WikiText-2 and 17.17% on PTB. Although fine-tuning narrows the initial margin—mostly during stage $U$—substantial gains remain after recovery.

### 4.5 Alpaca Holdout Evaluation

To check whether recovery-domain fit agrees with the language-modeling corpora, we evaluated the dense model and both $U$ and $V$ checkpoints across all 18 runs on a fixed holdout set of 256 Alpaca examples disjoint from the 50K training split (sampling seed 314159, full prompt-and-response token-weighted NLL truncated at 512 tokens). Final holdout perplexities for all configurations are shown below (A and D were not recovered at four blocks).

| Calibration blocks | Seed | A | B | C | D |
|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 7.0757 | 7.0948 | 7.2384 | 7.0703 |
| 16 | 1 | 7.1127 | 7.0996 | 7.2576 | 7.0888 |
| 16 | 2 | 7.0990 | 7.1199 | 7.2520 | 7.0829 |
| 4 | 0 | Not run | 7.2320 | 7.5170 | Not run |
| 4 | 1 | Not run | 7.2389 | 7.5035 | Not run |
| 4 | 2 | Not run | 7.2496 | 7.5404 | Not run |

Low-damping shrinkage improves final Alpaca holdout perplexity in every seed at both budgets. At high damping, D also slightly outperforms A in all three seeds (7.0703 vs. 7.0757; 7.0888 vs. 7.1127; 7.0829 vs. 7.0990), contrasting with the mixed A/D outcomes on WikiText-2 and PTB. Direct A/B comparisons favor A on seeds 0 and 2 and B on seed 1. For reference, the unadapted dense model scores 15.0176, so the lower perplexities of the recovered models reflect Alpaca domain adaptation rather than an advantage over an adapted dense baseline.

## 5. Estimation and Reconstruction Diagnostics

To separate matrix estimation accuracy from projection reconstruction accuracy, we compute reference second moments $C_{ref}$ from 512 WikiText-2 training blocks (seed 271828) disjoint from all calibration sets. We measure off-diagonal relative Frobenius error and reference-weighted output reconstruction error:

$$E_C=\frac{\Vert{}\operatorname{off}(C_{est}-C_{ref})\Vert{}_F} {\Vert{}\operatorname{off}(C_{ref})\Vert{}_F}, \qquad E_W=\frac{\operatorname{tr}((W-\widehat W)C_{ref}(W-\widehat W)^T)} {\operatorname{tr}(WC_{ref}W^T)},$$

where $\operatorname{off}(\cdot)$ zeros out the diagonal, $\Vert{}\cdot\Vert{}_F$ denotes the Frobenius norm, $C_{est}=C_\lambda$ is the calibration moment after optional diagonal shrinkage (isotropic damping leaves off-diagonal entries unchanged), and $C_{ref}$ is the unregularized reference second moment. $E_C$ is averaged over 24 unique input locations (Q/K/V share inputs), and $E_W$ is averaged over all 48 projections. Table entries report mean paired changes from enabling shrinkage across three seeds, with PPL percentage changes computed from the mean paired log ratio.

| Calibration blocks | ε | Change in $E_C$ | Change in $E_W$ | Initial validation PPL change |
|---:|---:|---:|---:|---:|
| 4 | 0.0001 | −0.00378 | −0.01511 | −15.36% |
| 4 | 0.3 | −0.00378 | −0.00294 | −3.79% |
| 16 | 0.0001 | +0.10448 | −0.00389 | −3.87% |
| 16 | 0.3 | +0.10448 | +0.00109 | +0.20% |
| 64 | 0.0001 | +0.18309 | +0.00095 | −0.14% |
| 64 | 0.3 | +0.18309 | +0.00330 | +1.35% |

At four blocks (nominal token-to-dimension ratio 1.33), off-diagonal estimation error improves in only one seed, yet reconstruction error and validation PPL improve in all three seeds at both damping levels. At 16 blocks (ratio 5.33) with low damping, every seed shows higher off-diagonal moment error alongside lower reconstruction error and lower PPL. Improved off-diagonal moment estimation is therefore not required for better compression; rather, shrinkage appears to help by regularizing the low-rank projection objective itself.

Across the nine budget–seed pairs per damping level, changes in $E_W$ correlate closely with validation log-PPL changes (Pearson $r = 0.965$ at $\epsilon=0.0001$ and $r = 0.962$ at $\epsilon=0.3$), though pooling across calibration budgets contributes to this correlation.

![Reconstruction error and validation perplexity](figures/reconstruction_ppl_association.png)

*Figure 2. Paired changes in reference-weighted reconstruction error ($E_W$) versus initial validation log-PPL across three budgets and three seeds per damping level. Negative values favor shrinkage.*

![Calibration budget and shrinkage benefit](figures/calibration_budget.png)

*Figure 3. Pre-recovery validation PPL change from shrinkage across calibration budgets at fixed damping. Faint markers show individual seeds; connected points show $100[\exp(\text{mean paired log ratio}) - 1]$ percent.*

## 6. Damping Scale and Numerical Conditioning

Across 864 combinations of budget, seed, input location, shrinkage, and damping, median condition numbers at 16 calibration blocks (over 72 locations and seeds) quantify how each regularizer affects numerical stability.

| Configuration | Median condition number |
|---|---:|
| A | 617.72 |
| B | 1,800.30 |
| C | 122,056.67 |
| D | 364.41 |

Under low damping, adding shrinkage cuts the median condition number by nearly two orders of magnitude (122,056.67 to 1,800.30). Configuration D achieves the lowest condition number overall (364.41), yet does not consistently yield the lowest final perplexity.

Inspecting channel scales explains why $\epsilon=0.3$ strongly perturbs the whitening metric: the median ratio $\delta/\operatorname{median}_j(C_{jj})$ across input locations and seeds is 49.4%, and the shift exceeds the original diagonal in 11.25% of channels on average. At $\epsilon=0.0001$, the median ratio is $1.65 \times 10^{-4}$ and no channel is dominated by the shift.

## 7. Recovery Dynamics and Verification

Because rankings can shift during stage $U$ (Section 4.3), we inspect effective-weight changes across both recovery stages and verify that the training controls held consistently across runs.

### 7.1 Factor Updates and Experimental Controls

All 12 sixteen-block recovery runs (24 $U/V$ checkpoints) share identical training example indices and core hyperparameters. Early seed-0 logs omit an explicit training-seed field, although the training script sets adapter initialization ($1000 + \text{seed}$) and epoch shuffling ($9000 + \text{seed} + \text{epoch}$) deterministically from seed 0.

Across 144 projections per configuration, median left/right factor norm ratios and relative effective-weight updates during stage $V$ are consistent across configurations:

| Configuration | Left/right norm ratio after U | After V | Relative effective-weight change during V |
|---|---:|---:|---:|
| A | 0.4411 | 0.4410 | 2.19% |
| B | 0.3404 | 0.3404 | 1.97% |
| C | 0.3147 | 0.3146 | 2.14% |
| D | 0.4582 | 0.4582 | 1.97% |

All 576 projection checks confirm that $U$ and the projection bias remain frozen during $V$ recovery, while effective weights move by roughly 2% during stage $V$.

### 7.2 Initialization-to-U Weight Updates

Relative to initialization, median effective-weight changes during stage $U$ at 16 blocks are 10.91% (A), 11.88% (B), 13.61% (C), and 10.00% (D). At four blocks under low damping, stage-$U$ weight changes are 14.93% without shrinkage and 12.07% with shrinkage. Compared with the ~2% changes during stage $V$ (Section 7.1), stage $U$ accounts for the bulk of parameter movement, matching where perplexity gaps narrow and high-damping rankings shift.

Reconstructed initializations reproduce stored WikiText-2 block NLL exactly across all 18 runs. Note that because rescaling $(U, V) \mapsto (aU, V/a)$ leaves $UV$ unchanged, the factor norm ratios in Section 7.1 reflect the initialization scaling convention rather than optimization imbalance.

## 8. Calibration-Only Automatic Shrinkage Selection

To avoid fixing $\lambda$ manually, we tested two-fold block cross-validation using only the calibration set, choosing a global $\lambda \in \{0, 0.1, 0.3, 0.5, 0.7, 0.9, 1\}$ at $\epsilon=0.0001$ that minimizes mean relative reconstruction error across the 48 projections before refitting on all calibration blocks.

| Calibration blocks | Selected λ (seeds 0/1/2) | Auto vs. λ=0 PPL change | Auto vs. λ=0.3 PPL change |
|---:|---|---:|---:|
| 4 | 0.7 / 0.7 / 0.7 | −18.38% | −3.57% |
| 16 | 0.5 / 0.5 / 0.5 | −3.87% | +0.00% |
| 64 | 0.1 / 0.1 / 0.1 | +0.07% | +0.22% |

Selected shrinkage scales down cleanly as more calibration data become available. At four blocks, automatic selection outperforms fixed $\lambda=0.3$ across all three seeds; at 16 blocks it matches fixed $\lambda=0.3$ in aggregate PPL; at 64 blocks it slightly trails both fixed settings. Each fold holds out whole calibration blocks, and validation PPL is evaluated only after refitting on the full calibration set. Because this procedure searches a predefined $\lambda$ grid at fixed $\epsilon$, it automates pre-recovery shrinkage selection only.

## 9. Measured Inference Latency

We benchmarked the dense model and seed-0 A/B compressed models on an RTX 3050 Laptop GPU in FP32 eager mode using 128-token prompts followed by 32 decoding steps (CUDA synchronized, 2 warm-ups, 21 timed runs across 3 rounds with rotating model order).

| Batch size | Dense end-to-end latency | A | B |
|---:|---:|---:|---:|
| 1 | 282.58 ms | 323.48 ms | 318.19 ms |
| 4 | 397.71 ms | 389.36 ms | 388.15 ms |

Equal parameter savings do not translate into uniform speedup. At batch size 1, both compressed models are slower than the dense model, consistent with the added kernel overhead of splitting each linear projection into two factors (though we did not perform kernel-level profiling). At batch size 4, they achieve modest end-to-end speedups of 1.021× (A) and 1.025× (B).

## 10. Limitations

- **Model and compression scope:** Experiments cover OPT-125M with attention-only compression at rank 214, with latency measured on a single GPU in FP32 eager mode. Behavior on larger models, MLP projections, other ranks, or quantized/compiled inference paths remains to be tested.
- **Seeds and evaluation protocol:** We vary calibration seeds (3) while holding the recovery training seed fixed at 0, leaving sensitivity to optimization randomness unmeasured. WikiText-2 uses a fixed test window and PTB uses custom line-joining preprocessing, so absolute PPL values are paired within this study rather than directly comparable to full-benchmark tables. Likewise, the 256-example Alpaca holdout measures in-distribution language-modeling fit rather than instruction-following quality, and lacks an equally adapted dense control.
- **Four-block high-damping comparison:** Only low-damping B/C recovery was run at four blocks. Without A/D recovery at this budget, the 5.17% and 17.17% gains establish improvement over C rather than superiority over tuned high-damping A.
- **Exploratory workflow and hardware variance:** Follow-up experiments were designed iteratively based on earlier observations, so the findings should be interpreted as exploratory rather than confirmatory hypothesis tests. In addition, GPU clock frequency and temperature were not locked during timing runs, adding noise to the small latency differences at batch size 4.
- **Automatic shrinkage selection:** Block cross-validation uses half the calibration budget per fold, optimizes a local reconstruction proxy, and was evaluated only before recovery; it slightly underperforms at 64 blocks.
- **Mechanistic interpretation:** Reference moments are estimated from a finite 512-block sample of correlated tokens, and the reconstruction and weight-change diagnostics are observational rather than causal interventions on stage-$U$ ranking reversals.

Natural next steps include repeating recovery across multiple training seeds, extending to larger models and MLP layers, running recovery on cross-validated $\lambda$, and evaluating analytical shrinkage-intensity estimators such as Schäfer–Strimmer [4].

## 11. Conclusions

Under limited calibration data and low damping, diagonal shrinkage consistently improves activation-weighted low-rank compression over the unshrunk baseline. Across all calibration seeds, it reduces final perplexity on WikiText-2, PTB, and held-out Alpaca data at both 4-block and 16-block budgets, with geometric-mean final reductions of 5.17% on WikiText-2 and 17.17% on PTB at four blocks.

Separating shrinkage from damping reveals a clear interaction boundary: under high damping ($\epsilon=0.3$), shrinkage no longer produces consistent post-recovery gains on WikiText-2 and PTB, and initial rankings can reverse during stage $U$. Diagnostics further show that reconstruction error and perplexity can improve even as off-diagonal moment error increases, pointing to regularization of the low-rank approximation objective, while two-fold block cross-validation offers a simple calibration-only way to adapt $\lambda$ in the smallest-budget regime. Finally, parameter reduction alone does not guarantee faster inference: measured speedups are roughly 2% at batch size 4 and negative at batch size 1.

In practice, the tuned A/B comparison highlights a clear corpus-dependent trade-off: after recovery at 16 blocks, high-damping A achieves lower perplexity on WikiText-2 in every seed, whereas shrinkage-based B wins on PTB in every seed. Diagonal shrinkage is therefore a useful, budget-sensitive regularizer rather than a universal replacement for tuned damping, and comparing the two strategies after recovery at four blocks remains an open question.

## Appendix A. Sixteen-Block Absolute Perplexities

Four-block absolute values appear in Section 4.4. `before` denotes initialization after compression; `after_U` and `after_V` denote the two recovery checkpoints. Values are rounded to three decimal places.

| Corpus | Stage | Calibration seed | A | B | C | D |
|---|---|---:|---:|---:|---:|---:|
| WikiText-2 | before | 0 | 68.553 | 68.369 | 70.925 | 68.967 |
| WikiText-2 | before | 1 | 68.014 | 67.378 | 69.466 | 68.539 |
| WikiText-2 | before | 2 | 69.940 | 69.480 | 71.802 | 70.149 |
| WikiText-2 | after_U | 0 | 61.996 | 64.070 | 65.868 | 63.085 |
| WikiText-2 | after_U | 1 | 61.974 | 62.776 | 63.162 | 62.783 |
| WikiText-2 | after_U | 2 | 64.544 | 65.388 | 66.973 | 64.313 |
| WikiText-2 | after_V | 0 | 61.417 | 63.974 | 65.379 | 62.501 |
| WikiText-2 | after_V | 1 | 61.860 | 62.368 | 63.375 | 62.451 |
| WikiText-2 | after_V | 2 | 64.082 | 64.904 | 66.919 | 63.661 |
| PTB | before | 0 | 90.501 | 87.409 | 102.637 | 87.609 |
| PTB | before | 1 | 92.260 | 87.288 | 102.793 | 89.104 |
| PTB | before | 2 | 89.327 | 84.502 | 98.222 | 86.280 |
| PTB | after_U | 0 | 81.495 | 80.714 | 87.252 | 82.237 |
| PTB | after_U | 1 | 81.607 | 80.454 | 90.552 | 80.680 |
| PTB | after_U | 2 | 80.406 | 77.079 | 85.359 | 80.893 |
| PTB | after_V | 0 | 80.587 | 79.571 | 86.417 | 81.343 |
| PTB | after_V | 1 | 80.944 | 79.816 | 89.361 | 79.780 |
| PTB | after_V | 2 | 79.898 | 76.519 | 84.915 | 80.469 |

## Appendix B. Reproduction and Artifacts

Paired log effects are defined as $\ln(\text{PPL}_{\text{shrink}} / \text{PPL}_{\text{reference}})$ (negative favors shrinkage), pairing B with C at low damping and D with A at high damping. Percentage changes use $100[\exp(\text{mean log ratio}) - 1]$.

| Component | Source |
|---|---|
| Protocol and hyperparameter search | `PROTOCOL.md`, `results/reference_followup.json` |
| Token and training recipe audits | `results/alpaca_token_audit.json`, `results/training_recipe_traceability.json` |
| Initialization factorial experiment | `run_factorial_ablation.py` |
| Resumable recovery | `run_alpaca_factorial_resumable.py`, `alpaca_lora_resumable.py` |
| Checkpoint evaluation | `analyze_recovery_stages.py`, `evaluate_ptb_stages.py` |
| Plain SVD baseline | `evaluate_plain_svd.py`, `results/plain_svd_baseline.json` |
| Moment estimation and damping diagnostics | `estimate_moment_error.py`, `results/estimation_error.json`, `results/estimation_error_pairs.json`, `results/damping_scale.json` |
| CPU factor and training audit | `analyze_cpu_diagnostics.py`, `results/cpu_diagnostics.json` |
| Sixteen-block paired PPL table | `results/factorial_ppl_both_corpora.csv` |
| Four-block paired PPL table | `results/cal4_low_paired.csv` |
| Automatic lambda selection | `results/automatic_lambda.json` |
| Alpaca holdout | `results/alpaca_heldout.json` |
| Initialization-to-U diagnostics | `results/initialization_to_u.json` |
| Latency verification | `results/final_weight_verification_latency.json` |
| Follow-up evaluation implementation | `run_followup_diagnostics.py` |
| Report figure generation | `make_report_figures.py` |


## Appendix C. Environment and Commands

See the [environment snapshot](results/environment_snapshot.json) and [setup and commands](README.md).

## References

1. Wang, X., Zheng, Y., Wan, Z., and Zhang, M. (2025). *SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression*. ICLR. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3104e1ab39875cf54fe1eb4473e7c5a1-Abstract-Conference.html) · [Code](https://github.com/AIoT-MLSys-Lab/SVD-LLM/blob/main/SVDLLM.py)
2. Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR. [Paper](https://arxiv.org/abs/2210.17323) · [Code](https://github.com/IST-DASLab/gptq/blob/main/gptq.py)
3. Frantar, E., and Alistarh, D. (2023). *SparseGPT: Massive Language Models Can be Accurately Pruned in One-Shot*. ICML, PMLR 202, 10323–10337. [Proceedings](https://proceedings.mlr.press/v202/frantar23a.html) · [Code](https://github.com/IST-DASLab/sparsegpt/blob/master/sparsegpt.py)
4. Schäfer, J., and Strimmer, K. (2005). *A Shrinkage Approach to Large-Scale Covariance Matrix Estimation and Implications for Functional Genomics*. Statistical Applications in Genetics and Molecular Biology, 4(1), Article 32. DOI 10.2202/1544-6115.1175. [Paper](https://www.cs.princeton.edu/~bee/courses/read/schafer-SAGMB-2005.pdf)
5. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685. [Paper](https://arxiv.org/abs/2106.09685)
6. Zhang, S., et al. (2022). *OPT: Open Pre-trained Transformer Language Models*. arXiv:2205.01068. [Paper](https://arxiv.org/abs/2205.01068)
7. Merity, S., Xiong, C., Bradbury, J., and Socher, R. (2016). *Pointer Sentinel Mixture Models*. arXiv:1609.07843. [Paper](https://arxiv.org/abs/1609.07843)
8. Marcus, M. P., Santorini, B., and Marcinkiewicz, M. A. (1993). *Building a Large Annotated Corpus of English: The Penn Treebank*. Computational Linguistics, 19(2), 313–330. [Paper](https://aclanthology.org/J93-2004/)
9. Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., and Hashimoto, T. B. (2023). *Alpaca: A Strong, Replicable Instruction-Following Model*. Stanford CRFM. [Project page](https://crfm.stanford.edu/2023/03/13/alpaca.html)
