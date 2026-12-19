# STAIR inputs and results

All functions are available from `stair_qksd`. Each solves one noisy Hermitian generalized eigenvalue problem H v = E S v. H is the Hamiltonian in a Krylov basis of size M, and S is the overlap in the same basis. Use one energy unit and one energy zero throughout. For the distinct **unitary** eigenphase problem in Appendix I, use the [paper scripts](../REPRODUCE.md).

## What to save

Keep the acquisition record for each measured component. For the signed-shot workflow, a counts file can use one row per batch and component, for example

```csv
batch_id,signal,lag,part,n_plus,n_minus
0,c,1,real,320,80
0,c,1,imag,280,120
0,u,0,real,100,300
0,u,1,real,140,260
0,u,1,imag,40,360
```

This illustrates **one** batch for M = 2. Repeat the five rows for every independent batch. Here `u` is the dimensionless Hamiltonian signal. To call `solve_counts`, group the rows by signal, align both arrays by batch ID, and order their components as [specified below](#signed-shots-and-counts). The function accepts arrays. CSV is just one storage option. For each component, the total shot count `n_plus + n_minus` must be the same nonzero number in every batch. Different components may have different totals.

If you save individual shots, preserve acquisition order and group IDs, including twirl IDs. Save the partition or its rule so you can reproduce the same omissions. Pooling counts discards the original batch membership. Splitting a pooled histogram into new batches cannot recover the variation observed between experimental batches.

Alongside either format, keep the outcome-to-sign mapping, lag and quadrature convention, energy units, `h_scale`, `h_shift` and any reference energy used to shift the Hamiltonian. For raw bitstrings, also keep the circuit settings, bit ordering and observable mapping. For nonlinear mitigation, retain the per-group records at each noise level and calibration data, or archive `H`, `S`, `H_loo` and `S_loo` with their omission IDs.

## Which measurements can be combined?

Use B ≥ 2 independent, comparable, equally weighted batches. The paper uses 25. Each batch must cover the whole measurement design. Within a batch, H and S can share measurements. Whenever one group is omitted, remove its contribution to **all** components it influenced. Keep common acquisition IDs aligned across arrays, lags, quadratures and noise levels. Avoid splitting a twirl or another correlated unit across batches. Temporal drift can also violate independence.

The linear adapters average batches equally. If exposures vary across batches, or fitting or mitigation depends on the data retained, compute the point and all omissions with your own estimator. Check that equal-group jackknifing is appropriate for your design. There is no unequal-group variance correction. Batch count and grouping can affect the selected rank. Record the partition and any random seed.

## Signed shots and counts

These two functions implement the [Appendix E measurement scheme](https://arxiv.org/pdf/2612.12031#page=20). They require M ≥ 2. The overlap signal c and the dimensionless Hamiltonian signal u have separately measured real and imaginary components. Each outcome is already a signed +1 or −1. Supply the components in this order.

| Array | Components, in order | Count |
|---|---|---|
| c | Re c(1) … Re c(M−1), then Im c(1) … Im c(M−1) | 2M−2 |
| u, passed as h measurements | Re u(0) … Re u(M−1), then Im u(1) … Im u(M−1) | 2M−1 |

The diagonal overlap is exactly 1 and the imaginary part of u(0) is zero. No shots are supplied for them. Component k gives the **upper** diagonal, so entry (i, j) uses lag j−i for j ≥ i. If your instrument reports the conjugate, correct the imaginary signs first.

- `solve_shots(c_shots, h_shots, *, h_scale, h_shift, batches=25, ...)` takes shapes `(2*M-2, Nc)` and `(2*M-1, Nh)`. Each row is in acquisition order. The two shot totals may differ, and each must be divisible by B. STAIR splits rows into contiguous equal blocks without shuffling or dropping shots. For existing groups use counts.
- `solve_counts(c_counts, h_counts, *, h_scale, h_shift, ...)` takes shapes `(B, 2*M-2, 2)` and `(B, 2*M-1, 2)`. The final axis is `[number of +1, number of -1]`. Use nonnegative integers and the same positive total across batches for each component. Different components may use different totals. STAIR uses `2 * n_plus / (n_plus + n_minus) - 1`.

For example, if the ancilla outcome 0 means +1 and 1 means −1, the histogram `{"0": 720, "1": 280}` contributes `[720, 280]` for that batch and component. You must resolve bit order, signs of sampled Pauli coefficients, basis rotations and the imaginary-part convention upstream. The decoder cannot infer these from unlabeled bitstrings or reconstruct an experimental partition from one pooled histogram.

### Set the energy scale and zero

Both adapters form `h(k) = h_scale * u(k) + h_shift * c(k)` after averaging each set of retained batches. They use the same noisy c in H and S. The positive scale and real shift are required, even for 1 and 0.

For the molecular simulations u measures the identity-free Hamiltonian divided by λ (the sum of absolute nonidentity Pauli coefficients). With identity coefficient αᵢ and reference energy E_ref, use

```python
from stair_qksd import solve_counts

result = solve_counts(c_counts, h_counts, h_scale=lam, h_shift=alpha_I - E_ref)
total_energy = result.energy + E_ref
```

The reference energy sets the zero. The exact ground energy E₀ is only needed for grading. If you have already restored the physical h lags, use `solve_lags` directly.

## Processed data

- `solve_lags(c, h, ...)` accepts two `(B, M)` arrays of complete complex **first rows** of S and H in that order, starting with c(0) = 1 and real h(0). Rows estimate lags in the desired energy frame. This interface also accommodates corrected expectation values outside [−1, 1]. It assumes linear pooling and Hermitian Toeplitz structure.
- `solve_batches(H_batches, S_batches, ...)` accepts two `(B, M, M)` stacks of independent Hermitian matrix estimates. They need not be Toeplitz. Each full matrix is the arithmetic mean, and omission b uses `(sum_of_batches - batch[b]) / (B - 1)`.
- `solve(H, S, *, H_loo, S_loo, ...)` accepts two `(M, M)` point estimates, plus two `(B, M, M)` stacks. Index b identifies the **omitted** batch. The supplied point is used verbatim up to Hermitian roundoff. No relationship between its value and the mean of the refits is imposed.

For example, if `fit(groups)` returns a new H, S pair from retained experimental groups, the general pattern is

```python
import numpy as np
from stair_qksd import solve

H, S = fit(groups)
pairs = [fit([g for j, g in enumerate(groups) if j != b]) for b in range(len(groups))]
H_loo, S_loo = map(np.stack, zip(*pairs))
result = solve(H, S, H_loo=H_loo, S_loo=S_loo)
```

Repeat every data-dependent step, including fit weights and model selection. Averaging separately extrapolated batches changes a nonlinear estimate. The [IBM example](../examples/paper_ibm.py) uses published point matrices and refits 25 omissions. Bootstrap replications have the wrong sampling structure for `H_loo` and `S_loo`.

Matrices must be finite, square and Hermitian within `rtol=1e-10, atol=1e-12`. A noisy S can be indefinite. Each S must retain at least one positive eigenvalue. The solver orders eigenvalues separately in each omission, with no artificial floor or PSD projection. An undefined energy at a higher rank prevents a move requiring that energy. Very small or nearly degenerate eigenvalues can make eigenvectors and rank decisions sensitive to numerical precision.

## Options and return value

Every function accepts keyword-only `level=0.05` and `margin="normal"`. The default multiplier is Φ⁻¹(1 − level / [2(M−1)]) for M > 1. Set `margin="student"` explicitly for the Appendix C alternative with B−1 degrees of freedom, especially for fewer than ten batches. There is no automatic switch. At M = 1 there is no test. The approximate false-mark level is not a coverage probability for the final estimate.

| `StairResult` field | Meaning |
|---|---|
| `rank` | Number of leading overlap eigenvectors retained, starting at one |
| `energy` | Lowest projected eigenvalue from the full data at that rank, in the input energy frame |
| `coefficients` | Length-M Krylov vector v normalized to v† S v = 1, up to an arbitrary overall phase |
| `standard_error` | Fixed-rank jackknife standard error, in the same units as energy |
| `diagnostics` | Rank tests and accepted moves |

For `e = result.diagnostics.loo_energies[:, result.rank - 1]`, the standard error is `sqrt((B-1)/B * sum((e - e.mean())**2))`. Each omission recomputes its eigenvectors and energies at the **same rank**. The bias correction in Eq. 19 is for testing drops only. Selection variability, shared bias and subspace truncation can all affect actual accuracy. When an exact target is known, compute signed error as `result.energy - target` in the same frame.

Diagnostics include the numeric `margin`, descending `overlap_eigenvalues`, full `energies`, `loo_energies`, `contrasts` and `contrast_errors`. Array index r−1 corresponds to rank r. NaN denotes an unavailable energy or contrast and infinity an unavailable contrast error. Rank 1 has no contrast.

`marked_ranks` excludes the starting rank 1. `moves` contains accepted `(start, end, kind)` triples. A resolved drop clears the margin after bias correction. A quiet step to the next mark adds at most the current energy's noise. A jump skips at least one mark and must be resolved. `refused_ranks` records failed next-mark tests with finite drops. Each retained subspace includes **all** leading directions through the chosen rank, including any unmarked intermediate directions.
