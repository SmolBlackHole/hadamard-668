# Exact constructions

Parent: [Documentation index](README.md)

Construction and search are separate paths. An exact construction produces
sequences with `Q = 0` without invoking the heuristic solver. The pipeline
still checks the result against the same acceptance criteria as a solution
found by search.

## Contents

- [Exact constructions](#exact-constructions)
  - [Contents](#contents)
  - [Strategies](#strategies)
  - [Paley/Ito path](#paleyito-path)
  - [Historical product constructions](#historical-product-constructions)
    - [Recursive budget limitation](#recursive-budget-limitation)
  - [Verification](#verification)
  - [References](#references)

## Strategies

| `run.py` strategy | Behavior |
| --- | --- |
| `gs4` | Always uses heuristic search |
| `paley-ng` | Direct Paley/Ito construction or an input error |

`--order` accepts one or more matrix orders `4n`. Use `--runs` to repeat each
order with the selected strategy.

For `paley-ng`, a worker verifies the construction once per cached order.
It reuses the immutable sequences when producing further results for that order.

## Paley/Ito path

The implemented prime-field case applies exactly when

```math
n\gt 0,
\qquad
n \text{ is even},
\qquad
p=2n-1 \text{ is prime}.
```

`paley_ng_sequences(n)` deterministically constructs a negaperiodic Golay
pair `(a, b)` and returns the GS4 tuple

```math
(a,b,a,b).
```

The seed, initial state, and candidate budget have no effect on this path.
The regression tests cover `n = 52`, `p = 103`, yielding a Hadamard matrix
of order 208.

```bash
python run.py --strategy paley-ng --order 208 --no-output
```

The implementation supports only the prime case `p = 2n - 1`. General prime
powers are not implemented.

## Historical product constructions

Commit `cb3a4a1` contains the experimental Turyn product and Golay-2 doubling.
The historical `construct` strategy tried direct Paley/Ito, doubled a solution
from half the sequence length when possible, and otherwise ran GS4 search.

Let `(g, h)` be an ordinary Golay pair and `(c, d)` a suitable negaperiodic
pair. With

```math
g_+ = \frac{g+h}{2},
\qquad
g_- = \frac{g-h}{2}
```

The Turyn product computes

```math
e = c\otimes g_+ + d^R\otimes g_-,
```

```math
f = d\otimes g_+ - c^R\otimes g_-.
```

Golay-2 doubling applies the same factor to both pairs of a GS4 tuple. It uses
the fixed Golay pair

```math
g=(1,-1),
\qquad
h=(1,1).
```

The resulting GS4 solution has length `2n` for an input of length `n`.

### Recursive budget limitation

Each recursive call in the historical dispatcher received the full candidate
budget. When a base search failed and a search started at the original length,
the reported candidate count omitted the work of the failed base search.

## Verification

Every constructed tuple passes through `verify_candidate()`:

1. Check the shape and binary values.
2. Check all negaperiodic GS4 residual equations.
3. Build the full matrix of order `4n`.
4. Independently check row norms and pairwise orthogonality.

Only then does the pipeline mark the result as verified. See
[the mathematical model](mathematics.md) for the residual equations and
energy normalization.

## References

- N. A. Balonin and D. Z. Djokovic, *Negaperiodic Golay pairs and Hadamard
  matrices*, [arXiv:1508.00640](https://arxiv.org/abs/1508.00640)
