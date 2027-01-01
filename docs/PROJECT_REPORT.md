# spo-tools — Project Report

**Repository:** `spo-tools` (`vrpsgd` Python package)
**Paper:** *From Theory to Trading: A Comparative Study of Variance-Reduced Proximal Stochastic Gradient Algorithms for Real-Time S&P 500 Sparse Portfolio Optimisation* (`docs/thesis.pdf`, University of Bristol MATH30009, 2026)
**Authors:** Christopher Soo, Chloe Wong, Keyaan Miah, Zoya Li
**Supervisor:** Prof. Christophe Andrieu
**Report scope:** the thesis mathematics, the production codebase, and the thesis experiments, plus the points where the paper and implementation diverge.

---

## 1. Executive summary

`spo-tools` is the production rewrite of the code accompanying a University of Bristol
undergraduate dissertation on sparse portfolio optimisation. Both the dissertation and
the repository study the same optimisation problem:

> Choose long-only, fully invested portfolio weights \(w\) that minimise a mean-variance
> risk/return objective plus an \(L_1\) sparsity penalty, subject to the simplex
> constraint.

The repository provides:

- `vrpsgd`, a typed Python package implementing four proximal stochastic optimisers:
  **SPGD**, **Prox-SVRG**, **Prox-SARAH**, and **Prox-STORM**.
- An objective module supporting both the thesis-derived **covariance** form and the
  legacy **second-moment** form used by the original dissertation script.
- Soft-thresholding and a **sparsity-preserving simplex projection**.
- A Yahoo Finance data loader with log-return computation and parquet disk caching.
- A FastAPI service with `/optimize`, `/compare`, `/returns`, `/health`, `/metrics`,
  rate limiting, CORS, and Prometheus metrics.
- A CLI (`vrpsgd optimize ...`), Docker/Docker Compose packaging, GitHub Actions CI
  (ruff, mypy, pytest + coverage, Docker build), and unit/API tests.

The dissertation contributes the mathematical framework (utility-based objective,
convexity/smoothness arguments, convergence proofs, proximal operators, and
sparsity-preserving projection) and the empirical study on 100 S&P 500 assets over
2,799 trading days, including in-sample comparisons, walk-forward out-of-sample
backtests, statistical significance tests, and \(\lambda\) sensitivity analysis.

**Important distinction:** the thesis experiments were produced by the original
monolithic script (`sparse portfolio optimization.py`), not by this package. The thesis
also proves results for Prox-SAGA, which is **not implemented** in this repository, and
the thesis's Chapter 2 uses a CRRA power-utility objective while Chapter 5 and this
package formulate a mean-variance objective. Section 8 catalogues these discrepancies.

---

## 2. Repository layout

```
spo-tools/
├── README.md
├── CHANGELOG.md
├── LICENSE (MIT)
├── pyproject.toml            # package metadata, deps, pytest/ruff/mypy config
├── Dockerfile                # python:3.11-slim, uvicorn on $PORT, healthcheck
├── docker-compose.yml        # API service + cached parquet volume
├── .github/workflows/ci.yml  # ruff, mypy, pytest, Docker build
├── docs/
│   ├── thesis.pdf            # source dissertation
│   └── PROJECT_REPORT.md     # this report
├── scripts/
│   └── README.md             # placeholder for experiment regeneration scripts
├── src/vrpsgd/
│   ├── __init__.py           # version 0.1.0, public exports, REGISTRY
│   ├── objective.py          # ObjectiveConfig, objective, gradients, sparsity
│   ├── proximal.py           # soft_threshold, project_simplex(_sparse)
│   ├── data.py               # yfinance prices -> log returns + cache
│   ├── metrics.py            # Prometheus counters/histograms
│   ├── cli.py                # `vrpsgd optimize ...`
│   ├── optimizers/
│   │   ├── base.py           # shared interface, result/history dataclasses
│   │   ├── spgd.py
│   │   ├── prox_svrg.py
│   │   ├── prox_sarah.py
│   │   └── prox_storm.py
│   └── api/
│       ├── main.py           # FastAPI app and endpoints
│       └── schemas.py        # Pydantic request/response models
└── tests/
    ├── test_objective.py     # finite-difference gradient check, hand objective
    ├── test_proximal.py      # soft-threshold and simplex projection tests
    ├── test_optimizers.py    # validity, convergence, determinism, SVRG/SARAH vs SPGD
    └── test_api.py           # endpoint, validation, error, returns tests
```

Package configuration:

- Python `>=3.11`
- Runtime dependencies: `numpy`, `pandas`, `yfinance`, `pyarrow`, `fastapi`,
  `uvicorn[standard]`, `pydantic`, `prometheus-client`, `slowapi`
- Dev dependencies: `pytest`, `pytest-cov`, `httpx`, `ruff`, `mypy`
- Pytest defaults: `--cov=vrpsgd --cov-report=term-missing`
- Ruff: line length 120, rules `E,F,I,UP,B`
- Mypy: `python_version = 3.12`, `ignore_missing_imports = true`

---

## 3. The mathematics of the paper

### 3.1 Two objective formulations appear in the dissertation

#### 3.1.1 Chapter 2: sparse CRRA power utility

Chapter 2 motivates the problem from expected utility with constant relative risk
aversion (CRRA). With \(T\) return scenarios, asset returns \(R_t \in \mathbb{R}^N\),
and portfolio weights \(w\) (the paper sometimes writes \(W\)), the empirical utility is

$$
\widehat U(W)
= \frac{1}{T}\sum_{t=1}^{T} u_t(W) - \lambda \|W\|_1,
\qquad
u_t(W) =
\begin{cases}
\dfrac{(1 + R_t^\top W)^{1-\gamma}}{1-\gamma}, & \gamma \ne 1,\\[6pt]
\ln(1 + R_t^\top W), & \gamma = 1.
\end{cases}
$$

The paper converts maximisation of \(\widehat U\) into minimisation of
\(F(W) = f(W) + g(W)\), where

$$
f(W) = \frac{1}{T}\sum_{t=1}^{T} \tilde u_t(W)
= -\frac{1}{T}\sum_{t=1}^{T} u_t(W),
\qquad
g(W) = \lambda \|W\|_1 = \lambda \sum_{i=0}^{k} |w_i|.
$$

Here \(f\) is the smooth empirical negative utility and \(g\) is the non-smooth convex
\(L_1\) regulariser. The paper argues that \(f\) is \(\mu\)-strongly convex and
\(L\)-smooth while \(g\) is convex (but not strongly convex).

#### 3.1.2 Chapter 5 and the implementation: mean-variance

Chapter 5 specialises the application to a Markowitz mean-variance objective:

$$
\min_{w} \; f(w) + \lambda \|w\|_1,
\qquad
f(w) = \frac{1}{2} w^\top \Sigma w - \gamma \mu^\top w,
$$

with

$$
\mu = \mathbb{E}[r], \qquad
\Sigma = \operatorname{Cov}(r),
\qquad
\sum_{i=1}^{n} w_i = 1, \quad w_i \ge 0.
$$

Equivalently, as a sample average over \(T\) historical return vectors
\(r_t \in \mathbb{R}^n\), the thesis writes

$$
f(w) = \frac{1}{T}\sum_{t=1}^{T} f_t(w),
\qquad
f_t(w) = \frac{1}{2}(r_t^\top w)^2 - \gamma\, r_t^\top w.
$$

The stochastic gradient for day \(t\) is therefore

$$
\nabla f_t(w) = \bigl(r_t^\top w - \gamma\bigr) r_t,
$$

and the full gradient is \(\nabla f(w) = \frac{1}{T}\sum_{t=1}^T \nabla f_t(w)\).

> **Subtle but important point:** the expression
> \(f_t(w)=\tfrac12(r_t^\top w)^2-\gamma r_t^\top w\) is the
> **second-moment** form \(\frac12 w^\top(\frac1T R^\top R)w - \gamma \mu^\top w\).
> It is not equal to the covariance mean-variance objective
> \(\frac12 w^\top \Sigma w - \gamma \mu^\top w\), because
> \(\frac1T R^\top R = \Sigma + \mu\mu^\top\).
> This discrepancy is documented in the repository README and is the reason the code
> offers both `mode="covariance"` and `mode="second_moment"`.

In the covariance form, with centred returns \(\tilde r_t = r_t - \mu\),

$$
f(w) = \frac{1}{2T}\sum_{t=1}^{T} (\tilde r_t^\top w)^2 - \gamma \mu^\top w,
$$

so the per-sample stochastic gradient implemented in `objective.py` is

$$
g_t(w) = (r_t - \mu)\bigl((r_t - \mu)^\top w\bigr) - \gamma \mu,
$$

and the full gradient is

$$
\nabla f(w) = \frac{1}{T}\sum_{t=1}^{T} (r_t-\mu)(r_t-\mu)^\top w - \gamma\mu.
$$

### 3.2 Risk-aversion interpretation

The paper writes portfolio mean and variance as
\(\mu_p = \mu^\top w\) and \(\sigma_p^2 = w^\top \Sigma w\), so

$$
f(w) = \frac{1}{2}\sigma_p^2 - \gamma \mu_p.
$$

Holding the objective constant gives the marginal trade-off

$$
d\mu_p = \frac{1}{2\gamma}\, d\sigma_p^2.
$$

Thus, in the covariance formulation, larger \(\gamma\) puts more weight on expected
return relative to variance (a less risk-averse / more return-seeking investor).
The paper's prose in Chapters 2 and 5 is not fully consistent on the direction of this
sign convention, and the legacy second-moment implementation reverses the effective
behaviour (see Section 8).

### 3.3 Convexity, strong convexity, and smoothness arguments

The thesis presents \(g(W)=\lambda\|W\|_1\) as convex (with strong-convexity
parameter \(\nu=0\)) using the triangle inequality coordinate-wise, and gives a
counterexample to strict convexity on \((1,0)\) and \((2,0)\).

For the CRRA smooth part in Section 2.9, let

$$
h_t(W) = 1 + R_t^\top W,
\qquad
f(W) = \frac{1}{T}\sum_{t=1}^T u(h_t(W)).
$$

With \(u''(x)>0\) (for the negative-utility case, \(\gamma>0\)), the gradient and
Hessian are

$$
\nabla u_t(W) = u'(h_t(W)) R_t,
$$

$$
\nabla^2 f(W)
= \frac{1}{T}\sum_{t=1}^{T} u''(h_t(W)) R_t R_t^\top
= \frac{1}{T}\sum_{t=1}^{T} c_t(W) R_t R_t^\top.
$$

Assuming weights lie in a bounded set where \(c_t(W)=u''(h_t(W)) \in [c_{\min}, c_{\max}]\)
with \(c_{\min}>0\), and assuming the data matrix \(C=\frac1T\sum_t R_t R_t^\top\)
is positive definite with smallest eigenvalue \(\lambda_{\min}(C)>0\), the paper
obtains

$$
\nabla^2 f(W) \succeq c_{\min} C,
\qquad
\mu = c_{\min}\lambda_{\min}(C) > 0.
$$

For smoothness, using the spectral norm bound
\(\|R_tR_t^\top\|_2 = \|R_t\|_2^2 \le R_{\max}^2\),

$$
\|\nabla^2 f(W)\|_2
\le \frac{1}{T}\sum_{t=1}^{T} c_{\max} R_{\max}^2
= c_{\max} R_{\max}^2 =: L.
$$

Hence \(f\) is \(L\)-smooth and \(\mu\)-strongly convex under the stated bounded-set
and data-rank assumptions. (Both \(c_{\min}\) and \(L\) depend on the bounded domain
for \(W\); in the high-dimensional, ill-conditioned portfolio setting \(\mu\) can be
very small.)

### 3.4 Proximal operator and sparsity

For a composite objective \(F(x)=f(x)+g(x)\) with \(f\) smooth and \(g\) convex
non-smooth, the proximal gradient step is

$$
x_{k+1} = \operatorname{prox}_{\eta_k g}\bigl(x_k - \eta_k \nabla f(x_k)\bigr),
$$

where

$$
\operatorname{prox}_{\eta g}(y)
= \arg\min_x \left\{ g(x) + \frac{1}{2\eta}\|x-y\|_2^2 \right\}.
$$

For \(g(x)=\lambda\|x\|_1\), the proximal operator is elementwise
soft-thresholding:

$$
\operatorname{prox}_{\eta\lambda\|\cdot\|_1}(v)_i
= \operatorname{sign}(v_i)\max(|v_i|-\eta\lambda, 0).
$$

In the portfolio setting this corresponds to shrinking weights toward zero and
setting small weights exactly to zero.

The thesis also imposes the simplex constraint

$$
\Delta = \left\{ w \in \mathbb{R}^n : \mathbf{1}^\top w = 1,\; w \ge 0 \right\},
$$

and projects onto it after each proximal step:

$$
\Pi_\Delta(v) = \arg\min_{w \in \Delta} \frac{1}{2}\|w-v\|_2^2.
$$

Using Duchi et al.'s sort-and-threshold algorithm,

$$
\Pi_\Delta(v)_i = \max(v_i - \theta, 0),
\qquad
\theta = \frac{1}{\rho}\left(\sum_{j=1}^{\rho} u_j - 1\right),
$$

where \(u_1 \ge \dots \ge u_n\) are sorted components of \(v\) and \(\rho\) is the
largest index satisfying \(u_\rho + \frac{1}{\rho}(1-\sum_{j=1}^{\rho}u_j) > 0\).
The cost is \(O(n\log n)\).

**Sparsity-preserving modification:** standard simplex projection can move mass back
onto entries that soft-thresholding zeroed, undoing the \(L_1\) sparsity effect. The
thesis and code define the support \(S=\{i:w_i>0\}\) and project only within \(S\):

$$
\Pi_\Delta^{\text{sparse}}(w)_i =
\begin{cases}
\Pi_\Delta(w_S)_i, & i \in S,\\
0, & i \notin S,
\end{cases}
$$

returning the uniform portfolio if \(S\) is empty.

### 3.5 Algorithms

The paper uses **ascent** notation on a utility \(U\), while the code uses the
equivalent **descent** form on \(f(w)+\lambda\|w\|_1\). The mathematical content is
the same after sign changes.

#### SPGD (stochastic proximal gradient, baseline)

$$
w_{k+1} = \operatorname{prox}_{\eta_k\lambda\|\cdot\|_1\text{ + simplex}}\bigl(w_k - \eta_k g_{i_k}(w_k)\bigr),
\qquad
\eta_k = \frac{\eta_0}{\sqrt{1+k}},
$$

with \(i_k\) sampled uniformly from \(\{1,\dots,T\}\). The paper notes this
diminishing schedule is slow (sub-linear \(O(1/\sqrt{k})\) in the convex/SC setting)
and uses \(\eta_0=0.001\) in the thesis experiments; the repo default is `eta0=0.005`.

The thesis proves in Theorem 3.3.1 that with \(\eta_k = 2/(\mu(t+1))\) and
strong concavity/assumptions, expected squared distance decays as

$$
\mathbb{E}\bigl[\|x_k-x^*\|^2\bigr] \le \frac{4C}{\mu^2 t}.
$$

A recursive sketch: use the proximal characteristic inequality and unbiasedness
\(\mathbb{E}[g_k]=\nabla F(x_k)\) to get

$$
\mathbb{E}\|x_{k+1}-x^*\|^2
\le (1-\eta_k\mu)\mathbb{E}\|x_k-x^*\|^2 + \eta_k^2 G^2,
$$

then substitute the step size and apply induction.

#### Prox-SVRG (anchor-and-correct)

At the start of each outer epoch, with snapshot \(\tilde x\), compute the full gradient

$$
\tilde v = \nabla f(\tilde x) = \frac{1}{T}\sum_{i=1}^{T} \nabla f_i(\tilde x).
$$

For \(m\) inner iterations (default \(m=T\), one epoch) sample \(i_k\) and form

$$
v_k = \nabla f_{i_k}(x_k) - \nabla f_{i_k}(\tilde x) + \tilde v,
$$

then update

$$
x_{k+1} = \operatorname{prox}_{\eta\lambda\|\cdot\|_1\text{ + simplex}}
\bigl(x_k - \eta v_k\bigr).
$$

The estimator is unbiased and its variance shrinks as \(x_k\to\tilde x\). The thesis
states the contraction factor

$$
\rho = \frac{1}{\mu\eta(1-4L\eta)m} + \frac{4L^2\eta}{\mu(1-4L\eta)},
$$

requiring \(\eta < 1/(4L)\) and \(\rho<1\) for linear convergence
\(\mathbb{E}\|x_{k+1}-x^*\|^2 \le \rho \mathbb{E}\|x_k-x^*\|^2\).
The proof uses non-expansiveness of the proximal operator and the variance bound

$$
\mathbb{E}_k\|v_k-\nabla f(x^*)\|^2
\le 4L^2\bigl(\|x_{k-1}-x^*\|^2+\|\tilde x-x^*\|^2\bigr).
$$

The paper quotes overall SFO complexity \(O((n+\kappa)\log(1/\epsilon))\) for
\(\mu\)-strongly convex problems (and Table 2.1 gives
\(O((n+\sqrt{\kappa})\log(1/\epsilon))\) in the accelerated row; the prose is
inconsistent between \((n+\kappa)\) and \((n+\sqrt\kappa)\), see Section 8).

#### Prox-SARAH (recursive biased low-variance estimator)

At each outer epoch compute \(v_0=\nabla f(\tilde x)\) and take one full-gradient
step. For inner iterations \(k=1,\dots,m-1\), sample \(i_k\) and update

$$
v_k = v_{k-1} + \nabla f_{i_k}(x_k) - \nabla f_{i_k}(x_{k-1}),
$$

$$
x_{k+1} = \operatorname{prox}_{\eta\lambda\|\cdot\|_1\text{ + simplex}}
\bigl(x_k - \eta v_k\bigr).
$$

The paper presents a general Prox-SARAH with mixing parameter \(\gamma\in(0,1]\)
and mini-batch \(B_k\); the repo implements the single-sample, \(\gamma=1\) variant.
The key estimation-error lemma is

$$
\mathbb{E}\|v_k-\nabla f(x_k)\|^2
\le \left(1-\frac{1}{b}\right)\mathbb{E}\|v_{k-1}-\nabla f(x_{k-1})\|^2
+ \frac{L^2}{b}\mathbb{E}\|x_k-x_{k-1}\|^2.
$$

The ascent lemma is

$$
U(x_{k+1}) \ge U(x_k)
+ \left(\frac{1}{\gamma\eta}-\frac{L}{2}\right)\|x_{k+1}-x_k\|^2
- \frac{\gamma\eta}{2}\|v_k-\nabla f(x_k)\|^2.
$$

With \(\eta\) small enough that
\(\omega := \left(\frac{1}{\gamma\eta}-\frac{L}{2}\right)
- \frac{\gamma\eta L^2}{2} > 0\), summing over inner and outer loops yields

$$
\sum_{s=1}^{S}\sum_{t=0}^{m-1}
\mathbb{E}\|x_{k+1}-x_k\|^2
\le \frac{1}{\omega}\bigl(F^*-F_0\bigr),
$$

so movements and gradient error vanish, i.e. the method reaches a stationary point.
The paper also states a complexity \(O(d(n+\kappa\log(1/\epsilon)))\).

#### Prox-SAGA (paper only, not implemented here)

The paper describes Prox-SAGA with a gradient memory table \(U_i\) per data point:

$$
v_k = \nabla f_{i_k}(x_k) - U_{i_k} + \frac{1}{n}\sum_{i=1}^{n} U_i,
\qquad
x_{k+1} = \operatorname{prox}_{\eta\lambda\|\cdot\|_1}(x_k-\eta v_k),
$$

then updates \(U_{i_k}\leftarrow \nabla f_{i_k}(x_k)\) and the running average.
The thesis proves linear convergence for \(\eta\le 1/(3L)\) with Lyapunov function

$$
T^k = \|x^k-x^*\|^2 + \frac{1}{3Ln}\sum_{i=1}^{n}\|U_i^k-\nabla f_i(x^*)\|^2,
$$

giving

$$
\mathbb{E}[T^k] \le \left(1-\min\left\{\frac{1}{3n},\frac{\mu}{8L}\right\}\right)^k T^0.
$$

Despite being in the thesis, Prox-SAGA is **absent** from `src/vrpsgd/optimizers/`
and from the experimental comparison.

#### Prox-STORM (momentum-based recursive estimator, no periodic full gradient)

The thesis only names Prox-STORM in the experiment chapter (citing Cutkosky and
Orabona, 2019); the repository implements momentum-based recursive variance
reduction:

$$
d_k = \nabla f_{i_k}(w_k) + (1-\alpha)\bigl(d_{k-1} - \nabla f_{i_k}(w_{k-1})\bigr),
$$

initialised with \(d_0 = \nabla f_{i_0}(w_0)\), and updates

$$
w_{k+1} = \operatorname{prox}_{\eta\lambda\|\cdot\|_1\text{ + simplex}}
\bigl(w_k - \eta d_k\bigr).
$$

Default \(\alpha=0.1\), \(\eta=0.005\). Unlike SVRG/SARAH there are no full-gradient
epochs; the estimator continuously mixes new stochastic gradients with the previous
direction.

#### Accelerated variants (background only)

Chapter 2 also surveys Acc-Prox-SVRG (Nitanda, 2014) and a universal linear-coupling
acceleration framework (Driggs et al., 2019):

$$
x_{k+1} = \tau_k z_k + (1-\tau_k)y_k,
\quad
z_{k+1} = \operatorname{prox}_{\gamma_k g}\bigl(z_k-\gamma_k\tilde\nabla_{k+1}\bigr),
\quad
y_{k+1} = \tau_k z_{k+1} + (1-\tau_k)y_k,
$$

claiming improved condition-number dependence \(\sqrt{\kappa}\) and \(O(1/k^2)\)
convex rate. These are discussed but **not implemented** in the repository.

### 3.6 Paper convergence-rate summary

| Algorithm | Gradient type | Strongly convex rate | SFO complexity to \(\epsilon\) |
|---|---|---|---|
| PGD | full / deterministic | linear \(O(\rho^k)\) | \(O(n\kappa\log(1/\epsilon))\) |
| SPGD | stochastic, noisy | sub-linear \(O(1/k)\) | \(O(1/(\mu\epsilon))\) |
| Prox-SVRG | variance-reduced | linear \(O(\rho^k)\) | \(O((n+\kappa)\log(1/\epsilon))\) |
| Accelerated VR | VR + momentum | accelerated linear | \(O((n+n\sqrt{\kappa})\log(1/\epsilon))\) |

Notation: \(\kappa=L/\mu\) is the condition number, \(n\) is dataset size, \(k\) is
iteration count, \(L\) smoothness, \(\mu\) strong convexity. (The thesis's Table 2.1
and prose differ in how \(\sqrt{\kappa}\) appears; treat the table as a high-level
summary rather than a precise theorem statement.)

### 3.7 Complexity and hyperparameter analysis in the paper

| Method | Time complexity (paper) | Space | Suggested hyperparameters |
|---|---|---|---|
| Gradient Ascent | \(O(nd\kappa\log(1/\epsilon))\) | \(O(d)\) | BB/backtracking; \(\epsilon\) small, \(\rho\sim 2^{-p}\) |
| Proximal GA | \(O(nd\kappa\log(1/\epsilon)T_p)\) | \(O(dT_p)\) | constant step \(1/L\) or backtracking; \(\lambda\) via CV |
| Stochastic GA | \(O(d/\epsilon)\) | \(O(1)\) | diminishing \(\eta_k\) with \(\sum\eta_k=\infty,\ \sum\eta_k^2<\infty\) |
| Prox-SVRG | \(O((m+n)d)\) per epoch; \(O(d(1+nm)/\epsilon)\) overall | \(O(1)\) | \(\eta=\Theta(1/L)\), \(m=n\) |
| Prox-SAGA | \(O(d(n+\log(1/\epsilon)))\) | \(O(nd)\) | \(\eta\le 1/(3L)\), initialise table with full gradient |
| Prox-SARAH | \(O(d(n+\kappa\log(1/\epsilon)))\) | \(O(d)\) | \(\eta=\Theta(1/L)\), \(m=\kappa\) |
| Prox-STORM | not analysed in thesis | — | \(\alpha=0.1\) in experiments |

The paper's step-size recommendation for SPGD also notes
\(\eta_0 < 1/(4L_{\max})\) where \(L_{\max}=\max_i L_i\).

---

## 4. Code implementation

### 4.1 Package entry points (`src/vrpsgd/__init__.py`)

Exports `ObjectiveConfig`, `SPGD`, `ProxSVRG`, `ProxSARAH`, `ProxSTORM`, `REGISTRY`,
and `__version__ = "0.1.0"`. `REGISTRY` maps API/CLI names to classes:

```python
REGISTRY = {
    "spgd": SPGD,
    "prox-svrg": ProxSVRG,
    "prox-sarah": ProxSARAH,
    "prox-storm": ProxSTORM,
}
```

### 4.2 Objective and gradients (`objective.py`)

`ObjectiveConfig` is a frozen dataclass with:

- `gamma: float = 2.0` — risk-aversion parameter
- `lam: float = 0.01` — L1 regularisation strength
- `mode: Literal["covariance", "second_moment"] = "covariance"`

Core implementation:

```python
def _quad_term(R, mode):
    if mode == "covariance":
        return R - R.mean(axis=0, keepdims=True)
    return R  # legacy second-moment behaviour

def stochastic_gradient(w, r_t, mu, cfg):
    if cfg.mode == "covariance":
        centred = r_t - mu
        return centred * centred.dot(w) - cfg.gamma * mu
    return (r_t.dot(w) - cfg.gamma) * r_t

def full_gradient(w, R, cfg):
    mu = R.mean(axis=0)
    Q = _quad_term(R, cfg.mode)
    Qw = Q.dot(w)
    quad_grad = Q.T.dot(Qw) / len(R)
    return quad_grad - cfg.gamma * mu

def objective(w, R, cfg):
    mu = R.mean(axis=0)
    Q = _quad_term(R, cfg.mode)
    Qw = Q.dot(w)
    f = 0.5 * float(np.mean(Qw ** 2)) - cfg.gamma * float(mu.dot(w))
    return f + cfg.lam * float(np.linalg.norm(w, 1))

def sparsity(w, tol=1e-6):
    return int(np.sum(np.abs(w) < tol))
```

Modes:

- `covariance`: uses centred returns \(R-\bar R\), so the quadratic term is
  \(\frac{1}{2T}\|\bigl(R-\bar R\bigr)w\|_2^2\), the thesis-correct sample covariance
  risk term.
- `second_moment`: uses raw returns \(R\), giving \(\frac{1}{2T}\|Rw\|_2^2\), the
  original dissertation script's behaviour.

The stochastic gradient in each mode matches the corresponding full gradient in
expectation (the `covariance` mode includes the \(-\gamma\mu\) term in both).

### 4.3 Proximal operators (`proximal.py`)

```python
def soft_threshold(v, threshold):
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)

def project_simplex(w):
    n = w.shape[0]
    u = np.sort(w)[::-1]
    cumsum = np.cumsum(u)
    idx = np.arange(1, n + 1)
    cond = u + (1.0 - cumsum) / idx > 0
    if not np.any(cond):
        return np.full(n, 1.0 / n)  # defensive, mathematically unreachable
    rho = np.max(np.where(cond)[0])
    theta = (cumsum[rho] - 1.0) / (rho + 1.0)
    return np.maximum(w - theta, 0.0)

def project_simplex_sparse(w):
    support = w > 0
    if not np.any(support):
        return np.full(w.shape[0], 1.0 / w.shape[0])
    out = np.zeros_like(w)
    out[support] = project_simplex(w[support])
    return out
```

Note that `project_simplex_sparse` is the crucial implementation of the thesis's
sparsity-preserving projection: only positive coordinates are projected, and zeros
stay zero. If all entries are non-positive, it falls back to uniform.

### 4.4 Shared optimizer interface (`optimizers/base.py`)

- `OptimizationHistory`: records per-iteration `objective`, `sparsity`, and
  `elapsed_seconds` (logged every `log_every` steps, default 1).
- `OptimizationResult`: holds `weights`, `history`, `algorithm`, `n_iterations`,
  `wall_time_seconds`; exposes `n_nonzero` and `as_dict()` for API serialisation.
- `ProximalStochasticOptimizer`: abstract base with `fit(R, T_max=5000)`, seeding via
  `np.random.RandomState(seed)`, initialisation at uniform weights \(1/n\), logging of
  the **full composite objective** \(f(w)+\lambda\|w\|_1\) using all \(R\) (not just the
  stochastic estimate), and the common proximal step:

```python
@staticmethod
def _prox_step(w, v, eta, lam):
    z = soft_threshold(w - eta * v, eta * lam)
    return project_simplex_sparse(z)
```

`fit` returns `OptimizationResult` with wall-clock timing around `_run`. Determinism
for a fixed seed is guaranteed by the per-instance `RandomState`.

### 4.5 Optimizer implementations

#### SPGD (`optimizers/spgd.py`)

```python
def _run(self, R, T_max, rng):
    T, n = R.shape
    w = self._init_weights(n)
    mu = R.mean(axis=0)
    history = OptimizationHistory()
    t0 = time.perf_counter()
    for k in range(T_max):
        eta_k = self.eta0 / np.sqrt(1.0 + k)
        i = rng.randint(T)
        g = stochastic_gradient(w, R[i], mu, self.cfg)
        w = self._prox_step(w, g, eta_k, self.cfg.lam)
        self._log(history, w, R, t0, k)
    return w, history, T_max
```

Default `eta0=0.005`.

#### Prox-SVRG (`optimizers/prox_svrg.py`)

```python
m = self.inner_loop_len or T
while total_iters < T_max:
    x_snap = w.copy()
    grad_snap_full = full_gradient(x_snap, R, self.cfg)
    for _ in range(m):
        if total_iters >= T_max:
            break
        i = rng.randint(T)
        g_w = stochastic_gradient(w, R[i], mu, self.cfg)
        g_snap = stochastic_gradient(x_snap, R[i], mu, self.cfg)
        v = g_w - g_snap + grad_snap_full
        w = self._prox_step(w, v, self.eta, self.cfg.lam)
        total_iters += 1
        self._log(history, w, R, t0, total_iters)
```

Default `eta=0.005`; `inner_loop_len=None` means one full pass (`m=T`). The loop
stops at `T_max`, so the thesis's 2,799-iteration epoch boundary corresponds to
`T_max=2799` with `m=2799` (i.e. one epoch) — see Section 5.

#### Prox-SARAH (`optimizers/prox_sarah.py`)

```python
while total_iters < T_max:
    v = full_gradient(w, R, self.cfg)
    w_prev = w.copy()
    w = self._prox_step(w, v, self.eta, self.cfg.lam)
    total_iters += 1
    self._log(history, w, R, t0, total_iters)
    for _ in range(m - 1):
        if total_iters >= T_max:
            break
        i = rng.randint(T)
        g_new = stochastic_gradient(w, R[i], mu, self.cfg)
        g_old = stochastic_gradient(w_prev, R[i], mu, self.cfg)
        v = v + (g_new - g_old)
        w_prev = w.copy()
        w = self._prox_step(w, v, self.eta, self.cfg.lam)
        total_iters += 1
        self._log(history, w, R, t0, total_iters)
```

Default `eta=0.005`. The first step of each epoch uses the full gradient; remaining
inner steps recursively update `v`. Note the implementation does not perform the
paper's optional averaging of inner iterates at the epoch boundary (it uses the last
iterate), though the thesis Algorithm 9 also sets \(\tilde x^{s+1}=x^s_m\).

#### Prox-STORM (`optimizers/prox_storm.py`)

```python
i0 = rng.randint(T)
d = stochastic_gradient(w, R[i0], mu, self.cfg)
w_prev = w.copy()
w = self._prox_step(w, d, self.eta, self.cfg.lam)
self._log(history, w, R, t0, 0)
for k in range(1, T_max):
    i = rng.randint(T)
    g_new = stochastic_gradient(w, R[i], mu, self.cfg)
    g_old = stochastic_gradient(w_prev, R[i], mu, self.cfg)
    d = g_new + (1.0 - self.alpha) * (d - g_old)
    w_prev = w.copy()
    w = self._prox_step(w, d, self.eta, self.cfg.lam)
    self._log(history, w, R, t0, k)
```

Default `eta=0.005`, `alpha=0.1`. Note for `T_max=1` the loop still takes the
initial step and returns `T_max` iterations; logging starts at `k=0`. This is a
minor edge-case difference from the other optimisers, whose iteration counts are
`T_max` including step 0/1 as logged.

### 4.6 Data pipeline (`data.py`)

- `CACHE_DIR = ~/.cache/vrpsgd`
- Cache key: `sha256("|".join(sorted(tickers)) + f"|{start}|{end}")[:16]`, stored as
  `<key>.parquet`.
- `fetch_prices(tickers, start, end, use_cache=True)`:
  - imports `yfinance` lazily;
  - calls `yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)`;
  - extracts `raw["Close"]` for the multi-index or `raw[["Close"]]` for a single
    ticker; drops all-NaN rows; writes parquet if caching enabled.
- `prices_to_log_returns(prices)` computes
  \(\log(P_t/P_{t-1})\) via `np.log(prices / prices.shift(1)).dropna(how="any")`.
- `load_return_matrix(...)` returns `(T×n float64 ndarray, column names)`.
- `load_dated_returns(...)` returns the date-indexed DataFrame; used by `/returns`
  so downstream services (e.g. `spo-web` drift detection) share the same aligned data
  source.

No raw data files are committed to the repository; the thesis's S&P 500 ticker list
and CSVs are not included.

### 4.7 API (`api/main.py`, `api/schemas.py`)

FastAPI app title “VR-PSGD Sparse Portfolio Optimiser”, version `0.1.0`.

Endpoints:

| Method | Path | Limit | Description |
|---|---|---|---|
| GET | `/` | none | Service banner (`service`, `docs`, `health`) |
| GET | `/health` | none | `{"status": "ok", "version": "0.1.0"}` |
| GET | `/metrics` | none | Prometheus exposition format |
| POST | `/optimize` | 20/min/IP | Run one algorithm on one ticker/date request |
| POST | `/compare` | 5/min/IP | Run all four algorithms on the same data |
| POST | `/returns` | 30/min/IP | Date-aligned log returns (JSON rows) |

`OptimizeRequest` fields:

- `tickers: list[str]` (min 2)
- `start: date`, `end: date`
- `algorithm: Literal["spgd","prox-svrg","prox-sarah","prox-storm"]` default
  `prox-svrg`
- `gamma: float = 2.0`
- `lam: float = 0.01` (`ge=0`)
- `t_max: int = 3000` (`10 <= t_max <= 50000`)
- `seed: int = 42`

`OptimizeResponse` fields: `algorithm`, `weights` (`[{ticker, weight}]`), `n_assets`,
`n_nonzero`, `sparsity_pct`, `final_objective`, `n_iterations`, `wall_time_seconds`.

`ReturnsRequest`: `tickers` (min 1), `start`, `end`.
`ReturnsResponse`: `rows: [{date, returnsByTicker}]` in chronological order.

Important API behaviour:

- Data-load failures on `/optimize` become HTTP 502 with detail; on `/returns` also
  502.
- Fewer than 30 trading days after alignment/cleaning -> HTTP 422 on `/optimize`;
  empty return frame -> 422 on `/returns`.
- Unknown algorithm names are rejected by Pydantic literal validation (422).
- `_run_single` records Prometheus counters/histograms for statuses `ok`,
  `data_error`, `insufficient_data`, `optimizer_error`.
- `/compare` iterates over `REGISTRY` order (`spgd`, `prox-svrg`, `prox-sarah`,
  `prox-storm`) and returns their responses.
- CORS is open (`allow_origins=["*"]`, GET/POST, any headers) for the public demo.
- Rate limiting uses `slowapi` with client IP key and the per-endpoint limits above.

Prometheus metrics in `metrics.py`:

- `vrpsgd_requests_total{endpoint,algorithm,status}` (Counter)
- `vrpsgd_request_latency_seconds{endpoint,algorithm}` (Histogram; includes data
  fetch + optimisation)
- `vrpsgd_optimization_wall_time_seconds{algorithm}` (Histogram; optimisation only)

Minor naming note: the Python variable `OPTIMIZATION_ITERATIONS` is actually a
histogram of wall-clock seconds, not an iteration counter; the metric name is
`vrpsgd_optimization_wall_time_seconds`.

### 4.8 CLI (`cli.py`)

Command:

```bash
vrpsgd optimize AAPL MSFT GOOGL AMZN NVDA --start 2020-01-01 --end 2025-01-01
```

Arguments:

- positional tickers (one or more)
- `--start`, `--end` required
- `--algorithm {spgd,prox-svrg,prox-sarah,prox-storm,all}` default `all`
- `--gamma 2.0`, `--lam 0.01`, `--t-max 3000`, `--seed 42`

It loads the return matrix, prints `T trading days x n assets`, runs each selected
optimizer, prints objective, non-zero count, wall time, and the top five holdings with
weight > 1e-6.

### 4.9 Deployment, CI, and tests

**Dockerfile**: `python:3.11-slim` base; installs package from `pyproject.toml` and
`src`; runtime stage exposes 8000, healthcheck calls `/health` via `urllib` on
`$PORT`, and starts `uvicorn vrpsgd.api.main:app --host 0.0.0.0 --port ${PORT:-8000}`.

**docker-compose.yml**: builds the image, maps 8000:8000, mounts a named volume
`vrpsgd-cache` at `/root/.cache/vrpsgd` so Yahoo downloads persist.

**CI** (`.github/workflows/ci.yml`): on push to `main` and PRs, matrix Python 3.11
and 3.12; installs `.[dev]`; runs `ruff check .`, `mypy src/vrpsgd`, `pytest`
(with coverage); then a Docker build job.

**Test suite**:

- `tests/test_objective.py`
  - finite-difference check of `full_gradient` against numerical differentiation of
    the smooth objective for both `covariance` and `second_moment` modes, with
    `lam=0` to isolate the smooth part;
  - hand-computed objective check on a tiny 2-asset, 3-day example;
  - sparsity counting test.
- `tests/test_proximal.py`
  - soft-thresholding values and zero-threshold identity;
  - simplex projection validity across 10 seeds, fixed point on uniform weights,
    all-negative input;
  - sparse projection preserves zeros and falls back to uniform when all zero.
- `tests/test_optimizers.py`
  - for every algorithm in `REGISTRY`: output shape, non-negativity, sum to 1;
  - decreases objective from uniform start;
  - deterministic given seed;
  - regression test that Prox-SVRG and Prox-SARAH reach objective <= SPGD after 400
    iterations on a deterministic synthetic 400×12 dataset (asset 0 has mean shift
    +0.003, noise std 0.01).
- `tests/test_api.py`
  - monkeypatches data loaders with deterministic synthetic returns;
  - checks `/health`, `/`, `/optimize` valid portfolio and sum-to-1, unknown
    algorithm 422, `/compare` returns all four algorithms, `/returns` date-aligned
    chronological rows, empty tickers 422, upstream failure 502.

Tests use synthetic data only; no network calls in tests. **Note:** the README
claims ~85% coverage, but no coverage number is stored in the repository; run
`pytest` to regenerate.

### 4.10 Public deployment (README)

Reference deployment: single Docker service on SnapDeploy free tier (512 MB RAM /
0.25 vCPU, ARM64 Fargate), built from the Dockerfile on pushes to `main`. The free
container sleeps after 15 minutes idle and cold-starts in roughly 60–90 seconds on
the next request; `/health` responds in well under a second once warm. Public URL in
README: `https://spo-tools.containers.snapdeploy.app` with `/docs`, `/redoc`, and
`/health`.

---

## 5. Experiments in the dissertation

### 5.1 Data and software setup

- **Universe:** 100 S&P 500 constituent stocks (the report says “100 samples”/100
  assets; the exact ticker list is not in this repo).
- **Period:** 2015–2026, 2,799 trading days after cleaning.
- **Source:** Yahoo Finance S&P 500 equity data (2025), accessed via the `yfinance`
  Python library.
- **Preprocessing:** data download, log-return computation, correlation analysis,
  descriptive statistics, missing-value detection, extreme-return detection, and
  forward-filling; CSV outputs generated by the original pipeline.
- **Environment:** MacBook Pro (Apple silicon), Python 3.14, NumPy; original code in
  `sparse portfolio optimization.py`.
- **Mean pairwise correlation** across the 100×100 return correlation matrix:
  approximately 0.3375 (computed over 4,950 unique pairs).

### 5.2 Experimental protocol and hyperparameters

Algorithms compared:

1. **SPGD** (Duchi and Singer, 2009) — diminishing step
   \(\eta_k = \eta_0/\sqrt{1+k}\), with reported \(\eta_0=0.001\) in the experiment
   hyperparameter list (also written \(\eta_k=0.001/\sqrt{1+k}\)); default constant
   step in code is 0.005.
2. **Prox-SVRG** (Xiao and Zhang, 2014) — anchor-and-correct.
3. **Prox-SARAH** (Pham et al., 2019) — recursive variance reduction.
4. **Prox-STORM** (Cutkosky and Orabona, 2019) — momentum-based recursive estimator.

Hyperparameters:

- L1 regularisation \(\lambda = 0.01\)
- Risk aversion \(\gamma = 2.0\)
- Step size \(\eta = 0.005\) (constant for SVRG/SARAH/STORM)
- Inner loop length \(m = T = 2{,}799\) for SVRG/SARAH
- STORM momentum parameter \(\alpha = 0.1\)
- Maximum iterations \(T_{\max} = 5{,}000\)
- Random seed 42

Evaluation metrics:

1. final objective \(f(w)+\lambda\|w\|_1\)
2. number of non-zero weights / sparsity %
3. annualised expected return and volatility
4. annualised Sharpe ratio
5. wall-clock computation time

### 5.3 In-sample convergence and performance

**Table 6.1 — In-sample comparison** (\(\lambda=0.01, \gamma=2.0, \eta=0.005,
T_{\max}=5{,}000\)):

| Algorithm | Final objective | Non-zero | Sparsity | Time (s) | Ann. return | Ann. vol | Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPGD | 0.009112 | 100 | 0.0% | 0.247 | 12.03% | 18.34% | 0.656 |
| Prox-SVRG | 0.008654 | 89 | 11.0% | 0.140 | 17.99% | 20.26% | 0.888 |
| Prox-SARAH | 0.008653 | 89 | 11.0% | 0.136 | 18.00% | 20.27% | 0.888 |
| Prox-STORM | 0.008719 | 92 | 8.0% | 0.251 | 17.13% | 19.77% | 0.866 |

Findings:

- All variance-reduced methods achieved lower final objective than SPGD (~5%
  reduction); SVRG and SARAH nearly identical (0.008654 vs 0.008653).
- SVRG/SARAH produced 89/100 non-zero holdings (11% sparsity); STORM 92/100 (8%);
  SPGD retained all 100.
- SVRG/SARAH had heavily concentrated portfolios and far higher in-sample Sharpe
  (0.888) than SPGD (0.656) and the 1/N benchmark (0.639); they also had higher
  volatility (~20.3% vs 18.3%) and higher return (~18.0% vs 12.0%).
- Wall time: SARAH 0.136 s, SVRG 0.140 s, SPGD 0.247 s, STORM 0.251 s. SVRG/SARAH
  are ~45% faster because they stop at the epoch boundary (2,799 iterations) rather
  than 5,000. Per-iteration cost was ~4.9e-5 s (STORM 5.1e-5 s).

**Table 6.2 — Convergence speed**:

| Algorithm | Structure | Total iterations | 0.1% conv. iteration | Per-iter cost (s) | Wall time (s) |
|---|---|---:|---:|---:|---:|
| SPGD | Continuous | 5,000 | 1,258 | 4.9e-5 | 0.243 |
| Prox-SVRG | Epoch (m=2,799) | 2,799 | 2,730 | 4.9e-5 | 0.137 |
| Prox-SARAH | Epoch (m=2,799) | 2,799 | 2,730 | 4.9e-5 | 0.137 |
| Prox-STORM | Continuous | 5,000 | 3,536 | 5.1e-5 | 0.253 |

SPGD stabilises earliest but at a worse objective; STORM converges slowest on the
0.1% threshold but keeps improving over 5,000 iterations. SVRG/SARAH terminate at
the epoch boundary after one pass.

### 5.4 Portfolio weight structure

**Table 6.3 — Concentration statistics**:

| Algorithm | Max weight (asset) | Min non-zero weight | Std weights | HHI | Effective N = 1/HHI |
|---|---|---:|---:|---:|---:|
| SPGD | 0.0121 (AXON) | 0.0082 | 0.0007 | 0.0100 | 99.6 |
| Prox-SVRG | 0.0381 (AMD) | 0.0005 | 0.0078 | 0.0161 | 61.9 |
| Prox-SARAH | 0.0381 (AMD) | 0.0005 | 0.0078 | 0.0162 | 61.9 |
| Prox-STORM | 0.0496 (AXON) | 0.00004 | 0.0099 | 0.0198 | 50.5 |

- SPGD is nearly uniform (HHI ≈ 1/100, effective N 99.6).
- SVRG/SARAH hold 89 assets with effective N 61.9; STORM 92 assets with effective N
  50.5.
- Top SVRG holdings: AMD 3.81%, AVGO 3.34%, ANET 3.09%, CVNA 2.77%, AXON 2.38%,
  AMAT 2.37%, CDNS 2.35%, BLDR 2.31%, AMZN 2.23%, APH 2.14% (mostly technology /
  semiconductors).
- Excluded SVRG assets: 11 assets with low/negative Sharpe, high idiosyncratic
  volatility, or high correlation with retained assets.

### 5.5 Walk-forward out-of-sample backtesting

Methodology:

1. Training window: 252 trading days.
2. Test window: 63 trading days.
3. Window step: 63 days (non-overlapping tests).
4. \(T_{\max}=2{,}000\) per window.
5. Approximately 40 windows across the full sample.
6. Benchmark: 1/N (equal-weight) portfolio, no training.

**Table 6.4 — Average OOS performance across 40 windows**:

| Algorithm | Avg OOS Sharpe | Avg OOS return | Avg OOS vol | Avg max drawdown | Avg non-zero |
|---|---:|---:|---:|---:|---:|
| 1/N | 1.512 | 13.07% | 15.97% | — | 100 |
| SPGD | 1.520 | 13.20% | 15.95% | -7.37% | 100 |
| Prox-SVRG | 1.448 | 17.58% | 19.78% | -8.85% | 65 |
| Prox-SARAH | 1.448 | 17.58% | 19.78% | -8.85% | 65 |
| Prox-STORM | 1.349 | 17.11% | 20.09% | -9.00% | 73 |

Findings:

- **Sharpe ranking reverses out-of-sample:** SPGD 1.520 > 1/N 1.512 > SVRG/SARAH
  1.448 > STORM 1.349. The paper interprets SPGD's gradient noise as implicit
  regularisation keeping weights near uniform (Hardt, Recht, Singer, 2016).
- **Return ranking favours sparse portfolios:** SVRG/SARAH 17.58%, STORM 17.11%,
  SPGD 13.20%, 1/N 13.07%, at the cost of higher volatility and deeper drawdowns.
- **Average non-zero holdings out-of-sample:** SVRG/SARAH 65, STORM 73, SPGD/1/N 100.

**Table 6.5 — Cumulative wealth over ~10-year backtest**:

| Algorithm | Cumulative wealth factor | Total return |
|---|---:|---:|
| SPGD | 3.16 | 216% |
| Prox-SVRG | 4.53 | 353% |
| Prox-SARAH | 4.53 | 353% |
| Prox-STORM | 4.26 | 326% |
| 1/N (figure) | — | 211% |

Sparse SVRG/SARAH deliver 353% cumulative return vs 216% for SPGD and 211% for 1/N,
with higher risk.

**Table 6.6 — Market stages**:

| Period | Windows | SPGD avg Sharpe | Prox-SVRG avg Sharpe | Prox-STORM avg Sharpe |
|---|---|---:|---:|---:|
| 2015–2020 | 1–20 | 2.055 | 1.785 | 1.713 |
| 2020–2026 | 21–40 | 0.986 | 1.111 | 0.985 |

SPGD dominated pre-2020; SVRG slightly beat SPGD in 2020–2026 (pandemic / rate-hike
volatility); STORM underperformed SPGD in the later period. Overall, 32 of 40 test
windows had positive Sharpe; the best window was the 12th (SPGD), the worst was
STORM with Sharpe -2.9.

### 5.6 Statistical significance

Tests on paired OOS Sharpe ratios across 40 windows (two-sided, 5% level):

- paired t-test on mean difference;
- Wilcoxon signed-rank test on median difference (no normality assumption).

**Table 6.7 — Pairwise tests**:

| Comparison | t-stat | p (t) | W-stat | p (W) |
|---|---:|---:|---:|---:|
| SPGD vs Prox-SVRG | 0.576 | 0.568 | 367 | 0.572 |
| SPGD vs Prox-STORM | 1.260 | 0.215 | 308 | 0.174 |
| Prox-SVRG vs Prox-SARAH | -0.635 | 0.529 | 387 | 0.765 |
| Prox-SVRG vs Prox-STORM | 2.397 | 0.021* | 254 | 0.036* |
| SPGD vs 1/N | 0.466 | 0.644 | 348 | 0.413 |
| Prox-SVRG vs 1/N | -0.456 | 0.651 | 371 | 0.609 |

Only Prox-SVRG vs Prox-STORM is statistically significant; SVRG/SARAH are
indistinguishable. No method significantly beats 1/N on OOS Sharpe.

**Table 6.8 — Power analysis** (\(n=40, \alpha=0.05\), power 0.80):

| Algorithm | Mean OOS Sharpe | Std OOS Sharpe | Min detectable diff |
|---|---:|---:|---:|
| SPGD | 1.520 | 1.998 | 0.885 |
| Prox-SVRG | 1.448 | 1.769 | 0.783 |
| Prox-SARAH | 1.448 | 1.769 | 0.783 |
| Prox-STORM | 1.349 | 1.752 | 0.776 |
| 1/N | 1.512 | 2.025 | 0.897 |
| Average | 1.458 | 1.862 | 0.825 |

Minimum detectable difference formula:
\(\delta_{\min}=(z_{\alpha/2}+z_\beta)\sigma/\sqrt{n}\), with \(z_{\alpha/2}=1.960\),
\(z_\beta=0.842\). Observed pairwise mean differences (0.01–0.17) are much smaller
than the ~0.83 detectable difference, so most tests lack power.

### 5.7 Lambda sensitivity

Prox-SVRG with \(\eta=0.005\) across \(\lambda\):

**Table 6.9**:

| \(\lambda\) | Final objective | Non-zero | Sparsity | Sharpe | Convergence iters |
|---:|---:|---:|---:|---:|---:|
| 0.001 | -0.000346 | 89 | 11.0% | 0.888 | 2,799 |
| 0.005 | 0.003654 | 89 | 11.0% | 0.888 | 2,799 |
| 0.01 | 0.008654 | 89 | 11.0% | 0.888 | 2,799 |
| 0.02 | 0.018654 | 89 | 11.0% | 0.888 | 2,799 |
| 0.05 | 0.048654 | 89 | 11.0% | 0.888 | 2,799 |
| 0.1 | 0.098653 | 88 | 12.0% | 0.888 | 2,799 |

Sparsity is essentially insensitive to \(\lambda\) in this range because the effective
shrinkage is \(\eta\lambda\): even at \(\lambda=0.1\), \(\eta\lambda=0.0005\) is small
relative to typical weights (which are around 0.01 for 100 assets). Sparsity is driven
mainly by step size \(\eta\), gradient magnitudes, and the sparsity-preserving simplex
projection locking in zeros once formed; the paper chooses \(\lambda=0.01\).

### 5.8 Discussion, limitations, and future work (thesis)

Key discussion points:

- Theory predicts linear convergence for VR methods and sub-linear \(O(1/\sqrt{T})\)
  for SPGD; in-sample results match (VR achieves lower objective and smoother
  epoch-based trajectories).
- Sparse portfolios reduce holdings by 27–35% on average out-of-sample in the
  backtest, with potential transaction-cost savings not modelled.
- High mean pairwise correlation (~0.3375) makes \(L_1\) regularisation
  especially useful for shrinking redundant positions and mitigating covariance
  estimation error.
- SPGD's higher OOS Sharpe is attributed to implicit regularisation from gradient
  noise; sparse methods trade Sharpe for higher cumulative return and lower asset
  count.
- Standard simplex projection can reintroduce mass into zeroed weights, so the
  sparsity-preserving support-restricted projection is essential.

Limitations listed:

1. Only 100 S&P 500 assets sampled; sparsity rate (~11% in-sample) might change with
   larger \(N\)/\(T\).
2. Fixed 252/63 walk-forward windows ignore adaptive regime shifts (e.g. COVID,
   rate hikes).
3. No transaction costs, commissions, bid–ask spreads, or slippage; no turnover
   penalty.
4. Hyperparameters \((\gamma,\lambda,\eta)\) fixed by default, not cross-validated.
5. Portfolio log return approximated as \(w^\top r\) instead of
   \(\log\bigl(\sum_i w_i e^{r_i}\bigr)\).

Future work: expand to 500 assets; realistic trading costs/slippage/turnover;
adaptive risk aversion; additional baselines (ADMM, coordinate descent,
interior-point); correct portfolio log-return formula.

The thesis also has a code appendix (Appendix A) describing scripts that generated
the tables (in-sample comparison, walk-forward aggregation, statistical tests, lambda
grid), but those scripts are **not in this repository**; `scripts/` only contains a
README placeholder. The appendix also records author responsibilities: Christopher
Soo (abstract, algorithm selection, Chapter 4, project lead), Chloe Wong (Chapter 1,
Chapter 3, editor), Keyaan Miah (Chapter 2, parts of Chapters 7–8 and 6, code
appendix), Zoya Li (application theory, majority of Chapter 6, main coder).

---

## 6. Using and reproducing with this repository

### 6.1 Install and test

```bash
git clone https://github.com/chrisbsoo/spo-tools.git
cd spo-tools
pip install -e ".[dev]"
pytest
```

Optional quality checks matching CI:

```bash
ruff check .
mypy src/vrpsgd
docker build -t vrpsgd:ci .
```

### 6.2 Library usage

```python
from vrpsgd import ObjectiveConfig, REGISTRY
from vrpsgd.data import load_return_matrix

R, tickers = load_return_matrix(
    ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
    "2020-01-01", "2025-01-01",
)
cfg = ObjectiveConfig(gamma=2.0, lam=0.01, mode="covariance")
result = REGISTRY["prox-svrg"](cfg, seed=42).fit(R, T_max=3000)
print(result.as_dict())
```

To reproduce the thesis's legacy numbers exactly, use `mode="second_moment"` and the
thesis hyperparameters (`eta=0.005`, `lambda=0.01`, `gamma=2.0`, `T_max=5000`,
`seed=42`, SVRG/SARAH `inner_loop_len=T`), while noting the original script's
`eta0=0.001` for SPGD versus this package's default `eta0=0.005`.

### 6.3 Run the service locally

```bash
uvicorn vrpsgd.api.main:app --reload
# Swagger UI: http://localhost:8000/docs
```

Or with Docker:

```bash
docker compose up --build
curl -X POST http://localhost:8000/optimize \
  -H "Content-Type: application/json" \
  -d '{
        "tickers": ["AAPL","MSFT","GOOGL","AMZN","NVDA","JPM","XOM","KO"],
        "start": "2020-01-01",
        "end": "2025-01-01",
        "algorithm": "prox-svrg",
        "gamma": 2.0,
        "lam": 0.01
      }'
```

Compare all algorithms on one dataset:

```bash
curl -X POST http://localhost:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"tickers":["AAPL","MSFT","GOOGL"],"start":"2020-01-01","end":"2025-01-01"}'
```

Fetch date-aligned log returns:

```bash
curl -X POST http://localhost:8000/returns \
  -H "Content-Type: application/json" \
  -d '{"tickers":["AAPL","MSFT"],"start":"2024-01-01","end":"2024-03-01"}'
```

CLI:

```bash
vrpsgd optimize AAPL MSFT GOOGL AMZN NVDA --start 2020-01-01 --end 2025-01-01
```

---

## 7. What the repository adds and changes relative to the thesis

From README, CHANGELOG, and source inspection:

1. **Packaging and architecture:** monolithic ~700-line thesis script rewritten into a
   typed package with a shared `ProximalStochasticOptimizer` base class, uniform
   history/result objects, and per-algorithm modules.
2. **Default objective fixed to true covariance:** thesis Chapter 5 derives
   \(f(w)=\frac12 w^\top\Sigma w-\gamma\mu^\top w\) using covariance
   \(\Sigma=\operatorname{Cov}(R)\). The original script used
   \(R^\top R/T\) (second moment, equivalent to covariance only for zero-mean returns).
   The package defaults to `mode="covariance"` and preserves the legacy behaviour as
   `mode="second_moment"`.
3. **Sign convention on \(\gamma\):** with the legacy second-moment objective,
   increasing \(\gamma\) in the code's update pushes toward more return-seeking
   portfolios, contrary to a “risk-aversion” comment; with the corrected covariance
   objective, \(\gamma\) behaves as the mean-variance derivation documents.
4. **Sparsity-preserving simplex projection retained:** `project_simplex_sparse`
   restricts projection to the current positive support, matching the thesis's
   Chapter 5 modification so soft-thresholded zeros are not revived.
5. **Tests and CI:** added finite-difference gradient verification (the key check that
   catches silent gradient bugs), proximal operator tests, optimizer contract and
   determinism tests, a synthetic regression test asserting SVRG/SARAH beat SPGD, and
   API tests. Added GitHub Actions for ruff, mypy, pytest + coverage, Docker build.
6. **Service layer:** FastAPI endpoints with Pydantic validation, data caching, rate
   limiting, Prometheus metrics, CORS, `/returns` for downstream drift detection, CLI,
   Docker/Docker Compose, and SnapDeploy hosting notes. The thesis itself only had
   scripts producing CSVs/tables.
7. **New `/returns` endpoint and metrics/rate limiting** were added after initial
   repository migration (commits documented in CHANGELOG).
8. **Hosting migration:** README/CHANGELOG record migration from Render free plan to
   SnapDeploy free Docker tier (512 MB RAM / 0.25 vCPU, sleep after 15 min idle,
   60–90 s cold start), Dockerfile honours platform `PORT`.

Known limitations carried over (CHANGELOG): no transaction-cost/turnover penalty, no
cross-validated hyperparameters for \(\gamma,\lambda,\eta\), portfolio return
approximated by \(w^\top r\) rather than the exact log portfolio return.

---

## 8. Discrepancies, caveats, and open items

A careful cross-read of `docs/thesis.pdf` and the code reveals the following:

1. **CRRA utility (Ch. 2) vs mean-variance (Ch. 5 & code).** The abstract and
   Chapters 2–3 derive and prove properties for a CRRA power-utility objective
   \(-\frac1T\sum (1+R_t^\top W)^{1-\gamma}/(1-\gamma)-\lambda\|W\|_1\), but the
   applications chapter and the implemented `vrpsgd` package use a mean-variance
   quadratic objective. The strong-convexity proof in Section 2.9 is for the CRRA
   form, not the quadratic form implemented in code.
2. **Covariance vs second moment.** The thesis Chapter 5 writes
   \(f_t(w)=\frac12(r_t^\top w)^2-\gamma r_t^\top w\), which is a second-moment
   objective, while stating covariance \(\Sigma\). The repository's default fixes
   this to true covariance and preserves the legacy second-moment mode.
3. **Sign of \(\gamma\) / risk-aversion narrative.** The second-moment update
   \( (r_t^\top w-\gamma)r_t\) corresponds to maximising return and penalising an
   uncentred second moment; the sign convention and “larger \(\gamma\) = more
   risk-averse” narrative are inconsistent across the thesis, and the legacy script
   behaves differently from the covariance objective.
4. **Ascent vs descent and concavity notation.** Chapters 2–4 use utility
   maximisation and strong concavity in places, while Chapter 5 and code minimise
   \(f(w)+\lambda\|w\|_1\) with convexity. The mathematical content is equivalent
   up to sign, but the paper mixes both conventions.
5. **Prox-SAGA is proved but not implemented or experimented with.** Chapter 3.6
   and Chapter 4.2.4 cover Prox-SAGA; the experiments compare SPGD, SVRG, SARAH, and
   STORM; the repository implements those four and not SAGA.
6. **Prox-STORM theory is absent from the thesis.** It appears only as an
   experimental baseline; the repository implements a standard momentum-based
   recursive estimator but the thesis provides no convergence proof or complexity
   analysis for it.
7. **Accelerated methods are background only.** Acc-Prox-SVRG and linear-coupling
   acceleration are described in Chapter 2 but not implemented.
8. **Rate/complexity inconsistencies.** Table 2.1 lists SPGD strong-convex rate
   \(O(1/k)\) and complexity \(O(1/(\mu\epsilon))\), while the text sometimes says
   \(O(1/\sqrt{k})\); Prox-SVRG complexity is written \(O((n+\kappa)\log(1/\epsilon))\)
   in the text and \(O((n+\sqrt\kappa)\log(1/\epsilon))\) in the table's accelerated
   row; the Prox-SARAH proof has notation slips (e.g. \(\le 1/(L\sqrt{m})\) vs the
   theorem's \(\eta<2/(L(1+\sqrt{1+4\gamma^2}))\)); the SVRG contraction
   \(\rho\) proof in the thesis is a sketch with loose constants. These should be
   treated as motivation rather than exact formal guarantees.
9. **Experiment reproducibility gaps:** the original script, exact 100 ticker list,
   CSV data, and table-generation scripts are not committed here (`scripts/` is a
   placeholder). The thesis reports Python 3.14 and a different SPGD \(\eta_0\)
   (`0.001`) from the package default (`0.005`). The repo's tests use synthetic data
   and do not reproduce the thesis tables.
10. **README coverage claim:** README says tests cover ~85%, but no coverage report
    is stored; verify by running `pytest`.
11. **Minor code notes:** `metrics.OPTIMIZATION_ITERATIONS` is a histogram of wall
    time despite its variable name; `project_simplex` has a mathematically
    unreachable fallback kept defensively; the thesis's SVRG Algorithm 1 averages
    inner iterates at epoch end while the repo (and thesis Algorithm 9 for SARAH)
    returns the last iterate; `prox_storm` logs its initial step at iteration 0 and
    returns `T_max` iterations, a slight bookkeeping difference from other loops.
12. **Potential mathematical caveat in code vs theorem:** Prox-SVRG/SARAH in the
    repo use the **same** proximal mapping (`soft_threshold` then
    `project_simplex_sparse`) rather than a pure \(\operatorname{prox}_{\eta\lambda\|\cdot\|_1}\);
    the composition of soft-threshold and support-restricted simplex projection is a
    practical constrained variant not proved in the thesis. The empirical results and
    tests rely on this variant.

---

## 9. Quick reference: code ↔ thesis mapping

| Thesis concept | Code location | Notes |
|---|---|---|
| Mean-variance objective \(f(w)+\lambda\|w\|_1\) | `objective.py:objective` | default covariance; legacy second moment available |
| Stochastic gradient day \(t\) | `objective.py:stochastic_gradient` | covariance and second-moment formulas |
| Full gradient over \(T\) | `objective.py:full_gradient` | used by SVRG/SARAH snapshots |
| Soft-thresholding | `proximal.py:soft_threshold` | exact \(L_1\) prox |
| Duchi simplex projection | `proximal.py:project_simplex` | \(O(n\log n)\) |
| Sparsity-preserving projection | `proximal.py:project_simplex_sparse` | support-restricted |
| SPGD | `optimizers/spgd.py` | diminishing \(\eta_k=\eta_0/\sqrt{1+k}\) |
| Prox-SVRG | `optimizers/prox_svrg.py` | full-gradient epoch anchor + correction |
| Prox-SARAH | `optimizers/prox_sarah.py` | recursive estimator with per-epoch full start |
| Prox-STORM | `optimizers/prox_storm.py` | momentum recursive estimator, no full gradient |
| Prox-SAGA | — | thesis only, not in repo |
| Accelerated VR | — | thesis background only |
| Hyperparameters | `ObjectiveConfig`, optimizer constructors | defaults in docstrings/code |
| Data download + log returns | `data.py` | Yahoo Finance, parquet cache |
| Experiment tables | thesis Chapter 6 | original script not in repo |
| Serving / API | `api/main.py`, `api/schemas.py` | `/optimize`, `/compare`, `/returns`, `/health`, `/metrics` |
| Monitoring | `metrics.py` | Prometheus counters/histograms |
| CLI | `cli.py` | `vrpsgd optimize ...` |
| Tests | `tests/` | synthetic data, no network |
| CI / packaging | `pyproject.toml`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | Python 3.11/3.12, ruff, mypy, pytest, Docker build |

---

*This report was generated from the repository contents (`README.md`,
`CHANGELOG.md`, source, tests, CI/Docker config) and `docs/thesis.pdf` (including
Chapters 2–8 and Appendix A). It is intended as an onboarding and reference document;
for exact theorem statements consult the PDF, and for exact behaviour consult the
source/test code.*
