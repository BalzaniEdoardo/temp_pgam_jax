"""Linearized REML score for PQL smoothing-parameter selection (JAX).

Mirrors _pql_gcv.py but minimises the negative restricted marginal
log-likelihood instead of GCV.  Fully JIT-compilable.

REML objective (to minimise):

    reml(rho) = 0.5 * RSS_reml
              + 0.5 * log|X'TX' + S_lam|
              - 0.5 * log|S_lam|_+

where  RSS_reml = ||y||^2 - ||y1||^2 = y'(I - A)y
       y1       = U1^T Q^T y
       A        = Q U1 U1^T Q^T   (smoother matrix)

Note: A is NOT idempotent for penalised regression, so
||y - Ay||^2 (GCV numerator) ≠ y'(I-A)y (REML RSS).

Numerical stability — log|S_lam|_+ and gradient:
    S_lam = Σ lam_j S_j is positive semi-definite.  The Wood (2017) §6.6
    projection algorithm finds a basis where S_lam is diagonal in its
    range.  In JAX this reduces to a single jnp.linalg.eigh call: the
    eigendecomposition S_lam = U diag(d) U^T naturally separates range
    (d > 0) from null space (d ≈ 0), exactly replicating the action of
    the original iterative algorithm without any dynamic shapes.

    Concretely:
        log|S_lam|_+          = Σ_{k: d_k > 0} log(d_k)
        tr(S_lam^+ S_j)       = Σ_k d_inv_k (U^T S_j U)_{kk}
    where d_inv_k = 1/d_k if d_k > 0, else 0.

    Both are computed by vectorised einsum on fixed-shape arrays.

Gradient formulae (d/d rho_j, rho_j = log lam_j):

    d RSS_reml / d rho_j          = lam_j * y1^T Mj y1
    d log|X'TX'+S_lam| / d rho_j  = lam_j * tr(Mj)
    d log|S_lam|_+     / d rho_j  = lam_j * tr(S_lam^+ S_j)

where Mj = (D^{-1} V^T) Sj (V D^{-1}).

References
----------
Wood, S.N. (2017) Generalized Additive Models, §6.5–6.6.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from . import penalty_utils
from ._pql_gcv import _vmap_symm_mult, _vmap_trace, _vmap_where


# ---------------------------------------------------------------------------
# JAX: REML value + states (one SVD, shared with backward pass)
# ---------------------------------------------------------------------------

@partial(
    jax.jit,
    static_argnames=(
        "positive_mon_func",
        "apply_identifiability_columns",
        "apply_identifiability",
    ),
)
def _compute_reml_and_states(
    regularization_strength: Any,
    penalty_tree: Any,
    X,
    Q,
    R,
    y,
    positive_mon_func: Callable = jnp.exp,
    apply_identifiability_columns: Callable | None = None,
    apply_identifiability: Callable | None = None,
):
    # ---- SVD machinery (identical to GCV) ---------------------------------
    sqrt_penalty = penalty_utils.tree_compute_sqrt_penalty(
        penalty_tree,
        regularization_strength,
        shift_by=0,
        positive_mon_func=positive_mon_func,
        apply_identifiability=apply_identifiability_columns,
    )
    sqrt_penalty = jnp.hstack((jnp.zeros((sqrt_penalty.shape[0], 1)), sqrt_penalty))

    n_obs = X.shape[0]
    U, s, V_T = jnp.linalg.svd(jnp.vstack((R, sqrt_penalty)), full_matrices=False)

    low_vals = s < jnp.finfo(jnp.float32).eps * s.max()
    s   = jnp.where(low_vals, 0.0, s)
    U   = _vmap_where(low_vals, 0, U)
    V_T = _vmap_where(low_vals, 0, V_T.T).T

    U1    = U[: R.shape[0]]
    y_col = y[:n_obs].reshape(n_obs, -1)
    y1    = U1.T @ (Q.T @ y_col)                        # (k, 1)

    # ---- REML-specific quantities -----------------------------------------

    # RSS_reml = y'(I-A)y = ||y||^2 - ||U1^T Q^T y||^2
    RSS_reml = jnp.sum(y_col ** 2) - jnp.sum(y1 ** 2)

    # log|X'TX' + S_lam| = 2 Σ log(s_k)  [zeroed s_k contribute 0]
    safe_log_s = jnp.where(low_vals, 0.0, jnp.log(jnp.where(low_vals, 1.0, s)))
    log_det_XtXpSl = 2.0 * jnp.sum(safe_log_s)

    # ---- log|S_lam|_+ via eigendecomposition of S_lam --------------------
    # S_lam = Σ lam_j S_j built from penalty blocks (shift_by=1 for intercept).
    # eigh gives d, U_eig such that S_lam = U_eig diag(d) U_eig^T.
    # The Wood (2017) projection onto range(S_lam) is implicit:
    #   log|S_lam|_+ = Σ_{d_k > 0} log(d_k)
    # The intercept dimension (first block row/col = 0) contributes d ≈ 0
    # and is filtered by the threshold automatically.
    lams   = jtu.tree_map(positive_mon_func, regularization_strength)
    blocks = penalty_utils.compute_penalty_blocks(
        penalty_tree, apply_identifiability=apply_identifiability, shift_by=1
    )
    Slam = sum(
        jnp.sum(lam[:, None, None] * block, axis=0)
        for block, lam in zip(jtu.tree_leaves(blocks), jtu.tree_leaves(lams))
    )                                                    # (1+K, 1+K)

    d_slam, U_slam = jnp.linalg.eigh(Slam)
    threshold = jnp.finfo(jnp.float32).eps * d_slam.max()
    pos   = d_slam > threshold
    d_inv = jnp.where(pos, 1.0 / jnp.where(pos, d_slam, 1.0), 0.0)   # (1+K,)

    log_det_Sl = jnp.sum(
        jnp.where(pos, jnp.log(jnp.maximum(d_slam, threshold)), 0.0)
    )

    reml_val = 0.5 * RSS_reml + 0.5 * log_det_XtXpSl - 0.5 * log_det_Sl

    s_inv = jnp.where(low_vals, 0.0, 1.0 / jnp.where(low_vals, 1.0, s))

    return reml_val, n_obs, U1, V_T, Q, s_inv, U_slam, d_inv


# ---------------------------------------------------------------------------
# JAX: gradient from cached states (no SVD / eigh recomputation)
# ---------------------------------------------------------------------------

@partial(
    jax.jit,
    static_argnames=("positive_mon_func", "apply_identifiability"),
)
def _reml_grad_compute_from_states(
    regularization_strength,
    penalty_tree,
    y,
    n_obs,
    U1,
    V_T,
    Q,
    s_inv,
    U_slam,
    d_inv,
    positive_mon_func,
    apply_identifiability,
):
    y_col = y[:n_obs].reshape(n_obs, -1)
    y1    = U1.T @ (Q.T @ y_col)

    lams   = jtu.tree_map(positive_mon_func, regularization_strength)
    blocks = penalty_utils.compute_penalty_blocks(
        penalty_tree, apply_identifiability=apply_identifiability, shift_by=1
    )

    comp = V_T.T * s_inv                                 # (1+K, k)
    # Mj = D^{-1} V^T Sj V D^{-1},  shape (n_pen, k, k) per leaf
    M = jtu.tree_map(lambda x: _vmap_symm_mult(x, comp), blocks)

    # d RSS_reml / d rho_j = lam_j * y1^T Mj y1
    RSS_grad = jtu.tree_map(
        lambda m, lam: lam * _vmap_symm_mult(m, y1), M, lams
    )

    # d log|X'TX'+S_lam| / d rho_j = lam_j * tr(Mj)
    logdet_XtX_grad = jtu.tree_map(
        lambda m, lam: jnp.squeeze(lam * _vmap_trace(m)), M, lams
    )

    # d log|S_lam|_+ / d rho_j = lam_j * tr(S_lam^+ Sj)
    #
    # Using the eigendecomposition S_lam = U_slam diag(d) U_slam^T:
    #   tr(S_lam^+ Sj) = Σ_k d_inv_k * (U_slam^T Sj U_slam)_{kk}
    #
    # For leaf blocks of shape (n_pen, 1+K, 1+K):
    #   einsum "ik,pil,lk,k->p" contracts:
    #     i,l over (1+K); k over eigenvalues; p over penalty index.
    #   Result: [Σ_k d_inv_k (U^T block[p] U)_{kk}] for each p.
    logdet_Sl_grad = jtu.tree_map(
        lambda block, lam: lam * jnp.einsum(
            "ik,pil,lk,k->p", U_slam, block, U_slam, d_inv
        ),
        blocks,
        lams,
    )

    return jtu.tree_map(
        lambda rss_g, xxt_g, sl_g: 0.5 * rss_g + 0.5 * xxt_g - 0.5 * sl_g,
        RSS_grad,
        logdet_XtX_grad,
        logdet_Sl_grad,
    )


# ---------------------------------------------------------------------------
# Factory: REML with custom VJP (avoids SVD / eigh recomputation in backward)
# ---------------------------------------------------------------------------

def reml_compute_factory(
    positive_mon_func, apply_identifiability_columns, apply_identifiability
):
    """Return a REML objective function with an efficient custom VJP.

    Parameters
    ----------
    positive_mon_func :
        Monotonic map rho → lam (e.g. jnp.exp).
    apply_identifiability_columns :
        Drops the identifiability column from the rectangular sqrt-penalty
        (e.g. ``lambda x: x[..., :-1]``).
    apply_identifiability :
        Drops last row and column from square penalty matrices
        (e.g. ``lambda x: x[..., :-1, :-1]``).

    Returns
    -------
    _reml_compute : callable
        Signature: (regularization_strength, penalty_tree, X, Q, R, y)
        → scalar REML value.  Fully JIT-compilable.
        Differentiable w.r.t. regularization_strength.
    """

    @jax.custom_vjp
    def _reml_compute(
        regularization_strength,
        penalty_tree,
        X,
        Q,
        R,
        y,
    ):
        """Linearized REML score for PQL smoothing-parameter selection.

        Parameters
        ----------
        regularization_strength :
            Pytree of log-scale penalization strengths.
        penalty_tree :
            Pytree of penalty tensors (same structure).
        X : (n_obs, p)
            Whitened design matrix sqrt(W) X_orig.
        Q, R :
            Reduced QR factors of X.
        y : (n_obs,)
            Whitened pseudo-response sqrt(W) z.

        Returns
        -------
        float
            REML objective value (to minimise).
        """
        return _compute_reml_and_states(
            regularization_strength,
            penalty_tree,
            X,
            Q,
            R,
            y,
            positive_mon_func=positive_mon_func,
            apply_identifiability_columns=apply_identifiability_columns,
            apply_identifiability=apply_identifiability,
        )[0]

    def _reml_compute_fwd(regularization_strength, penalty_tree, X, Q, R, y):
        reml_val, n_obs, U1, V_T, Q_, s_inv, U_slam, d_inv = (
            _compute_reml_and_states(
                regularization_strength,
                penalty_tree,
                X,
                Q,
                R,
                y,
                positive_mon_func=positive_mon_func,
                apply_identifiability_columns=apply_identifiability_columns,
                apply_identifiability=apply_identifiability,
            )
        )
        return reml_val, (
            n_obs,
            U1,
            V_T,
            Q_,
            s_inv,
            U_slam,
            d_inv,
            regularization_strength,
            penalty_tree,
            X,
            Q,
            R,
            y,
        )

    def _reml_compute_bwd(res, reml_bar):
        (
            n_obs,
            U1,
            V_T,
            Q,
            s_inv,
            U_slam,
            d_inv,
            regularization_strength,
            penalty_tree,
            X,
            Q_,
            R,
            y,
        ) = res
        reml_grad = _reml_grad_compute_from_states(
            regularization_strength,
            penalty_tree,
            y,
            n_obs,
            U1,
            V_T,
            Q,
            s_inv,
            U_slam,
            d_inv,
            positive_mon_func,
            apply_identifiability,
        )
        return (jtu.tree_map(lambda g: reml_bar * g, reml_grad),) + (None,) * 5

    _reml_compute.defvjp(_reml_compute_fwd, _reml_compute_bwd)
    return _reml_compute
