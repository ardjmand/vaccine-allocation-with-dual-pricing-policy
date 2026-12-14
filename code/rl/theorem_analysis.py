"""
Theorem-related quantities for the SIV mean-field model.

Provides ``compute_theorem_quantities(env)`` which returns the spectral
quantities and regime labels referenced in the manuscript theorems:

- ``rho_unvax = rho(beta' A delta'^{-1})``   (Theorem 1, part 3)
- ``rho_vax   = rho(gamma' A delta'^{-1})``  (Theorem 1, part 2)
- ``mu        = -s(gamma' A - delta')``      (Theorem 2, decay-rate cap)
- ``lambda_max_A``                            (Theorem 1, homogeneous case)
- ``p_threshold_g = (1/d_g) ln(eta/mu)``     (Theorem 2, per-group threshold)

These are stored in ``Problem.metadata`` at generation time so problem sets
can be stratified by stability regime or by whether the price threshold
is binding.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, eigsh


def compute_theorem_quantities(env):
    """
    Compute the theorem-related quantities for a single environment.

    Args:
        env: ``VaccineAllocationGymEnv`` (must already be reset so that
             ``env.sim_env`` has a built graph and group parameters).

    Returns:
        Dict of scalars / lists ready to merge into ``Problem.metadata``.
    """
    from params import (
        GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D,
    )

    sim_env = env.sim_env
    N = sim_env.N
    K = sim_env.K

    edge_index = sim_env.data.edge_index.cpu().numpy()
    if edge_index.size == 0:
        A = sp.csr_matrix((N, N), dtype=float)
    else:
        row, col = edge_index[0], edge_index[1]
        data = np.ones(row.shape[0], dtype=float)
        A = sp.coo_matrix((data, (row, col)), shape=(N, N)).tocsr()

    group_idx = sim_env.group_assignment.cpu().numpy()
    beta_g = sim_env.group_params[:, GROUP_PARAM_BETA].cpu().numpy()
    delta_g = sim_env.group_params[:, GROUP_PARAM_DELTA].cpu().numpy()
    gamma_g = sim_env.group_params[:, GROUP_PARAM_GAMMA].cpu().numpy()
    d_g = sim_env.group_params[:, GROUP_PARAM_D].cpu().numpy()

    beta_i = beta_g[group_idx]
    delta_i = delta_g[group_idx]
    gamma_i = gamma_g[group_idx]

    eta = float(sim_env.e)
    p_paid = float(sim_env.p_paid)

    GAMMA = sp.diags(gamma_i)
    BETA = sp.diags(beta_i)
    DELTA = sp.diags(delta_i)
    INVDELTA = sp.diags(1.0 / delta_i)

    rho_vax = _spectral_radius(GAMMA @ A @ INVDELTA)
    rho_unvax = _spectral_radius(BETA @ A @ INVDELTA)

    M_gamma = (GAMMA @ A) - DELTA
    spec_abscissa = _spectral_abscissa(M_gamma)
    mu = -spec_abscissa if spec_abscissa is not None else float("nan")

    A_sym = A.maximum(A.T).astype(float)
    lambda_max_A = _largest_eigsh(A_sym)

    if np.isfinite(mu) and mu > 0.0 and eta > mu:
        p_threshold_g = (1.0 / d_g) * np.log(eta / mu)
        threshold_exists = True
    else:
        p_threshold_g = np.full(K, np.nan)
        threshold_exists = False

    E_paid_g = eta * np.exp(-d_g * p_paid)
    E_free_g = np.full(K, eta)

    if np.isfinite(mu):
        infection_limited_g_paid = (E_paid_g > mu).tolist()
        infection_limited_g_free = (E_free_g > mu).tolist()
    else:
        infection_limited_g_paid = [False] * K
        infection_limited_g_free = [False] * K

    return {
        "rho_unvax": float(rho_unvax) if np.isfinite(rho_unvax) else float("nan"),
        "rho_vax": float(rho_vax) if np.isfinite(rho_vax) else float("nan"),
        "mu": float(mu),
        "lambda_max_A": float(lambda_max_A) if np.isfinite(lambda_max_A) else float("nan"),
        "p_threshold_g": p_threshold_g.tolist(),
        "E_paid_g": E_paid_g.tolist(),
        "E_free_g": E_free_g.tolist(),
        "threshold_exists": bool(threshold_exists),
        "eta": eta,
        "p_paid_value": p_paid,
        "eradication_guaranteed": bool(np.isfinite(rho_unvax) and rho_unvax < 1.0),
        "dfe_locally_stable": bool(np.isfinite(rho_vax) and rho_vax < 1.0),
        "infection_limited_g_paid": infection_limited_g_paid,
        "infection_limited_g_free": infection_limited_g_free,
        "beta_g": beta_g.tolist(),
        "delta_g": delta_g.tolist(),
        "gamma_g": gamma_g.tolist(),
        "d_g": d_g.tolist(),
    }


def _spectral_radius(M):
    """Largest |eigenvalue| of a sparse matrix, via ARPACK; fallback to dense."""
    n = M.shape[0]
    if n <= 1:
        return float(abs(M.toarray()).max()) if n == 1 else float("nan")
    try:
        eigvals = eigs(M.astype(float), k=1, which="LM", return_eigenvectors=False, maxiter=2000)
        return float(np.abs(eigvals[0]))
    except Exception:
        try:
            return float(np.max(np.abs(np.linalg.eigvals(M.toarray()))))
        except Exception:
            return float("nan")


def _spectral_abscissa(M):
    """Largest real part of any eigenvalue; ARPACK 'LR', fallback to dense."""
    n = M.shape[0]
    if n <= 1:
        return float(M.toarray()[0, 0]) if n == 1 else None
    try:
        eigvals = eigs(M.astype(float), k=1, which="LR", return_eigenvectors=False, maxiter=2000)
        return float(np.real(eigvals[0]))
    except Exception:
        try:
            return float(np.max(np.real(np.linalg.eigvals(M.toarray()))))
        except Exception:
            return None


def _largest_eigsh(A_sym):
    """Largest algebraic eigenvalue of a symmetric matrix."""
    n = A_sym.shape[0]
    if n <= 1:
        return float(A_sym.toarray()[0, 0]) if n == 1 else float("nan")
    try:
        eigvals = eigsh(A_sym, k=1, which="LA", return_eigenvectors=False, maxiter=2000)
        return float(eigvals[0])
    except Exception:
        try:
            return float(np.max(np.linalg.eigvalsh(A_sym.toarray())))
        except Exception:
            return float("nan")
