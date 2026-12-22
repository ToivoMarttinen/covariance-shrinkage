"""Covariance estimates and fully invested GMV portfolios.

The constant-correlation estimator follows Ledoit and Wolf (2004),
"Honey, I Shrunk the Sample Covariance Matrix." All empirical moments
in this implementation use the divisor T after demeaning.
"""
import numpy as np
from scipy.optimize import minimize


def centered_sample(returns):
    observations = np.asarray(returns, dtype=float)
    if observations.ndim != 2 or min(observations.shape) < 2:
        raise ValueError("Expected at least two dates and two securities.")
    if not np.isfinite(observations).all():
        raise ValueError("Covariance estimation requires complete finite returns.")
    centered = observations - observations.mean(axis=0)
    sample = centered.T @ centered / len(centered)
    if (np.ptp(observations, axis=0) == 0).any() or (np.diag(sample) <= 0).any():
        raise ValueError("Zero-variance series cannot enter constant-correlation estimation.")
    return centered, sample


def constant_correlation(returns):
    centered, sample = centered_sample(returns)
    periods, assets = centered.shape
    standard_deviations = np.sqrt(np.diag(sample))
    scales = np.outer(standard_deviations, standard_deviations)
    correlations = sample / scales
    average = float((correlations.sum() - assets) / (assets * (assets - 1)))
    target = average * scales
    np.fill_diagonal(target, np.diag(sample))

    squared = centered * centered
    variance_of_products = squared.T @ squared / periods - sample * sample
    pi_hat = float(variance_of_products.sum())
    cross_moments = (centered ** 3).T @ centered / periods
    theta = cross_moments - np.diag(sample)[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    ratios = standard_deviations[None, :] / standard_deviations[:, None]
    rho_hat = float(np.trace(variance_of_products) + average * np.sum(ratios * theta))
    gamma_hat = float(np.sum((sample - target) ** 2))
    # If S=F (always true with only two assets), the intensity has no effect.
    degenerate = np.linalg.norm(sample - target) <= (
        assets * np.finfo(float).eps * np.linalg.norm(sample)
    )
    intensity = 0.0 if degenerate else float(
        np.clip((pi_hat - rho_hat) / (periods * gamma_hat), 0.0, 1.0)
    )
    estimate = (1 - intensity) * sample + intensity * target
    return {
        "sample": sample, "target": target, "shrunk": estimate,
        "intensity": intensity, "average_correlation": average,
        "pi": pi_hat, "rho": rho_hat, "gamma": gamma_hat,
        "identical_sample_and_target": bool(degenerate),
    }


def long_only_gmv(covariance):
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not covariance.size:
        raise ValueError("Covariance must be a nonempty square matrix.")
    if not np.isfinite(covariance).all() or not np.allclose(
        covariance, covariance.T, rtol=1e-10, atol=1e-14
    ):
        raise ValueError("Covariance must be finite and symmetric.")
    scale = float(np.mean(np.diag(covariance)))
    if scale <= 0:
        raise ValueError("Covariance has no positive average variance.")
    objective_matrix = (covariance + covariance.T) / (2 * scale)
    eigenvalues = np.linalg.eigvalsh(objective_matrix)
    if eigenvalues[0] < -1e-9 * max(1.0, eigenvalues[-1]):
        raise ValueError("Covariance is not positive semidefinite.")
    assets = len(covariance)
    solution = minimize(
        lambda weights: float(weights @ objective_matrix @ weights),
        np.full(assets, 1 / assets),
        jac=lambda weights: 2 * objective_matrix @ weights,
        bounds=[(0.0, 1.0)] * assets,
        constraints=[{
            "type": "eq", "fun": lambda weights: weights.sum() - 1,
            "jac": lambda weights: np.ones(assets),
        }],
        method="SLSQP", options={"ftol": 1e-12, "maxiter": 2000},
    )
    if not solution.success:
        raise ValueError(f"GMV optimization failed: {solution.message}")
    weights = solution.x.copy()
    if weights.min() < -1e-9 or abs(weights.sum() - 1) > 1e-8:
        raise ValueError("GMV solver returned infeasible weights.")
    # Remove floating-point dust, then explicitly check the resulting optimum.
    weights[weights < 1e-12] = 0
    weights /= weights.sum()
    marginal = objective_matrix @ weights
    multiplier = float(weights @ marginal)
    active = weights > 1e-8
    stationarity = float(np.max(np.abs(marginal[active] - multiplier)))
    inequality = float(max(0.0, np.max(multiplier - marginal[~active]))) if (~active).any() else 0.0
    residual = max(stationarity, inequality)
    if residual > 5e-6:
        raise ValueError(f"GMV optimality check failed: scaled KKT residual={residual:.3g}")
    return weights, {"iterations": int(solution.nit), "scaled_kkt_residual": residual}


def covariance_spectrum(covariance):
    """Return eigenpairs and numerical rank for a symmetric positive semidefinite matrix."""
    a = np.asarray(covariance, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty, finite square covariance matrix.")
    n = len(a)
    eps = np.finfo(float).eps
    if np.max(np.abs(a - a.T)) > 8 * n * eps * np.max(np.abs(a)):
        raise ValueError("Covariance is not symmetric to numerical precision.")
    eigenvalues, eigenvectors = np.linalg.eigh((a + a.T) * 0.5)
    low, high = float(eigenvalues[0]), float(eigenvalues[-1])
    tolerance = n * eps * max(0., high)
    if low < -tolerance:
        raise ValueError(f"Indefinite covariance: minimum eigenvalue {low:g}, tolerance {tolerance:g}")
    rank = int(np.count_nonzero(eigenvalues > tolerance))
    info = {
        "minimum_eigenvalue": low, "maximum_eigenvalue": high,
        "rank_tolerance": tolerance, "numerical_rank": rank,
        "numerically_singular": rank < n,
        "condition_number": high / low if rank == n else np.inf,
    }
    return eigenvalues, eigenvectors, info


def covariance_diagnostics(covariance):
    return covariance_spectrum(covariance)[2]


def unrestricted_gmv(covariance):
    """Budget-only minimum variance; use the minimum-norm solution in a numerical tie."""
    eigenvalues, q, info = covariance_spectrum(covariance)
    n = len(eigenvalues)
    keep = eigenvalues > info["rank_tolerance"]
    ones = np.ones(n)
    budget_components = q.T @ ones
    null_components = budget_components[~keep]
    null_length = np.linalg.norm(null_components)
    relative_null = float(null_length / np.sqrt(n))
    projection_tolerance = np.sqrt(n * np.finfo(float).eps)
    if relative_null > projection_tolerance:
        # Scale the projected ones vector to obtain the minimum-norm feasible null vector.
        weights = (q[:, ~keep] @ (null_components / null_length)) / null_length
        method = "nullspace_min_norm"
    else:
        # Scaling by the smallest retained eigenvalue avoids forming A^{-1}.
        inverse_ratios = eigenvalues[keep][0] / eigenvalues[keep]
        components = budget_components[keep] * inverse_ratios
        weights = (q[:, keep] @ components) / (budget_components[keep] @ components)
        method = "range_min_norm" if info["numerically_singular"] else "positive_definite"
    marginal = np.asarray(covariance) @ weights
    eta = float(marginal.mean())
    budget_error = float(abs(weights.sum() - 1))
    residual = float(np.linalg.norm(marginal - eta))
    scale = info["maximum_eigenvalue"] * np.linalg.norm(weights)
    scaled = residual / scale if scale else 0.
    if not np.isfinite(weights).all() or budget_error > 1e-10 * max(1., np.linalg.norm(weights, 1)):
        raise ValueError("Unrestricted GMV failed its budget check.")
    residual_limit = (projection_tolerance if method == "range_min_norm" else 0.) + 100 * n * np.finfo(float).eps
    if not np.isfinite(scaled) or scaled > residual_limit:
        raise ValueError(f"Unrestricted GMV failed its stationarity check: {scaled:g}")
    return weights, info | {
        "method": method, "relative_null_projection": relative_null,
        "budget_residual": budget_error, "stationarity_residual": residual,
        "scaled_kkt_residual": scaled,
    }
