import numpy as np
from typing import Optional, Dict


def random_pulse_init(n_edges, data_spatial_steps, n_edges_w_pulse, n_pulses_per_edge):
    N = n_edges_w_pulse * n_pulses_per_edge

    # spatial segment indices
    index_matrix = np.array(
        [
            np.random.randint(0, data_spatial_steps, n_pulses_per_edge)
            for i in range(n_edges_w_pulse)
        ]
    ).reshape(n_edges_w_pulse, n_pulses_per_edge)
    edge_array = np.zeros(shape=[n_edges, data_spatial_steps])
    values = np.ones(N)  # * amplitude_scalar * 1

    # edge index
    e_indices = np.random.choice(
        np.arange(0, n_edges), replace=False, size=n_edges_w_pulse
    )
    # pos = [zip(itertools.repeat(0), index_matrix[0, 1]) for j,_ in enumerate(e_indices)]
    # pos_list = [zip(*p) for p in pos]
    pos_list = []
    for i, e in enumerate(range(len(e_indices))):
        for s in range(n_pulses_per_edge):
            pos_list.append((e_indices[e], index_matrix[i, s]))

    # for i in range(len(pos_list)):
    #    edge_array[pos_list[i]] =  values
    rows, cols = zip(*pos_list)

    edge_array[rows, cols] = values
    return edge_array


def random_pulse_init_spec(
    n_edges,
    data_spatial_steps,
    n_edges_w_pulse,
    max_n_pulses_per_edge,
    noise_type,
    max_flow=None,
    rng=None,
):
    N = n_edges_w_pulse * max_n_pulses_per_edge

    # spatial segment indices
    index_matrix = np.array(
        [
            rng.integers(0, data_spatial_steps, max_n_pulses_per_edge)
            for i in range(n_edges_w_pulse)
        ]
    ).reshape(n_edges_w_pulse, max_n_pulses_per_edge)
    edge_array = np.zeros(shape=[n_edges, data_spatial_steps])

    # edge index
    e_indices = rng.choice(np.arange(0, n_edges), replace=False, size=n_edges_w_pulse)
    # pos = [zip(itertools.repeat(0), index_matrix[0, 1]) for j,_ in enumerate(e_indices)]
    # pos_list = [zip(*p) for p in pos]
    n_pulses_vec = rng.integers(0, max_n_pulses_per_edge, n_edges)

    pos_list = []
    for i, e in enumerate(range(len(e_indices))):
        for s in range(n_pulses_vec[i]):
            pos_list.append((e_indices[e], index_matrix[i, s]))

    # for i in range(len(pos_list)):
    #    edge_array[pos_list[i]] =  values
    rows, cols = zip(*pos_list)

    # values
    _N = len(pos_list)
    if noise_type == "binary":
        values = np.ones(_N)  # * amplitude_scalar * 1

    if noise_type == "discrete":
        values = rng.integers(0, max_flow, _N)

    edge_array[rows, cols] = values
    return edge_array


def _bin_centers(spatial_steps: int, edge_length: float) -> np.ndarray:
    """Return spatial bin centers over [0, edge_length]."""
    # left bin borders at j/spatial_steps * L for piecewise-constant alignment
    return (np.arange(spatial_steps) / spatial_steps) * edge_length


def smooth_random_init(
    n_edges: int,
    spatial_steps: int,
    edge_lengths: np.ndarray,
    method: str = "fourier",
    *,
    rng: Optional[np.random.Generator] = None,
    nonneg: bool = True,
    scale: float = 1.0,
    endpoint_values: Optional[np.ndarray] = None,  # shape (n_edges, 2) for (start, end)
    method_kwargs: Optional[Dict] = None,
) -> np.ndarray:
    """
    Create smooth random initial arrays on edges.

    Parameters
    - n_edges: number of edges
    - spatial_steps: number of bins per edge
    - edge_lengths: array of length n_edges with edge lengths
    - method: one of {"fourier", "gaussian_mixture", "gp", "heat", "spline"}
    - rng: optional numpy Generator for reproducibility
    - nonneg: clip negative values to zero (useful for flows)
    - scale: global multiplier applied at the end
    - endpoint_values: optional array (n_edges,2) specifying (start,end) values to anchor a linear trend
    - method_kwargs: dict of per-method parameters

    Returns
    - array of shape (n_edges, spatial_steps) with smooth initial values
    """
    if rng is None:
        rng = np.random.default_rng()
    if method_kwargs is None:
        method_kwargs = {}

    result = np.zeros((n_edges, spatial_steps), dtype=float)

    for ei in range(n_edges):
        L = float(edge_lengths[ei])
        xs = _bin_centers(spatial_steps, L)

        baseline = 0.0
        if endpoint_values is not None:
            # Linear ramp between endpoints to ensure continuity at nodes.
            v0, v1 = float(endpoint_values[ei, 0]), float(endpoint_values[ei, 1])
            baseline = v0 + (v1 - v0) * (xs / L if L > 0 else 0.0)

        if method == "fourier":
            max_k = int(method_kwargs.get("max_k", 5))
            alpha = float(method_kwargs.get("alpha", 1.5))
            # Randomly choose effective K per edge to add variability
            K = int(rng.integers(2, max(3, max_k + 1)))
            a0 = float(method_kwargs.get("a0", rng.normal(0.0, 0.5)))
            vals = np.full_like(xs, a0)
            for k in range(1, K + 1):
                sigma_k = 1.0 / (k**alpha)
                ak = rng.normal(0.0, sigma_k)
                bk = rng.normal(0.0, sigma_k)
                vals += ak * np.cos(2 * np.pi * k * xs / (L if L > 0 else 1.0))
                vals += bk * np.sin(2 * np.pi * k * xs / (L if L > 0 else 1.0))
            edge_vals = baseline + vals

        elif method == "gaussian_mixture":
            n_min, n_max = method_kwargs.get("n_components_range", (1, 4))
            M = int(rng.integers(n_min, n_max + 1))
            amp_min, amp_max = method_kwargs.get("amplitude_range", (0.5, 2.0))
            sig_min_frac, sig_max_frac = method_kwargs.get(
                "sigma_frac_range", (0.05, 0.3)
            )
            vals = np.zeros_like(xs)
            for _ in range(M):
                mu = rng.uniform(0.0, L if L > 0 else 1.0)
                sigma = rng.uniform(sig_min_frac, sig_max_frac) * (L if L > 0 else 1.0)
                sigma = max(sigma, 1e-6)
                amp = rng.uniform(amp_min, amp_max)
                vals += amp * np.exp(-0.5 * ((xs - mu) / sigma) ** 2)
            edge_vals = baseline + vals

        elif method == "gp":
            # Gaussian process sample on xs with RBF kernel
            lengthscale = float(method_kwargs.get("lengthscale_frac", 0.2)) * (
                L if L > 0 else 1.0
            )
            lengthscale = max(lengthscale, 1e-6)
            sigma = float(method_kwargs.get("sigma", 1.0))
            # Build covariance matrix
            dists = np.abs(xs[:, None] - xs[None, :])
            Kmat = (sigma**2) * np.exp(-0.5 * (dists / lengthscale) ** 2)
            # Add jitter for numerical stability
            Kmat.flat[:: Kmat.shape[0] + 1] += 1e-6
            try:
                Lc = np.linalg.cholesky(Kmat)
                z = rng.normal(size=xs.shape)
                gp_sample = Lc @ z
            except np.linalg.LinAlgError:
                gp_sample = rng.multivariate_normal(np.zeros_like(xs), Kmat)
            edge_vals = baseline + gp_sample

        elif method == "heat":
            # Smooth white noise via Gaussian kernel on bins
            sigma_bins = float(
                method_kwargs.get("sigma_bins", max(1, int(0.05 * spatial_steps)))
            )
            noise = rng.normal(size=xs.shape)
            try:
                from scipy.ndimage import gaussian_filter1d  # type: ignore

                smoothed = gaussian_filter1d(noise, sigma=sigma_bins, mode="nearest")
            except Exception:
                # Fallback: simple moving average window
                w = int(max(1, round(sigma_bins)))
                kernel = np.ones(2 * w + 1, dtype=float)
                kernel /= kernel.sum()
                smoothed = np.convolve(noise, kernel, mode="same")
            edge_vals = baseline + smoothed

        elif method == "spline":
            # Random control points then interpolate over xs
            m_min, m_max = method_kwargs.get("n_control_range", (3, 6))
            m = int(rng.integers(m_min, m_max + 1))
            ctrl_x = np.sort(rng.uniform(0.0, L if L > 0 else 1.0, size=m))
            ctrl_y = rng.normal(0.0, 1.0, size=m)
            # Try cubic spline, fall back to linear interp
            try:
                from scipy.interpolate import CubicSpline  # type: ignore

                cs = CubicSpline(ctrl_x, ctrl_y, bc_type="natural")
                vals = cs(xs)
            except Exception:
                vals = np.interp(xs, ctrl_x, ctrl_y)
            edge_vals = baseline + vals

        else:
            raise ValueError(f"Unknown method '{method}'.")

        if nonneg:
            edge_vals = np.clip(edge_vals, 0.0, None)

        # Optional per-edge scaling for variability
        local_scale = float(method_kwargs.get("per_edge_scale", 1.0))
        result[ei, :] = scale * local_scale * edge_vals

    return result
