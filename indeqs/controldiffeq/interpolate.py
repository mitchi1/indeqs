import math
import torch
import torch.nn as nn

from . import misc


def _natural_cubic_spline_coeffs_without_missing_values(times, path):
    # path should be a tensor of shape (..., length)
    # Will return the b, two_c, three_d coefficients of the derivative of the cubic spline interpolating the path.

    length = path.size(-1)

    if length < 2:
        # In practice this should always already be caught in __init__.
        raise ValueError("Must have a time dimension of size at least 2.")
    elif length == 2:
        a = path[..., :1]
        b = (path[..., 1:] - path[..., :1]) / (times[..., 1:] - times[..., :1])
        two_c = torch.zeros(*path.shape[:-1], 1, dtype=path.dtype, device=path.device)
        three_d = torch.zeros(*path.shape[:-1], 1, dtype=path.dtype, device=path.device)
    else:
        # Set up some intermediate values
        time_diffs = times[1:] - times[:-1]
        time_diffs_reciprocal = time_diffs.reciprocal()
        time_diffs_reciprocal_squared = time_diffs_reciprocal**2
        three_path_diffs = 3 * (path[..., 1:] - path[..., :-1])
        six_path_diffs = 2 * three_path_diffs
        path_diffs_scaled = three_path_diffs * time_diffs_reciprocal_squared

        # Solve a tridiagonal linear system to find the derivatives at the knots
        system_diagonal = torch.empty(length, dtype=path.dtype, device=path.device)
        system_diagonal[:-1] = time_diffs_reciprocal
        system_diagonal[-1] = 0
        system_diagonal[1:] += time_diffs_reciprocal
        system_diagonal *= 2
        system_rhs = torch.empty_like(path)
        system_rhs[..., :-1] = path_diffs_scaled
        system_rhs[..., -1] = 0
        system_rhs[..., 1:] += path_diffs_scaled
        knot_derivatives = misc.tridiagonal_solve(
            system_rhs, time_diffs_reciprocal, system_diagonal, time_diffs_reciprocal
        )

        # Do some algebra to find the coefficients of the spline
        a = path[..., :-1]
        b = knot_derivatives[..., :-1]
        two_c = (
            six_path_diffs * time_diffs_reciprocal
            - 4 * knot_derivatives[..., :-1]
            - 2 * knot_derivatives[..., 1:]
        ) * time_diffs_reciprocal
        three_d = (
            -six_path_diffs * time_diffs_reciprocal
            + 3 * (knot_derivatives[..., :-1] + knot_derivatives[..., 1:])
        ) * time_diffs_reciprocal_squared

    return a, b, two_c, three_d


def _natural_cubic_spline_coeffs_with_missing_values(t, path):
    if len(path.shape) == 1:
        # We have to break everything down to individual scalar paths because of the possibility of missing values
        # being different in different channels
        return _natural_cubic_spline_coeffs_with_missing_values_scalar(t, path)
    else:
        a_pieces = []
        b_pieces = []
        two_c_pieces = []
        three_d_pieces = []
        for p in path.unbind(dim=0):  # TODO: parallelise over this
            a, b, two_c, three_d = _natural_cubic_spline_coeffs_with_missing_values(
                t, p
            )
            a_pieces.append(a)
            b_pieces.append(b)
            two_c_pieces.append(two_c)
            three_d_pieces.append(three_d)
        return (
            misc.cheap_stack(a_pieces, dim=0),
            misc.cheap_stack(b_pieces, dim=0),
            misc.cheap_stack(two_c_pieces, dim=0),
            misc.cheap_stack(three_d_pieces, dim=0),
        )


def _natural_cubic_spline_coeffs_with_missing_values_scalar(times, path):
    # times and path both have shape (length,)

    # How to deal with missing values at the start or end of the time series? We're creating some splines, so one
    # option is just to extend the first piece backwards, and the final piece forwards. But polynomials tend to
    # behave badly when extended beyond the interval they were constructed on, so the results can easily end up
    # being awful.
    # Instead we impute an observation at the very start equal to the first actual observation made, and impute an
    # observation at the very end equal to the last actual observation made, and then procede with splines as
    # normal.

    not_nan = ~torch.isnan(path)
    path_no_nan = path.masked_select(not_nan)

    if path_no_nan.size(0) == 0:
        # Every entry is a NaN, so we take a constant path with derivative zero, so return zero coefficients.
        # Note that we may assume that path.size(0) >= 2 by the checks in __init__ so "path.size(0) - 1" is a valid
        # thing to do.
        return (
            torch.zeros(path.size(0) - 1, dtype=path.dtype, device=path.device),
            torch.zeros(path.size(0) - 1, dtype=path.dtype, device=path.device),
            torch.zeros(path.size(0) - 1, dtype=path.dtype, device=path.device),
            torch.zeros(path.size(0) - 1, dtype=path.dtype, device=path.device),
        )
    # else we have at least one non-NaN entry, in which case we're going to impute at least one more entry (as
    # the path is of length at least 2 so the start and the end aren't the same), so we will then have at least two
    # non-Nan entries. In particular we can call _compute_coeffs safely later.

    need_new_not_nan = False
    if torch.isnan(path[0]):
        if not need_new_not_nan:
            path = path.clone()
            need_new_not_nan = True
        path[0] = path_no_nan[0]
    if torch.isnan(path[-1]):
        if not need_new_not_nan:
            path = path.clone()
            need_new_not_nan = True
        path[-1] = path_no_nan[-1]
    if need_new_not_nan:
        not_nan = ~torch.isnan(path)
        path_no_nan = path.masked_select(not_nan)
    times_no_nan = times.masked_select(not_nan)

    # Find the coefficients on the pieces we do understand
    # These all have shape (len - 1,)
    (a_pieces_no_nan, b_pieces_no_nan, two_c_pieces_no_nan, three_d_pieces_no_nan) = (
        _natural_cubic_spline_coeffs_without_missing_values(times_no_nan, path_no_nan)
    )

    # Now we're going to normalise them to give coefficients on every interval
    a_pieces = []
    b_pieces = []
    two_c_pieces = []
    three_d_pieces = []

    iter_times_no_nan = iter(times_no_nan)
    iter_coeffs_no_nan = iter(
        zip(
            a_pieces_no_nan, b_pieces_no_nan, two_c_pieces_no_nan, three_d_pieces_no_nan
        )
    )
    next_time_no_nan = next(iter_times_no_nan)
    for time in times[:-1]:
        # will always trigger on the first iteration because of how we've imputed missing values at the start and
        # end of the time series.
        if time >= next_time_no_nan:
            prev_time_no_nan = next_time_no_nan
            next_time_no_nan = next(iter_times_no_nan)
            next_a_no_nan, next_b_no_nan, next_two_c_no_nan, next_three_d_no_nan = next(
                iter_coeffs_no_nan
            )
        offset = prev_time_no_nan - time
        a_inner = (0.5 * next_two_c_no_nan - next_three_d_no_nan * offset / 3) * offset
        a_pieces.append(next_a_no_nan + (a_inner - next_b_no_nan) * offset)
        b_pieces.append(
            next_b_no_nan + (next_three_d_no_nan * offset - next_two_c_no_nan) * offset
        )
        two_c_pieces.append(next_two_c_no_nan - 2 * next_three_d_no_nan * offset)
        three_d_pieces.append(next_three_d_no_nan)

    return (
        misc.cheap_stack(a_pieces, dim=0),
        misc.cheap_stack(b_pieces, dim=0),
        misc.cheap_stack(two_c_pieces, dim=0),
        misc.cheap_stack(three_d_pieces, dim=0),
    )


# The mathematics of this are adapted from  http://mathworld.wolfram.com/CubicSpline.html, although they only treat the
# case of each piece being parameterised by [0, 1]. (We instead take the length of each piece to be the difference in
# time stamps.)
def natural_cubic_spline_coeffs(t, X):
    """Calculates the coefficients of the natural cubic spline approximation to the batch of controls given.

    Arguments:
        t: One dimensional tensor of times. Must be monotonically increasing.
        X: tensor of values, of shape (..., L, C), where ... is some number of batch dimensions, L is some length
            that must be the same as the length of t, and C is some number of channels. This is interpreted as a
            (batch of) paths taking values in a C-dimensional real vector space, with L observations. Missing values
            are supported, and should be represented as NaNs.

    In particular, the support for missing values allows for batching together elements that are observed at
    different times; just set them to have missing values at each other's observation times.

    Warning:
        Calling this function can be pretty slow. Make sure to cache the result, and don't reinstantiate it on every
        forward pass, if at all possible.

    Returns:
        Four tensors, which should in turn be passed to `controldiffeq.NaturalCubicSpline`.

        Why do we do it like this? Because typically you want to use PyTorch tensors at various interfaces, for example
        when loading a batch from a DataLoader. If we wrapped all of this up into just the
        `controldiffeq.NaturalCubicSpline` class then that sort of thing wouldn't be possible.

        As such the suggested use is to:
        (a) Load your data.
        (b) Preprocess it with this function.
        (c) Save the result.
        (d) Treat the result as your dataset as far as PyTorch's `torch.utils.data.Dataset` and
            `torch.utils.data.DataLoader` classes are concerned.
        (e) Call NaturalCubicSpline as the first part of your model.

        See also the accompanying example.py.
    """
    if not t.is_floating_point():
        raise ValueError("t and X must both be floating point/")
    if not X.is_floating_point():
        raise ValueError("t and X must both be floating point/")
    if len(t.shape) != 1:
        raise ValueError("t must be one dimensional.")
    prev_t_i = -math.inf
    for t_i in t:
        if t_i <= prev_t_i:
            raise ValueError("t must be monotonically increasing.")

    if len(X.shape) < 2:
        raise ValueError(
            "X must have at least two dimensions, corresponding to time and channels."
        )

    if X.size(-2) != t.size(0):
        raise ValueError("The time dimension of X must equal the length of t.")

    if t.size(0) < 2:
        raise ValueError("Must have a time dimension of size at least 2.")

    if torch.isnan(X).any():
        # Transpose because channels are a batch dimension for the purpose of finding interpolating polynomials.
        # b, two_c, three_d have shape (..., channels, length - 1)
        a, b, two_c, three_d = _natural_cubic_spline_coeffs_with_missing_values(
            t, X.transpose(-1, -2)
        )
    else:
        # Can do things more quickly in this case.
        a, b, two_c, three_d = _natural_cubic_spline_coeffs_without_missing_values(
            t, X.transpose(-1, -2)
        )

    # These all have shape (..., length - 1, channels)
    a = a.transpose(-1, -2)
    b = b.transpose(-1, -2)
    two_c = two_c.transpose(-1, -2)
    three_d = three_d.transpose(-1, -2)
    return a, b, two_c, three_d


class NaturalCubicSpline:
    """Calculates the natural cubic spline approximation to the batch of controls given. Also calculates its derivative.

    Example:
        times = torch.linspace(0, 1, 7)
        # (2, 1) are batch dimensions. 7 is the time dimension (of the same length as t). 3 is the channel dimension.
        X = torch.rand(2, 1, 7, 3)
        coeffs = natural_cubic_spline_coeffs(times, X)
        # ...at this point you can save the coeffs, put them through PyTorch's Datasets and DataLoaders, etc...
        spline = NaturalCubicSpline(times, coeffs)
        t = torch.tensor(0.4)
        # will be a tensor of shape (2, 1, 3), corresponding to batch and channel dimensions
        out = spline.derivative(t)
    """

    def __init__(self, times, coeffs, **kwargs):
        """
        Arguments:
            times: As was passed as an argument to natural_cubic_spline_coeffs.
            coeffs: As returned by natural_cubic_spline_coeffs.
        """
        super(NaturalCubicSpline, self).__init__(**kwargs)

        a, b, two_c, three_d = coeffs

        self._times = times
        self._a = a
        self._b = b
        # as we're typically computing derivatives, we store the multiples of these coefficients that are more useful
        self._two_c = two_c
        self._three_d = three_d

    def _interpret_t(self, t):
        maxlen = self._b.size(-2) - 1
        index = (t > self._times).sum() - 1
        index = index.clamp(
            0, maxlen
        )  # clamp because t may go outside of [t[0], t[-1]]; this is fine
        # will never access the last element of self._times; this is correct behaviour
        fractional_part = t - self._times[index]
        return fractional_part, index

    def evaluate(self, t):
        """Evaluates the natural cubic spline interpolation at a point t, which should be a scalar tensor."""
        fractional_part, index = self._interpret_t(t)
        inner = (
            0.5 * self._two_c[..., index, :]
            + self._three_d[..., index, :] * fractional_part / 3
        )
        inner = self._b[..., index, :] + inner * fractional_part
        return self._a[..., index, :] + inner * fractional_part

    def derivative(self, t):
        """Evaluates the derivative of the natural cubic spline at a point t, which should be a scalar tensor."""
        fractional_part, index = self._interpret_t(t)
        inner = (
            self._two_c[..., index, :] + self._three_d[..., index, :] * fractional_part
        )
        deriv = self._b[..., index, :] + inner * fractional_part
        return deriv


class HeatDiffusion(nn.Module):
    # In this code, row vector: y'^T = y^T A^T      textbook format: column vector y' = A y
    def __init__(self, L, k=1):
        super(HeatDiffusion, self).__init__()
        self.L = -L  # Diffusion operator
        self.k = k  # heat capacity
        # print('L shape!!!: ',self.L.shape)

    def forward(self, t, x):
        laplacian = self.L.to_dense() if getattr(self.L, "is_sparse", False) else self.L
        N = laplacian.shape[0]

        if x.dim() == 4:  # (B, T, N, D)
            # apply L on the node dimension N
            f = torch.einsum("ij,btjk->btik", laplacian, x)  # (B, T, N, D)

        # elif x.dim() == 3:  # (B, N, D)
        #     f = torch.einsum('ij,bjk->bik', laplacian, x)    # (B, N, D)
        elif x.dim() == 3:
            if x.shape[0] == N:
                # (N, D) treated as 2D-in-3D? (rare) - fall through or handle explicitly
                # but most common is (B, N, D) where dim0 != N
                pass

            if x.shape[1] == N:
                # (T, N, D) single batch with time axis
                f = torch.einsum("ij,tjd->tid", laplacian, x)
            else:
                # (B, N, D) batched
                f = torch.einsum("ij,bjd->bid", laplacian, x)

        else:  # (N, D) or (N,)
            if getattr(self.L, "is_sparse", False):
                f = torch.sparse.mm(self.L, x)
            else:
                f = torch.mm(self.L, x)

        return self.k * f


import torchdiffeq as ode


class Heat_dxdt:
    def __init__(self, args, N, graph_laplacian, batch_time, scaler, k=1):
        super(Heat_dxdt, self).__init__()
        self.t_end = None
        self.batch_t0 = None
        self.batch_t1 = None
        self.solution = None
        self.control_vals = None
        self.scaler = scaler

        self.args = args
        self.graph_laplacian = graph_laplacian
        self.num_nodes = N
        ### generate initial condition
        x0 = torch.zeros(self.num_nodes, self.num_nodes)
        x0[
            int(0.05 * self.num_nodes) : int(0.25 * self.num_nodes),
            int(0.05 * self.num_nodes) : int(0.25 * self.num_nodes),
        ] = 25  # x0[1:5, 1:5] = 25  for N = 20 or n= 400 case
        x0[
            int(0.45 * self.num_nodes) : int(0.75 * self.num_nodes),
            int(0.45 * self.num_nodes) : int(0.75 * self.num_nodes),
        ] = 20  # x0[9:15, 9:15] = 20 for N = 20 or n= 400 case
        x0[
            int(0.05 * self.num_nodes) : int(0.25 * self.num_nodes),
            int(0.35 * self.num_nodes) : int(0.65 * self.num_nodes),
        ] = 17  # x0[1:5, 7:13] = 17 for N = 20 or n= 400 case
        x0 = x0.view(-1, 1).float()
        # print('x0 shape' , x0.shape)
        # print('batch_time dim' , batch_time.dim())
        # print('batch_time' , batch_time[:,:5])
        # adaptation for multiple trains per batch
        # if batch_time.dim() == 2:
        #     x0 = x0.unsqueeze(0).repeat(batch_time.shape[0],1,1)
        # print('x0 shape' , x0.dim())
        # print('x0 shape' , x0.shape)
        # print('x0' , x0[:,0,0])
        ###
        self.initial_condition = x0.to(args.rank)
        self.batch_time = batch_time

    def prepare(self, times):
        # times: normalized solver grid passed to GCDE.forward
        self.t_end = times[-1]
        self.batch_t0 = self.batch_time[:, 0]
        self.batch_t1 = self.batch_time[:, -1]
        mapped_times = self.linear_func(times)  # (B, T)
        # solve once over the mapped grid for each batch element
        self.solution = torch.zeros(
            mapped_times.shape[0],
            mapped_times.shape[1],
            self.initial_condition.shape[0],
            self.initial_condition.shape[1],
            device=times.device,
            dtype=times.dtype,
        )
        for i in range(mapped_times.shape[0]):
            t_i = mapped_times[i]
            if t_i[0] != 0:
                t_i = torch.cat(
                    [torch.zeros(1, device=t_i.device, dtype=t_i.dtype), t_i]
                )
                sol = ode.odeint(
                    HeatDiffusion(self.graph_laplacian, 1),
                    self.initial_condition,
                    t_i,
                    method="dopri5",
                )[1:]
            else:
                sol = ode.odeint(
                    HeatDiffusion(self.graph_laplacian, 1),
                    self.initial_condition,
                    t_i,
                    method="dopri5",
                )
            # print('sol shape',sol.shape)
            sol = self.scaler.transform(sol.cpu().numpy())
            self.solution[i] = torch.as_tensor(sol).to(self.args.device)
        # print('solution shape',self.solution.shape)
        deq = HeatDiffusion(self.graph_laplacian, 1)
        self.control_vals = deq(0.0, self.solution)  # (B, T, N^2, 1)

    def evaluate_solution(self, times):
        # normalize lag times to the batch time window

        t = self.linear_func(times)
        # print('t shape' , t.shape)
        # print('t:' , t)
        # print('cat application' , torch.tensor([0.0]))
        # print('cat application' , torch.cat([torch.zeros(t.shape[0], 1, dtype=t.dtype, device=t.device),t], dim=1))
        # t = torch.cat([torch.zeros(t.shape[0], 1, dtype=t.dtype, device=t.device),t], dim=1)
        # print('t: ' , t.shape)
        # print('initial shape: ' , self.initial_condition.shape)
        solution_numerical_batched = torch.zeros(
            (
                t.shape[0],
                t.shape[1],
                self.initial_condition.shape[0],
                self.initial_condition.shape[1],
            ),
            dtype=t.dtype,
            device=t.device,
        )
        for i in range(t.shape[0]):
            if torch.allclose(t[i, 0], torch.zeros(1, dtype=t.dtype, device=t.device)):
                time = t[i, :]
                # print('t:' , time)
                solution_numerical = ode.odeint(
                    HeatDiffusion(self.graph_laplacian, 1),
                    self.initial_condition,
                    time,
                    method="dopri5",
                )
                # print('shape numerical:' , solution_numerical.shape)
                solution_numerical = self.scaler.transform(
                    solution_numerical.cpu().numpy()
                )
                solution_numerical_batched[i, :, :, :] = torch.as_tensor(
                    solution_numerical
                ).to(self.args.device)
            else:
                time = torch.cat(
                    [torch.zeros(1, dtype=t.dtype, device=t.device), t[i, :]]
                )
                # print('t:' , time)
                solution_numerical = ode.odeint(
                    HeatDiffusion(self.graph_laplacian, 1),
                    self.initial_condition,
                    time,
                    method="dopri5",
                )
                # print('shape numerical:' , solution_numerical[1:,:,:].shape)
                solution_numerical = self.scaler.transform(
                    solution_numerical.cpu().numpy()
                )
                solution_numerical_batched[i, :, :, :] = torch.as_tensor(
                    solution_numerical[1:, :, :]
                ).to(self.args.device)
        return solution_numerical_batched

    def evaluate_derivative(self, times):
        differential_equation = HeatDiffusion(self.graph_laplacian, 1)
        solution_numerical_batched = self.evaluate_solution(times)
        control_gradient = differential_equation(0.0, solution_numerical_batched)
        # print('deriv shape' , control_gradient.shape)
        # print('deriv ' , control_gradient[:,:,4,:])
        if control_gradient.shape[1] == 1:
            control_gradient = control_gradient.squeeze(1)
        return control_gradient

    def linear_func(self, times):
        # print('self.batch_time',self.batch_time.shape)
        # print('self.batch_time[0]',self.batch_time[0])
        # print('times: ',times)
        # if self.batch_time.dim() == 2:
        #     times = times.unsqueeze(0).repeat(self.batch_time.shape[0],1)
        # print('times: ',times.unsqueeze(0))
        if times.ndim == 0:
            times = times.unsqueeze(0)
        scale = (self.batch_time[:, -1] - self.batch_time[:, 0]) / times[-1]
        return scale[:, None] * times[None, :] + self.batch_time[:, 0][:, None]

    def _map_scalar(self, t_scalar):
        # maps solver t in [times[0], times[-1]] to batch time in [batch_t0, batch_t1]
        return self.batch_t0 + (self.batch_t1 - self.batch_t0) * (t_scalar / self.t_end)

    def __call__(self, t):
        # t is scalar tensor
        if t.ndim == 0:
            t = t.unsqueeze(0)
        t_abs = self._map_scalar(t)  # (B,)
        # find nearest time index on mapped grid
        mapped_grid = self.linear_func(
            torch.linspace(
                0.0,
                self.t_end,
                self.control_vals.shape[1],
                device=t.device,
                dtype=t.dtype,
            )
        )  # (B, T)
        idx = torch.argmin(torch.abs(mapped_grid - t_abs[:, None]), dim=1)  # (B,)
        batch_idx = torch.arange(idx.shape[0], device=t.device)
        val_deriv = self.control_vals[batch_idx, idx]  # (B, N^2, 1)
        val_deriv = val_deriv.squeeze(-1).view(
            -1, self.num_nodes * self.num_nodes
        )  # (B, N)
        val_deriv = val_deriv.view(val_deriv.shape[0], -1, 1)  # (B, N², 1)
        time_deriv = torch.ones_like(val_deriv)  # (B, N², 1)
        return torch.cat([time_deriv, val_deriv], dim=-1)  # (B, N², 2)
