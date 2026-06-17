import torch
import torchdiffeq
import torch.nn as nn
import torch.nn.functional as F


class VectorFieldGDE_dev(torch.nn.Module):
    def __init__(
        self,
        dX_dt,
        func_f,
        func_g,
        outer_graph_type,
        outer_graph_adj,
        learnable_K,
        num_nodes,
        adj_power,
        lower_adj_power_index,
        args,
    ):
        """Defines a controlled vector field.

        Arguments:
            dX_dt: As cdeint.
            func_f: As cdeint.
            func_g: As cdeint.
        """
        super(VectorFieldGDE_dev, self).__init__()
        if not isinstance(func_f, torch.nn.Module):
            raise ValueError("func must be a torch.nn.Module.")
        if not isinstance(func_g, torch.nn.Module):
            raise ValueError("func must be a torch.nn.Module.")

        self.args = args
        self.dX_dt = dX_dt
        self.func_f = func_f
        self.func_g = func_g
        self.outer_graph_type = outer_graph_type
        self.learnable_K = learnable_K
        self.outer_graph_adj = outer_graph_adj

        if self.outer_graph_type == "fcg":
            self.fcg_outer_adj = torch.nn.Parameter(
                torch.randn(num_nodes, num_nodes), requires_grad=True
            )
        elif self.outer_graph_type == "agc":
            self.node_embeddings = nn.Parameter(
                torch.randn(num_nodes, self.args.embed_dim), requires_grad=True
            )
            self.weights_pool = nn.Parameter(
                torch.FloatTensor(
                    self.args.embed_dim,
                    self.args.cheb_k,
                    self.args.hid_dim,
                    self.args.hid_dim,
                ),
                requires_grad=True,
            )
            self.bias_pool = nn.Parameter(
                torch.FloatTensor(self.args.embed_dim, self.args.hid_dim),
                requires_grad=True,
            )

        else:
            if self.outer_graph_type == "id":
                pass
            elif self.outer_graph_type in ["urtg", "rtg", "wrtg"]:
                self.outer_graph_adj = self.outer_graph_adj.to(torch.float)
                # Ensure dense tensor before using matrix_power
                if self.outer_graph_adj.is_sparse:
                    self.outer_graph_adj = self.outer_graph_adj.to_dense()
                if self.learnable_K == 0:
                    self.outer_graph_adj = torch.sum(
                        torch.stack(
                            [
                                torch.linalg.matrix_power(
                                    self.outer_graph_adj, power
                                ).to(torch.float)
                                for power in range(lower_adj_power_index, adj_power + 1)
                            ],
                            dim=0,
                        ),
                        axis=0,
                    ).to(self.args.rank)
                else:
                    self.adj_coeffs = torch.sigmoid(
                        torch.nn.Parameter(
                            torch.zeros([self.learnable_K + 1]), requires_grad=True
                        )
                    )
                    print(self.adj_coeffs)
                    self.outer_graph_adj = torch.sum(
                        torch.stack(
                            [
                                self.adj_coeffs[power]
                                * torch.linalg.matrix_power(
                                    self.outer_graph_adj, power
                                ).to(torch.float)
                                for power in range(0, self.learnable_K + 1)
                            ],
                            dim=0,
                        ),
                        axis=0,
                    )

    def __call__(self, t, hz):
        # control_gradient is of shape (..., input_channels)
        control_gradient = self.dX_dt(t)
        # vector_field is of shape (..., hidden_channels, input_channels)

        h = hz[0]  # h: torch.Size([64, 207, 32])
        z = hz[1]  # z: torch.Size([64, 207, 32])
        vector_field_f = self.func_f(h)  # vector_field_f: torch.Size([64, 207, 32, 2])
        vector_field_g = self.func_g(z)

        if self.outer_graph_type in ["rtg", "wrtg", "urtg"]:
            dh = (vector_field_f @ control_gradient.unsqueeze(-1)).squeeze(-1)
            vector_field_g = torch.einsum(
                "nm,bnij->bmij", self.outer_graph_adj, vector_field_g
            )
            out = (vector_field_g @ dh.unsqueeze(-1)).squeeze(-1)
            return tuple([dh, out])

        elif self.outer_graph_type == "agc":
            dh = (vector_field_f @ control_gradient.unsqueeze(-1)).squeeze(-1)
            dh_new = self.outer_agc(dh)
            out = (vector_field_g @ dh_new.unsqueeze(-1)).squeeze(-1)
            return tuple([dh, out])

        elif self.outer_graph_type == "fcg":
            vector_field_g = torch.einsum(
                "nm,bnij->bmij", self.fcg_outer_adj, vector_field_g
            )
        vector_field_fg = torch.matmul(vector_field_g, vector_field_f)
        # (The squeezing is necessary to make the matrix-multiply properly batch in all cases)
        dh = (vector_field_f @ control_gradient.unsqueeze(-1)).squeeze(-1)
        out = (vector_field_fg @ control_gradient.unsqueeze(-1)).squeeze(-1)

        return tuple([dh, out])

    def outer_agc(self, dz):
        """
        Adaptive Graph Convolution
        - Node Adaptive Parameter Learning
        - Data Adaptive Graph Generation
        """
        node_num = self.node_embeddings.shape[0]
        supports = F.softmax(
            F.relu(
                torch.mm(self.node_embeddings, self.node_embeddings.transpose(0, 1))
            ),
            dim=1,
        )

        laplacian = False
        if laplacian == True:
            support_set = [supports, -torch.eye(node_num).to(supports.device)]
        else:
            support_set = [torch.eye(node_num).to(supports.device), supports]
        for k in range(2, self.args.cheb_k):
            support_set.append(
                torch.matmul(2 * supports, support_set[-1]) - support_set[-2]
            )
        support_basis = torch.stack(support_set, dim=0)

        weights = torch.einsum(
            "nd,dkio->nkio", self.node_embeddings, self.weights_pool
        )  # N, cheb_k, dim_in, dim_out
        bias = torch.matmul(self.node_embeddings, self.bias_pool)  # N, dim_out
        x_g = torch.einsum("knm,bmc->bknc", support_basis, dz)  # B, cheb_k, N, dim_in
        x_g = x_g.permute(0, 2, 1, 3)  # B, N, cheb_k, dim_in
        dz_new = torch.einsum("bnki,nkio->bno", x_g, weights) + bias  # b, N, dim_out
        return dz_new

    def add_dX_dt(self, dX_dt):
        self.dX_dt = dX_dt


class VectorFieldGDE_dev_fullFG(torch.nn.Module):
    def __init__(
        self,
        dX_dt,
        vector_field_control_horizon,
        func_f,
        func_g,
        outer_graph_type,
        outer_graph_adj,
        learnable_K,
        num_nodes,
        adj_power,
        lower_adj_power_index,
        args,
    ):
        """Defines a controlled vector field.

        Arguments:
            dX_dt: As cdeint.
            func_f: As cdeint.
            func_g: As cdeint.
        """
        super(VectorFieldGDE_dev_fullFG, self).__init__()
        if not isinstance(func_f, torch.nn.Module):
            raise ValueError("func must be a torch.nn.Module.")
        if not isinstance(func_g, torch.nn.Module):
            raise ValueError("func must be a torch.nn.Module.")

        self.args = args
        self.dX_dt = dX_dt
        self.func_f = func_f
        self.func_g = func_g
        self.vector_field_control_horizon = vector_field_control_horizon
        self.outer_graph_type = outer_graph_type
        self.learnable_K = learnable_K
        self.outer_graph_adj = outer_graph_adj

        if self.outer_graph_type == "fcg":
            self.fcg_outer_adj = torch.nn.Parameter(
                torch.randn(num_nodes, num_nodes), requires_grad=True
            )
        elif self.outer_graph_type == "agc":
            self.node_embeddings = nn.Parameter(
                torch.randn(num_nodes, self.args.embed_dim), requires_grad=True
            )
            self.weights_pool = nn.Parameter(
                torch.FloatTensor(
                    self.args.embed_dim,
                    self.args.cheb_k,
                    self.args.hid_dim,
                    self.args.hid_dim,
                ),
                requires_grad=True,
            )
            self.bias_pool = nn.Parameter(
                torch.FloatTensor(self.args.embed_dim, self.args.hid_dim),
                requires_grad=True,
            )

        else:
            if self.outer_graph_type == "id":
                pass
            elif self.outer_graph_type in ["urtg", "rtg", "wrtg"]:
                self.outer_graph_adj = self.outer_graph_adj.to(torch.float)
                # Ensure dense tensor before using matrix_power
                if self.outer_graph_adj.is_sparse:
                    self.outer_graph_adj = self.outer_graph_adj.to_dense()
                if self.learnable_K == 0:
                    self.outer_graph_adj = torch.sum(
                        torch.stack(
                            [
                                torch.linalg.matrix_power(
                                    self.outer_graph_adj, power
                                ).to(torch.float)
                                for power in range(lower_adj_power_index, adj_power + 1)
                            ],
                            dim=0,
                        ),
                        axis=0,
                    ).to(self.args.rank)
                else:
                    self.adj_coeffs = torch.sigmoid(
                        torch.nn.Parameter(
                            torch.zeros([self.learnable_K + 1]), requires_grad=True
                        )
                    )
                    print(self.adj_coeffs)
                    self.outer_graph_adj = torch.sum(
                        torch.stack(
                            [
                                self.adj_coeffs[power]
                                * torch.linalg.matrix_power(
                                    self.outer_graph_adj, power
                                ).to(torch.float)
                                for power in range(0, self.learnable_K + 1)
                            ],
                            dim=0,
                        ),
                        axis=0,
                    )

    def __call__(self, t, hz):
        h, z, c = hz
        horizon_start = self.args.lag - 1
        # control gradient is set to spline.derivative for all lag timepoints, for all horizon timepoints the learned control is applied
        if t <= horizon_start:
            control_gradient = self.dX_dt(t)
            horizon_control_gradient = self.vector_field_control_horizon(t, c)
        else:
            horizon_control_gradient = self.vector_field_control_horizon(t, c)
            control_gradient = torch.ones_like(self.dX_dt(0))
            control_gradient[:, :, 1] = horizon_control_gradient.squeeze(-1)

        vector_field_f = self.func_f(h)
        vector_field_g = self.func_g(z)

        if self.outer_graph_type in ["rtg", "wrtg", "urtg"]:
            dh = (vector_field_f @ control_gradient.unsqueeze(-1)).squeeze(-1)
            vector_field_g = torch.einsum(
                "nm,bnij->bmij", self.outer_graph_adj, vector_field_g
            )
            out = (vector_field_g @ dh.unsqueeze(-1)).squeeze(-1)
            return tuple([dh, out, horizon_control_gradient])

        elif self.outer_graph_type == "agc":
            dh = (vector_field_f @ control_gradient.unsqueeze(-1)).squeeze(-1)
            dh_new = self.outer_agc(dh)
            out = (vector_field_g @ dh_new.unsqueeze(-1)).squeeze(-1)
            return tuple([dh, out, horizon_control_gradient])

        elif self.outer_graph_type == "fcg":
            vector_field_g = torch.einsum(
                "nm,bnij->bmij", self.fcg_outer_adj, vector_field_g
            )
        vector_field_fg = torch.matmul(vector_field_g, vector_field_f)

        dh = (vector_field_f @ control_gradient.unsqueeze(-1)).squeeze(-1)
        out = (vector_field_fg @ control_gradient.unsqueeze(-1)).squeeze(-1)

        return tuple([dh, out, horizon_control_gradient])

    def outer_agc(self, dz):
        """
        Adaptive Graph Convolution
        - Node Adaptive Parameter Learning
        - Data Adaptive Graph Generation
        """
        node_num = self.node_embeddings.shape[0]
        supports = F.softmax(
            F.relu(
                torch.mm(self.node_embeddings, self.node_embeddings.transpose(0, 1))
            ),
            dim=1,
        )
        laplacian = False
        if laplacian == True:
            support_set = [supports, -torch.eye(node_num).to(supports.device)]
        else:
            support_set = [torch.eye(node_num).to(supports.device), supports]
        for k in range(2, self.args.cheb_k):
            support_set.append(
                torch.matmul(2 * supports, support_set[-1]) - support_set[-2]
            )
        support_basis = torch.stack(support_set, dim=0)

        weights = torch.einsum("nd,dkio->nkio", self.node_embeddings, self.weights_pool)
        bias = torch.matmul(self.node_embeddings, self.bias_pool)
        x_g = torch.einsum("knm,bmc->bknc", support_basis, dz)
        x_g = x_g.permute(0, 2, 1, 3)
        dz_new = torch.einsum("bnki,nkio->bno", x_g, weights) + bias

        return dz_new

    def add_dX_dt(self, dX_dt):
        self.dX_dt = dX_dt


def cdeint_gde_dev_fullFG(
    vectorfield_gde,
    dX_dt,
    h0,
    z0,
    c0,
    t,
    method,
    stepsize,
    adjoint,
    outer_graph_type="id",
    outer_graph_adj=None,
    learnable_K=0,
    num_nodes=None,
    adj_power=None,
    lower_adj_power_index=None,
    args=None,
    **kwargs,
):

    control_gradient = dX_dt(torch.zeros(1, dtype=z0.dtype, device=z0.device))
    if control_gradient.shape[:-1] != z0.shape[:-1]:
        raise ValueError(
            "dX_dt did not return a tensor with the same number of batch dimensions as z0. dX_dt returned "
            "shape {} (meaning {} batch dimensions)), whilst z0 has shape {} (meaning {} batch "
            "dimensions)."
            "".format(
                tuple(control_gradient.shape),
                tuple(control_gradient.shape[:-1]),
                tuple(z0.shape),
                tuple(z0.shape[:-1]),
            )
        )

    if control_gradient.requires_grad and adjoint:
        raise ValueError(
            "Gradients do not backpropagate through the control with adjoint=True. (This is a limitation "
            "of the underlying torchdiffeq library.)"
        )
    odeint = torchdiffeq.odeint_adjoint if adjoint else torchdiffeq.odeint
    vectorfield_gde.add_dX_dt(dX_dt)
    init0 = (h0, z0, c0)
    out = odeint(
        func=vectorfield_gde,
        y0=init0,
        t=t,
        method=method,
        options={"step_size": stepsize},
    )
    return out[1], out[0], out[2]


def cdeint_gde_dev(
    vectorfield_gde,
    dX_dt,
    h0,
    z0,
    t,
    method,
    stepsize,
    adjoint,
    outer_graph_type="id",
    outer_graph_adj=None,
    learnable_K=0,
    num_nodes=None,
    adj_power=None,
    lower_adj_power_index=None,
    args=None,
    **kwargs,
):
    r"""Solves a system of controlled differential equations.

    Solves the controlled problem:
    ```
    z_t = z_{t_0} + \int_{t_0}^t f(z_s)dX_s
    ```
    where z is a tensor of any shape, and X is some controlling signal.

    Arguments:
        dX_dt: The control. This should be a callable. It will be evaluated with a scalar tensor with values
            approximately in [t[0], t[-1]]. (In practice variable step size solvers will often go a little bit outside
            this range as well.) Then dX_dt should return a tensor of shape (..., input_channels), where input_channels
            is some number of channels and the '...' is some number of batch dimensions.
        z0: The initial state of the solution. It should have shape (..., hidden_channels), where '...' is some number
            of batch dimensions.
        func: Should be an instance of `torch.nn.Module`. Describes the vector field f(z). Will be called with a tensor
            z of shape (..., hidden_channels), and should return a tensor of shape
            (..., hidden_channels, input_channels), where hidden_channels and input_channels are integers defined by the
            `hidden_shape` and `dX_dt` arguments as above. The '...' corresponds to some number of batch dimensions.
        t: a one dimensional tensor describing the times to range of times to integrate over and output the results at.
            The initial time will be t[0] and the final time will be t[-1].
        adjoint: A boolean; whether to use the adjoint method to backpropagate.
        **kwargs: Any additional kwargs to pass to the odeint solver of torchdiffeq. Note that empirically, the solvers
            that seem to work best are dopri5, euler, midpoint, rk4. Avoid all three Adams methods.

    Returns:
        The value of each z_{t_i} of the solution to the CDE z_t = z_{t_0} + \int_0^t f(z_s)dX_s, where t_i = t[i]. This
        will be a tensor of shape (len(t), ..., hidden_channels).
    """
    control_gradient = dX_dt(torch.zeros(1, dtype=z0.dtype, device=z0.device))
    if control_gradient.shape[:-1] != z0.shape[:-1]:
        raise ValueError(
            "dX_dt did not return a tensor with the same number of batch dimensions as z0. dX_dt returned "
            "shape {} (meaning {} batch dimensions)), whilst z0 has shape {} (meaning {} batch "
            "dimensions)."
            "".format(
                tuple(control_gradient.shape),
                tuple(control_gradient.shape[:-1]),
                tuple(z0.shape),
                tuple(z0.shape[:-1]),
            )
        )

    if control_gradient.requires_grad and adjoint:
        raise ValueError(
            "Gradients do not backpropagate through the control with adjoint=True. (This is a limitation "
            "of the underlying torchdiffeq library.)"
        )
    odeint = torchdiffeq.odeint_adjoint if adjoint else torchdiffeq.odeint
    vectorfield_gde.add_dX_dt(dX_dt)
    init0 = (h0, z0)
    out = odeint(
        func=vectorfield_gde,
        y0=init0,
        t=t,
        method=method,
        options={"step_size": stepsize},
    )
    return out[1], out[0]
