import torch
import torch.nn as nn
import controldiffeq
from torchdiffeq import odeint_adjoint
from vector_fields import *


class DecoderFromVectorField(nn.Module):
    """Wrap a vector field so it can be used as an ODE decoder sharing temporal dynamics."""

    def __init__(self, vector_field, control_dim, hidden_dim, trainable_control):
        super().__init__()
        self.vector_field = vector_field
        self.trainable_control = trainable_control
        if trainable_control:
            # Control vector contracts func_f output; learnable so decoder can adapt.
            self.control_net = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.Tanh(),
                nn.Linear(64, control_dim),
            )
        else:
            # Fixed control; no extra learnable parameters beyond shared vector field.
            control = torch.ones(1, 1, control_dim)
            self.register_buffer("control", control)

    def forward(self, t, p):
        if self.trainable_control:
            ctrl = self.control_net(p)
        else:
            ctrl = self.control.expand(p.size(0), p.size(1), -1)

        vf = self.vector_field(p)  # (..., hidden, control_dim)
        return (vf @ ctrl.unsqueeze(-1)).squeeze(-1)


class NeuralGCDE_fullFG(nn.Module):
    def __init__(
        self,
        args,
        func_f,
        func_g,
        vector_field_control_horizon,
        input_channels,
        hidden_channels,
        output_channels,
        initial,
        device,
        atol,
        rtol,
        solver,
        step_size,
        adjoint,
        outer_graph_type,
        outer_graph_adj,
        learnable_K,
        num_nodes,
        adj_power,
        lower_adj_power_index,
        activation_ini: nn.Module,
        activation_p: nn.Module,
    ):
        super(NeuralGCDE_fullFG, self).__init__()
        self.args = args
        self.num_node = args.num_nodes
        self.input_dim = input_channels
        self.hidden_dim = hidden_channels
        self.output_dim = output_channels
        self.horizon = args.horizon
        self.num_layers = args.num_layers
        self.activation_ini = activation_ini
        self.activation_p = activation_p
        self.decoder_field = args.decoder_field
        self.solver_stepsize = step_size

        self.vectorfield_gde = controldiffeq.VectorFieldGDE_dev_fullFG(
            None,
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
        )

        self.default_graph = args.default_graph

        self.solver = solver
        self.adjoint = adjoint
        self.atol = atol
        self.rtol = rtol
        self.outer_graph_type = outer_graph_type
        self.outer_graph_adj = outer_graph_adj
        self.learnable_K = learnable_K
        self.adj_power = adj_power
        self.lower_adj_power_index = lower_adj_power_index
        self.num_nodes = num_nodes
        self.predictor_type = args.predictor_type

        self.end_affine = nn.Linear(self.hidden_dim, 1)
        # used to extend the integration domain into the prediction time window
        self.times_full = torch.linspace(
            0, args.lag + args.horizon - 1, args.lag + args.horizon
        ).to(self.args.rank, dtype=torch.float)

        self.init_type = "fc"
        if self.init_type == "fc":
            self.initial_h = torch.nn.Linear(self.input_dim, self.hidden_dim)
            self.initial_z = torch.nn.Linear(self.input_dim, self.hidden_dim)
        elif self.init_type == "conv":
            self.start_conv_h = nn.Conv2d(
                in_channels=input_channels,
                out_channels=hidden_channels,
                kernel_size=(1, 1),
            )
            self.start_conv_z = nn.Conv2d(
                in_channels=input_channels,
                out_channels=hidden_channels,
                kernel_size=(1, 1),
            )

    def forward(self, times, coeffs):

        spline = controldiffeq.NaturalCubicSpline(times, coeffs)
        if self.init_type == "fc":
            h0 = self.initial_h(spline.evaluate(times[0]))
            z0 = self.initial_z(spline.evaluate(times[0]))
        elif self.init_type == "conv":
            h0 = (
                self.start_conv_h(
                    spline.evaluate(times[0]).transpose(1, 2).unsqueeze(-1)
                )
                .transpose(1, 2)
                .squeeze()
            )
            z0 = (
                self.start_conv_z(
                    spline.evaluate(times[0]).transpose(1, 2).unsqueeze(-1)
                )
                .transpose(1, 2)
                .squeeze()
            )

        c0 = spline.evaluate(times[0])[..., 1].unsqueeze(-1)
        times = self.times_full

        z_t, _, c_t = controldiffeq.cdeint_gde_dev_fullFG(
            self.vectorfield_gde,
            dX_dt=spline.derivative,
            h0=h0,
            z0=z0,
            c0=c0,
            t=times,
            method=self.solver,
            stepsize=self.solver_stepsize,
            atol=self.atol,
            rtol=self.rtol,
            adjoint=self.adjoint,
            outer_graph_type=self.outer_graph_type,
            outer_graph_adj=self.outer_graph_adj,
            learnable_K=self.learnable_K,
            adj_power=self.adj_power,
            lower_adj_power_index=self.lower_adj_power_index,
            num_nodes=self.num_nodes,
            args=self.args,
        )

        z_T = z_t[-1:, ...].transpose(0, 1)
        output = self.end_affine(z_t)
        output = output.transpose(0, 1)
        c_t = c_t.transpose(0, 1)

        return output, z_T, c_t


class NeuralGCDE(nn.Module):
    def __init__(
        self,
        args,
        func_f,
        func_g,
        input_channels,
        hidden_channels,
        output_channels,
        initial,
        device,
        atol,
        rtol,
        solver,
        step_size,
        adjoint,
        outer_graph_type,
        outer_graph_adj,
        learnable_K,
        num_nodes,
        adj_power,
        lower_adj_power_index,
        activation_ini: nn.Module,
    ):
        super(NeuralGCDE, self).__init__()
        self.args = args
        self.num_node = args.num_nodes
        self.input_dim = input_channels
        self.hidden_dim = hidden_channels
        self.output_dim = output_channels
        self.horizon = args.horizon
        self.num_layers = args.num_layers
        self.decoder_field = args.decoder_field
        self.solver_stepsize = step_size

        self.vectorfield_gde = controldiffeq.VectorFieldGDE_dev(
            None,
            func_f,
            func_g,
            outer_graph_type,
            outer_graph_adj,
            learnable_K,
            num_nodes,
            adj_power,
            lower_adj_power_index,
            args,
        )
        self.decoder_control_trainable = bool(
            getattr(args, "decoder_control_trainable", True)
        )
        print("SELF DECODER TRAINALBEL:", self.decoder_control_trainable)

        self.default_graph = args.default_graph

        self.solver = solver
        self.adjoint = adjoint
        self.atol = atol
        self.rtol = rtol
        self.outer_graph_type = outer_graph_type
        self.outer_graph_adj = outer_graph_adj
        self.learnable_K = learnable_K
        self.adj_power = adj_power
        self.lower_adj_power_index = lower_adj_power_index
        self.num_nodes = num_nodes
        self.predictor_type = args.predictor_type

        if self.predictor_type == "standard_conv":
            print('selected predictor type: "standard_conv"')
            self.end_conv = nn.Conv2d(
                1,
                args.horizon * self.output_dim,
                kernel_size=(1, self.hidden_dim),
                bias=True,
            )
        else:
            print('selected predictor type: "NODE_decoder"')
            self.activation_ini = activation_ini
            self.end_affine = nn.Linear(self.hidden_dim, 1)
            self.times_horizon = torch.linspace(0, args.horizon - 1, args.horizon).to(
                self.args.rank, dtype=torch.float
            )
            if args.prepare_initial_shape == "linear":
                self.prepare_initial = torch.nn.Linear(self.hidden_dim, self.hidden_dim)
            elif args.prepare_initial_shape == "MLP":
                self.prepare_initial = nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    self.activation_p,
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                )
            else:
                self.prepare_initial = None

            if self.decoder_field == "g":
                self.decoder_from_vector = DecoderFromVectorField(
                    self.vectorfield_gde.func_g,
                    hidden_channels,
                    hidden_channels,
                    trainable_control=self.decoder_control_trainable,
                )

        self.init_type = "fc"
        if self.init_type == "fc":
            self.initial_h = torch.nn.Linear(self.input_dim, self.hidden_dim)
            self.initial_z = torch.nn.Linear(self.input_dim, self.hidden_dim)
        elif self.init_type == "conv":
            self.start_conv_h = nn.Conv2d(
                in_channels=input_channels,
                out_channels=hidden_channels,
                kernel_size=(1, 1),
            )
            self.start_conv_z = nn.Conv2d(
                in_channels=input_channels,
                out_channels=hidden_channels,
                kernel_size=(1, 1),
            )

    def forward(self, times, coeffs):
        spline = controldiffeq.NaturalCubicSpline(times, coeffs)
        if self.init_type == "fc":
            h0 = self.initial_h(spline.evaluate(times[0]))
            z0 = self.initial_z(spline.evaluate(times[0]))
        elif self.init_type == "conv":
            h0 = (
                self.start_conv_h(
                    spline.evaluate(times[0]).transpose(1, 2).unsqueeze(-1)
                )
                .transpose(1, 2)
                .squeeze()
            )
            z0 = (
                self.start_conv_z(
                    spline.evaluate(times[0]).transpose(1, 2).unsqueeze(-1)
                )
                .transpose(1, 2)
                .squeeze()
            )

        z_t, h_t = controldiffeq.cdeint_gde_dev(
            self.vectorfield_gde,
            dX_dt=spline.derivative,
            h0=h0,
            z0=z0,
            t=times,
            method=self.solver,
            stepsize=self.solver_stepsize,
            atol=self.atol,
            rtol=self.rtol,
            adjoint=self.adjoint,
            outer_graph_type=self.outer_graph_type,
            outer_graph_adj=self.outer_graph_adj,
            learnable_K=self.learnable_K,
            adj_power=self.adj_power,
            lower_adj_power_index=self.lower_adj_power_index,
            num_nodes=self.num_nodes,
            args=self.args,
        )

        z_T = z_t[-1:, ...].transpose(0, 1)

        if self.predictor_type == "standard_conv":
            output = self.end_conv(z_T)
            output = output.squeeze(-1).reshape(
                -1, self.horizon, self.output_dim, self.num_node
            )
            output = output.permute(0, 1, 3, 2)
        else:
            if self.args.prepare_initial_shape == "None":
                p0 = z_T[:, 0, :, :]
            else:
                p0 = self.prepare_initial(z_T[:, 0, :, :])

            if self.decoder_field == "g":
                p_t = odeint_adjoint(
                    self.decoder_from_vector, p0, self.times_horizon, method="rk4"
                )

            output = self.end_affine(p_t)
            output = output.transpose(0, 1)

        return output, z_T
