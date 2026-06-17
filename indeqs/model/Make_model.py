from vector_fields import *
from GCDE import *
from lib.activation_functions import get_activation


def make_model(args):
    if args.predictor_type == "NODE_decoder" and args.decoder_field == "fullFG":
        vector_field_f = FinalTanh_f(
            input_channels=args.input_dim,
            hidden_channels=args.hid_dim,
            hidden_hidden_channels=args.hid_hid_dim,
            num_hidden_layers=args.num_layers,
        )
        vector_field_g = VectorField_g(
            input_channels=args.input_dim,
            hidden_channels=args.hid_dim,
            hidden_hidden_channels=args.hid_hid_dim,
            num_hidden_layers=args.num_layers,
            num_nodes=args.num_nodes,
            cheb_k=args.cheb_k,
            embed_dim=args.embed_dim,
            g_type=args.g_type,
            graph_adj=args.graph_adj,
            adj_power=args.adj_power,
            lower_adj_power_index=args.lower_adj_power_index,
            args=args,
        )
        vector_field_control_horizon = ODE_control_horizon(
            channels_in=2,
            chanels_hidden=args.hidden_channels_control,
            num_hidden_layers=args.hidden_layers_control,
            channels_out=1,
            activation_c=get_activation(args.activation_c),
        )
        model = NeuralGCDE_fullFG(
            args,
            func_f=vector_field_f,
            func_g=vector_field_g,
            vector_field_control_horizon=vector_field_control_horizon,
            input_channels=args.input_dim,
            hidden_channels=args.hid_dim,
            output_channels=args.output_dim,
            initial=True,
            device=args.device,
            atol=1e-9,
            rtol=1e-7,
            solver=args.solver,
            step_size=args.solver_stepsize,
            adjoint=args.adjoint,
            outer_graph_type=args.outer_g_type,
            outer_graph_adj=args.outer_graph_adj,
            learnable_K=args.learnable_K,
            num_nodes=args.num_nodes,
            adj_power=args.adj_power,
            lower_adj_power_index=args.lower_adj_power_index,
            activation_ini=get_activation(args.activation_ini),
            activation_p=get_activation(args.activation_p),
        )
        return model, vector_field_f, vector_field_g, vector_field_control_horizon

    else:
        vector_field_f = FinalTanh_f(
            input_channels=args.input_dim,
            hidden_channels=args.hid_dim,
            hidden_hidden_channels=args.hid_hid_dim,
            num_hidden_layers=args.num_layers,
        )
        vector_field_g = VectorField_g(
            input_channels=args.input_dim,
            hidden_channels=args.hid_dim,
            hidden_hidden_channels=args.hid_hid_dim,
            num_hidden_layers=args.num_layers,
            num_nodes=args.num_nodes,
            cheb_k=args.cheb_k,
            embed_dim=args.embed_dim,
            g_type=args.g_type,
            graph_adj=args.graph_adj,
            adj_power=args.adj_power,
            lower_adj_power_index=args.lower_adj_power_index,
            args=args,
        )
        model = NeuralGCDE(
            args,
            func_f=vector_field_f,
            func_g=vector_field_g,
            input_channels=args.input_dim,
            hidden_channels=args.hid_dim,
            output_channels=args.output_dim,
            initial=True,
            device=args.device,
            atol=1e-9,
            rtol=1e-7,
            solver=args.solver,
            step_size=args.solver_stepsize,
            adjoint=args.adjoint,
            outer_graph_type=args.outer_g_type,
            outer_graph_adj=args.outer_graph_adj,
            learnable_K=args.learnable_K,
            num_nodes=args.num_nodes,
            adj_power=args.adj_power,
            lower_adj_power_index=args.lower_adj_power_index,
            activation_ini=get_activation(args.activation_ini),
        )
        return model, vector_field_f, vector_field_g
