import os
import sys
from ast import literal_eval

file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(file_dir)
sys.path.append(file_dir)

import torch
import numpy as np
import torch.nn as nn
import argparse
import configparser
import time

from model.BasicTrainer_cde import Trainer
from lib.TrainInits import init_seed
from lib.dataloader import get_dataloader_cde
from lib.TrainInits import log_model_parameters
import os
from os.path import join
from Make_model import make_model
from torch.utils.tensorboard import SummaryWriter
from lib.logger import get_logger

# from lib.dataloader import get_dataloader_unknown_test
from lib.dataloader import get_dataloader_cde_ctrl_loss
# *************************************************************************#

MODE = "train"
DEBUG = "False"
MODEL = "GCDE"
CONFIG = "random_pulse"  #'solp_traffic_march'


from lib.metrics import MAE_torch


def masked_mae_loss(scaler, mask_value):
    def loss(preds, labels):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mae

    return loss


# argument parser
args = argparse.ArgumentParser(description="arguments")
args.add_argument("--configfile", default="./{}.conf".format(CONFIG), type=str)

args.add_argument("--dataset", default=None, type=str)
args.add_argument("--datasetname", default=None, type=str)
args.add_argument("--mode", default=MODE, type=str)
args.add_argument("--device", default=0, type=int, help="indices of GPUs")
args.add_argument("--debug", default=DEBUG, type=eval)
args.add_argument("--model", default=MODEL, type=str)
args.add_argument("--cuda", default=True, type=bool)
args.add_argument("--comment", default="No", type=str)
args.add_argument("--pre_trained_model_path", default=None, type=str)
args.add_argument("--graph_data", default=None, type=str)
args.add_argument("--continue_train_path", default=None, type=str)
args.add_argument("--precision", default="float32", type=str)

# data
args.add_argument("--val_ratio", default=None, type=float)
args.add_argument("--test_ratio", default=None, type=float)
args.add_argument("--lag", default=None, type=int)
args.add_argument("--horizon", default=None, type=int)
args.add_argument("--stride", default=None, type=int)
args.add_argument("--num_nodes", default=None, type=int)
args.add_argument("--tod", default=None, type=eval)
args.add_argument("--normalizer", default=None, type=str)
args.add_argument("--column_wise", default=None, type=eval)
args.add_argument("--default_graph", default=None, type=eval)
args.add_argument("--control_type", default=None, type=str)

# model
args.add_argument("--model_type", default=None, type=str)
args.add_argument("--g_type", default=None, type=str)
args.add_argument("--outer_g_type", default=None, type=str)
args.add_argument("--adj_power", default=None, type=int)
args.add_argument("--lower_adj_power_index", default=None, type=int)
args.add_argument("--input_dim", default=None, type=int)
args.add_argument("--output_dim", default=None, type=int)
args.add_argument("--embed_dim", default=None, type=int)
args.add_argument("--hid_dim", default=None, type=int)
args.add_argument("--hid_hid_dim", default=None, type=int)
args.add_argument("--hidden_channels_control", default=None, type=int)
args.add_argument("--p_hidden_channels", default=None, type=int)
args.add_argument("--num_layers", default=None, type=int)
args.add_argument("--num_layers_p", default=None, type=int)
args.add_argument("--hidden_layers_control", default=None, type=int)
args.add_argument(
    "--predictor_type",
    default=None,
    type=str,
    help="select 'standard_conv' for convolutional head and 'NODE_decoder' for continuous decoder",
)
args.add_argument("--prepare_initial_shape", default=None, type=str)
args.add_argument(
    "--decoder_field",
    default="f",
    type=str,
    help="Which continuous decoder when using NODE_decoder: 'g' or 'fullFG'",
)
args.add_argument(
    "--decoder_control_trainable",
    default=False,
    type=eval,
    help="Whether the decoder control vector is trainable (True) or fixed (False)",
)

args.add_argument(
    "--activation_p",
    default=None,
    type=str,
    help="Activation name: relu, leaky_relu, gelu, silu, tanh, elu, mish, relu6",
)
args.add_argument(
    "--activation_c",
    default=None,
    type=str,
    help="Activation name: relu, leaky_relu, gelu, silu, tanh, elu, mish, relu6",
)
args.add_argument(
    "--activation_ini",
    default=None,
    type=str,
    help="Activation name: relu, leaky_relu, gelu, silu, tanh, elu, mish, relu6",
)
args.add_argument("--cheb_k", default=None, type=int)
args.add_argument("--solver", default=None, type=str)
args.add_argument("--solver_stepsize", default=None, type=float)
args.add_argument("--adjoint", default=None, type=str)
args.add_argument("--sparse", default=None, type=str)
args.add_argument("--learnable_K", default=None, type=int)
args.add_argument("--z_loss_elements", default=None, type=str)
args.add_argument("--c_loss_train", default=None, type=str)
args.add_argument("--c_loss_val", default=None, type=str)
args.add_argument("--c_loss_elements", default=None, type=str)
args.add_argument("--c_loss_scaling", default=None, type=str)

# train
args.add_argument("--loss_func", default=None, type=str)
args.add_argument("--seed", default=None, type=int)
args.add_argument("--batch_size", default=None, type=int)
args.add_argument("--epochs", default=None, type=int)
args.add_argument("--lr_init", default=None, type=float)
args.add_argument("--weight_decay", default=None, type=eval)
args.add_argument("--lr_decay", default=None, type=eval)
args.add_argument("--lr_decay_rate", default=None, type=float)
args.add_argument("--lr_decay_step", default=None, type=str)
args.add_argument("--lr_cyclic", default=None, type=eval)
args.add_argument("--lr_cyclic_base", default=None, type=float)
args.add_argument("--lr_cyclic_max", default=None, type=float)
args.add_argument("--lr_reduce_on_plateau", default=None, type=eval)
args.add_argument("--lr_onecycle", default=None, type=eval)
args.add_argument("--lr_max", default=None, type=float)
args.add_argument("--oc_pct_start", default=None, type=float)
args.add_argument("--div_factor", default=None, type=float)
args.add_argument("--final_div_factor", default=None, type=float)
args.add_argument("--early_stop", default=None, type=eval)
args.add_argument("--early_stop_patience", default=None, type=int)
args.add_argument("--grad_norm", default=None, type=eval)
args.add_argument("--max_grad_norm", default=None, type=float)
args.add_argument("--teacher_forcing", default=None, type=bool)
args.add_argument(
    "--real_value", default=None, type=eval, help="use real value for loss calculation"
)
args.add_argument("--initialization", default=None, type=str)
args.add_argument("--init_gain", default=None, type=float)
args.add_argument("--missing_test", default=False, type=bool)
args.add_argument("--missing_rate", default=0.1, type=float)
args.add_argument("--n_dp_gpus", default=1, type=int)
args.add_argument("--checkpoint_freq", default=100, type=int)
args.add_argument(
    "--train_on_original_nodes_only",
    default=False,
    type=eval,
    help="if True, compute training loss only on the first original_node_num nodes",
)
args.add_argument(
    "--train_on_given_indices",
    default=False,
    type=eval,
    help="if True, compute training loss only on nodes listed in node_indices",
)

# test comment
args.add_argument("--mae_thresh", default=None, type=eval)
args.add_argument("--mape_thresh", default=None, type=float)
args.add_argument(
    "--spatial_resolution_test",
    default=False,
    type=eval,
    help="if True, evaluate only on the first original_node_num nodes",
)
args.add_argument(
    "--original_node_num",
    default=None,
    type=int,
    help="number of original nodes to use for evaluation/validation when spatial_resolution_test is True",
)
args.add_argument(
    "--node_indices",
    default=None,
    type=str,
    help="comma-separated list of node indices (0-based) to use for masking nodes during train/val/test",
)

args.add_argument("--model_path", default="", type=str)

# log
args.add_argument("--log_dir", default=None, type=str)
args.add_argument("--log_step", default=None, type=int)
args.add_argument("--plot", default=None, type=eval)

args.add_argument("--tensorboard", action="store_true", help="tensorboard")

args = args.parse_args()
# get configuration
print("Read configuration file: %s" % (args.configfile))
# config = configparser.ConfigParser()
config = configparser.ConfigParser(converters={"any": lambda x: literal_eval(x)})
config.read(args.configfile)

data_args = {
    "val_ratio": config.getany("data", "val_ratio"),
    "test_ratio": config.getany("data", "test_ratio"),
    "lag": config.getany("data", "lag"),
    "horizon": config.getany("data", "horizon"),
    "stride": config.getany("data", "stride"),
    "num_nodes": config.getany("data", "num_nodes"),
    "tod": config.getany("data", "tod"),
    "normalizer": config.getany("data", "normalizer"),
    "column_wise": config.getany("data", "column_wise"),
    "default_graph": config.getany("data", "default_graph"),
    "graph_data": None,
    "continue_train_path": None,
    "control_type": None,
}

model_args = {
    "model_type": config.getany("model", "type"),
    "g_type": config.getany("model", "g_type"),
    "outer_g_type": config.getany("model", "outer_g_type"),
    "adj_power": config.getany("model", "adj_power"),
    "lower_adj_power_index": config.getany("model", "lower_adj_power_index"),
    "input_dim": config.getany("model", "input_dim"),
    "output_dim": config.getany("model", "output_dim"),
    "embed_dim": config.getany("model", "embed_dim"),
    "hid_dim": config.getany("model", "hid_dim"),
    "hid_hid_dim": config.getany("model", "hid_hid_dim"),
    "p_hidden_channels": config.getany("model", "p_hidden_channels"),
    "hidden_channels_control": config.getany("model", "p_hidden_channels"),
    "prepare_initial_shape": config.getany("model", "prepare_initial_shape"),
    "num_layers": config.getany("model", "num_layers"),
    "num_layers_p": config.getany("model", "num_layers_p"),
    "activation_p": config.getany("model", "activation_p"),
    "hidden_layers_control": config.getany("model", "hidden_layers_control"),
    "activation_c": config.getany("model", "activation_c"),
    "activation_ini": config.getany("model", "activation_ini"),
    "cheb_k": config.getany("model", "cheb_order"),
    "solver": config.getany("model", "solver"),
    "solver_stepsize": config.getany("model", "solver_stepsize"),
    "adjoint": True,
    "sparse": config.getany("model", "sparse"),
}

train_args = {
    "loss_func": config.getany("train", "loss_func"),
    "seed": config.getany("train", "seed"),
    "batch_size": config.getany("train", "batch_size"),
    "epochs": config.getany("train", "epochs"),
    "lr_init": config.getany("train", "lr_init"),
    "weight_decay": config.getany("train", "weight_decay"),
    "lr_decay": config.getany("train", "lr_decay"),
    "lr_decay_rate": config.getany("train", "lr_decay_rate"),
    "lr_decay_step": config.getany("train", "lr_decay_step"),
    "lr_cyclic": config.getany("train", "lr_cyclic"),
    "lr_cyclic_base": config.getany("train", "lr_cyclic_base"),
    "lr_cyclic_max": config.getany("train", "lr_cyclic_max"),
    "lr_onecycle": config.getany("train", "lr_onecycle"),
    "lr_max": config.getany("train", "lr_max"),
    "oc_pct_start": config.getany("train", "oc_pct_start"),
    "final_div_factor": 10_000,
    "div_factor": 25.0,
    "lr_cyclic_max": config.getany("train", "lr_cyclic_max"),
    "lr_cyclic_max": config.getany("train", "lr_cyclic_max"),
    "lr_cyclic_max": config.getany("train", "lr_cyclic_max"),
    "lr_reduce_on_plateau": config.getany("train", "lr_reduce_on_plateau"),
    "early_stop": config.getany("train", "early_stop"),
    "early_stop_patience": config.getany("train", "early_stop_patience"),
    "grad_norm": config.getany("train", "grad_norm"),
    "max_grad_norm": config.getany("train", "max_grad_norm"),
    "teacher_forcing": False,
    "real_value": config.getany("train", "real_value"),
    "initialization": config.getany("train", "initialization"),
    "init_gain": config.getany("train", "init_gain"),
    "z_loss_elements": config.getany("train", "z_loss_elements"),
    "c_loss_train": config.getany("train", "c_loss_train"),
    "c_loss_val": config.getany("train", "c_loss_val"),
    "c_loss_elements": config.getany("train", "c_loss_elements"),
    "c_loss_scaling": config.getany("train", "c_loss_scaling"),
    "learnable_K": config.getany("train", "learnable_K"),
}

test_args = {
    "mae_thresh": config.getany("test", "mae_thresh"),
    "mape_thresh": config.getany("test", "mape_thresh"),
    "pre_trained_model_path": None,
    "node_indices": None,
}

log_args = {
    "log_dir": "../runs",
    "log_step": config.getany("log", "log_step"),
    "plot": config.getany("log", "plot"),
}

misc_args = {"default_graph": None, "train_on_given_indices": False}

# Default argument values:
# args_dict = vars(args)

# for all args that are none, choose arg from config:
config_defaults = {
    **data_args,
    **model_args,
    **train_args,
    **test_args,
    **log_args,
    **misc_args,
}
for key, value in vars(args).items():  # args_dict.items():
    if value is None and key in config_defaults:
        vars(args)[key] = config_defaults[key]

# if not provided explicitly, fall back to using all nodes for evaluation
if args.original_node_num is None:
    args.original_node_num = args.num_nodes

# parse node_indices string into a list of integer indices (0-based)
if isinstance(getattr(args, "node_indices", None), str) and args.node_indices:
    try:
        parsed_indices = [
            int(idx.strip())
            for idx in args.node_indices.split(",")
            if idx.strip() != ""
        ]
        args.node_indices = parsed_indices if parsed_indices else None
    except ValueError:
        raise ValueError(
            "node_indices must be a comma-separated list of integers, e.g. '0,1,5'"
        )
else:
    args.node_indices = None

init_seed(int(args.seed))


# print(args) #config log path

# Storage directory for run data
save_name = (
    time.strftime("%Y-%m-%d-%Hh%Mm")
    + "_"
    + "out_g{"
    + args.outer_g_type
    + "}_"
    + args.g_type
    + "_"
    + "seed{"
    + str(args.seed)
    + "}"
)

# Logging directory
log_dir = join(args.log_dir, args.datasetname, save_name)
args.log_dir = log_dir

if args.continue_train_path:
    args.log_dir = args.continue_train_path

if os.path.isdir(args.log_dir) == False and not args.debug:
    os.makedirs(args.log_dir, exist_ok=True)
args.logger = get_logger(args.log_dir, name=args.model, debug=args.debug)

if os.path.exists(args.log_dir):
    args.logger.info("has model save path")


if args.tensorboard:
    summary_writer: SummaryWriter = SummaryWriter(args.log_dir)
else:
    summary_writer = None


# Multi gpu case (data parallel):
if args.n_dp_gpus == 1:
    args.rank = 0

    def main_single_gpu():
        # grad scaler
        args.gradscaler = torch.GradScaler()
        assert args.precision in ["float16", "float32", "bfloat16"], (
            "precision argument must be 'float32', 'float16', 'bfloat16'"
        )
        if args.precision == "float32":
            args.precision_type = torch.float32
        elif args.precision == "float16":
            args.precision_type = torch.float16
        elif args.precision == "bfloat16":
            args.precision_type = torch.bfloat16

        # graph specs of model
        if args.g_type in ["rtg", "gnn", "lgc"]:
            assert args.graph_data is not None, "No graph_data specified"
            try:
                args.graph_adj = torch.from_numpy(np.load(args.graph_data)["rtg"])
            except:
                try:
                    args.graph_adj = torch.from_numpy(np.load(args.graph_data)["A"])
                except:
                    print("no adjacency matrix found in tested keys")
        else:
            args.graph_adj = None

        if args.outer_g_type in ["urtg", "rtg", "wrtg", "lgc"]:
            assert args.graph_data is not None, "No graph_data specified"
            if args.outer_g_type == "lgc":
                args.outer_graph_adj = torch.from_numpy(
                    np.load(args.graph_data)["rtg"]
                ).to(args.rank)
            else:
                try:
                    args.outer_graph_adj = torch.from_numpy(
                        np.load(args.graph_data)[args.outer_g_type]
                    ).to(args.rank)
                except:
                    args.outer_graph_adj = torch.from_numpy(
                        np.load(args.graph_data)["A"]
                    ).to(args.rank)
            if args.sparse:
                args.outer_graph_adj = (
                    args.outer_graph_adj.to(float).to_sparse().coalesce()
                )

        else:
            args.outer_graph_adj = None

        # GPU
        GPU_NUM = int(args.device)
        device = torch.device(f"cuda:{GPU_NUM}" if torch.cuda.is_available() else "cpu")
        torch.cuda.set_device(device)  # change allocation of current GPU

        # init model
        if args.model_type == "type1":
            if args.predictor_type == "NODE_decoder" and args.decoder_field == "fullFG":
                model, vector_field_f, vector_field_g, vector_field_control_horizon = (
                    make_model(args)
                )
            elif args.predictor_type == "standard_conv" or args.decoder_field == "g":
                model, vector_field_f, vector_field_g = make_model(args)
        elif args.model_type == "type1_temporal":
            model, vector_field_f = make_model(args)
        elif args.model_type == "type1_spatial":
            model, vector_field_g = make_model(args)
        else:
            raise ValueError("Check args.model_type")

        model = model.to(args.device)
        # For data parallel on multiple gpus

        if args.model_type == "type1_temporal":
            vector_field_f = vector_field_f.to(args.device)
            vector_field_g = None
        elif args.model_type == "type1_spatial":
            vector_field_f = None
            vector_field_g = vector_field_g.to(args.device)
        elif args.model_type == "type1":
            vector_field_f = vector_field_f.to(args.device)
            vector_field_g = vector_field_g.to(args.device)
            if args.predictor_type == "NODE_decoder" and args.decoder_field == "fullFG":
                vector_field_control_horizon = vector_field_control_horizon.to(
                    args.device
                )
            elif args.predictor_type == "standard_conv" or args.decoder_field == "g":
                vector_field_control_horizon = None

        args.logger.info(f"{model}")

        if args.initialization == "xavier":
            for p in model.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p, gain=args.init_gain)
                else:
                    nn.init.uniform_(p, a=0, b=args.init_gain)
            if args.learnable_K > 0:
                with torch.no_grad():
                    init_tensor = -4 * torch.ones(args.learnable_K + 1)
                    init_tensor[0] = 0
                    # model.func_g.adj_coeffs.copy_(torch.zeros(args.learnable_K + 1))
                    model.func_g.adj_coeffs.copy_(init_tensor)
        elif args.initialization == "zeros":
            for p in model.parameters():
                nn.init.zeros_(p)

        log_model_parameters(args.logger, model, only_num=False)

        # load dataset
        if args.predictor_type == "NODE_decoder" and args.decoder_field == "fullFG":
            train_loader, val_loader, test_loader, scaler, times = (
                get_dataloader_cde_ctrl_loss(
                    args,
                    normalizer=args.normalizer,
                    tod=args.tod,
                    dow=False,
                    weather=False,
                    single=False,
                )
            )
        else:
            train_loader, val_loader, test_loader, scaler, times = get_dataloader_cde(
                args,
                normalizer=args.normalizer,
                tod=args.tod,
                dow=False,
                weather=False,
                single=False,
            )

        # init loss function, optimizer
        if args.loss_func == "mask_mae":
            loss = masked_mae_loss(scaler, mask_value=0.0)
        elif args.loss_func == "mae":
            loss = torch.nn.L1Loss().to(args.device)
        elif args.loss_func == "mse":
            loss = torch.nn.MSELoss().to(args.device)
        elif args.loss_func == "huber_loss":
            loss = torch.nn.HuberLoss(delta=1.0).to(args.device)
        else:
            raise ValueError

        optimizer = torch.optim.Adam(
            params=model.parameters(), lr=args.lr_init, weight_decay=args.weight_decay
        )

        lr_scheduler = None
        if args.lr_decay:
            print("Applying learning rate decay.")
            lr_decay_steps = [int(i) for i in list(args.lr_decay_step.split(","))]
            lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer, milestones=lr_decay_steps, gamma=args.lr_decay_rate
            )
        if args.lr_cyclic:
            print("Applying cycling learning rate scheduler")
            lr_scheduler = torch.optim.lr_scheduler.CyclicLR(
                optimizer=optimizer,
                base_lr=args.lr_cyclic_base,
                max_lr=args.lr_cyclic_max,
                cycle_momentum=False,
            )
        if args.lr_reduce_on_plateau:
            print("Applying learning rate reduction on plateau")
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer=optimizer
            )

        if args.lr_onecycle:
            args.logger.info("Applying onecycle learning rate schedule")
            lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer=optimizer,
                max_lr=args.lr_max,
                steps_per_epoch=len(train_loader),
                epochs=args.epochs,
                pct_start=args.oc_pct_start,
                div_factor=args.div_factor,
                final_div_factor=args.div_factor,
            )

        # specify trainer
        if args.continue_train_path:
            # Load checkpoint if available
            checkpoint = torch.load(
                join(args.continue_train_path, "last_checkpoint.pth")
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.lr_init
            args.logger.info("Learning rate is set to {}".format(args.lr_init))

            args.epoch = checkpoint["epoch"]
            args.current_loss = checkpoint["loss"]

        trainer = Trainer(
            model,
            vector_field_f,
            vector_field_g,
            loss,
            optimizer,
            train_loader,
            val_loader,
            test_loader,
            scaler,
            args,
            lr_scheduler,
            args.device,
            times,
            summary_writer,
        )

        # start training
        if args.mode == "train":
            trainer.train()

        elif args.mode == "test":
            model.load_state_dict(torch.load(args.pre_trained_model_path))
            print("Load saved model")
            trainer.test(
                model,
                trainer.args,
                test_loader,
                scaler,
                trainer.logger,
                args.pre_trained_model_path,
                times,
            )

        else:
            raise ValueError


if __name__ == "__main__":
    if args.n_dp_gpus == 1:
        main_single_gpu()
    if args.n_dp_gpus > 1:
        mp.spawn(main_dp_multi_gpu, args=(args.n_dp_gpus,), nprocs=args.n_dp_gpus)
