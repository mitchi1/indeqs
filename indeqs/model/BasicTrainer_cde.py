import torch
import math
import os
import time
import copy
import numpy as np
from lib.metrics import All_Metrics
from lib.TrainInits import print_model_parameters


class Trainer(object):
    def __init__(
        self,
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
        device,
        times,
        w,
    ):
        super(Trainer, self).__init__()
        self.model = model
        self.vector_field_f = vector_field_f
        self.vector_field_g = vector_field_g
        self.loss = loss
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.args = args
        self.lr_scheduler = lr_scheduler
        self.train_per_epoch = len(train_loader)
        if val_loader != None:
            self.val_per_epoch = len(val_loader)
        self.best_path = os.path.join(self.args.log_dir, "best_model.pth")
        self.last_checkpoint_path = os.path.join(
            self.args.log_dir, "last_checkpoint.pth"
        )
        self.loss_figure_path = os.path.join(self.args.log_dir, "loss.png")

        self.logger = args.logger
        self.logger.info("Experiment log path in: {}".format(args.log_dir))
        total_param = print_model_parameters(model, only_num=False)
        for arg, value in sorted(vars(args).items()):
            self.logger.info("Argument %s: %r", arg, value)
        self.logger.info(self.model)
        self.logger.info("Total params: {}".format(str(total_param)))
        self.device = device
        self.times = times.to(self.args.rank, dtype=torch.float)
        self.w = w

        if self.args.continue_train_path:
            self.args.start_epoch = self.args.epoch + 1
            self.args.end_epoch = self.args.epoch + self.args.epochs

        else:
            self.args.start_epoch = 1
            self.args.end_epoch = self.args.epochs

    def log_params(self, model, step, every, full, max_elems=8):
        if step % every != 0:
            return

        print(f"\n=== PARAMS @ step {step} ===")
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p is None:
                    continue
                # common: focus on weights/biases only
                if not (name.endswith("weight") or name.endswith("bias")):
                    continue

                if full:
                    # full tensor print (can be HUGE)
                    print(f"{name} shape={tuple(p.shape)}\n{p}\n")
                else:
                    # lightweight stats
                    flat = p.detach().view(-1)
                    sample = flat[:max_elems].cpu()
                    print(
                        f"{name:60s} shape={tuple(p.shape)} "
                        f"mean={p.mean().item():+.3e} std={p.std().item():+.3e} "
                        f"min={p.min().item():+.3e} max={p.max().item():+.3e} "
                        f"sample={sample.tolist()}"
                    )

    def plot_one(self, ax, x, y, ls, color):
        ax.plot(x, y, ls, color=color)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)

    def val_epoch(self, epoch, val_dataloader):
        self.model.eval()
        total_val_loss = 0

        with torch.no_grad():
            for count, batch_meta in enumerate(val_dataloader):
                batch = tuple(b.to(self.device, dtype=torch.float) for b in batch_meta)
                if (
                    self.args.predictor_type == "NODE_decoder"
                    and self.args.decoder_field == "fullFG"
                ):
                    valid_coeffs, _, lag, target = (
                        batch[:4],
                        batch[4:8],
                        batch[8],
                        batch[9],
                    )
                    label = target[..., : self.args.output_dim].to(self.args.rank)
                    label_lag = lag[..., : self.args.output_dim].to(self.args.rank)
                    output, _, c_t = self.model(self.times, valid_coeffs)
                else:
                    *valid_coeffs, target = batch
                    label = target[..., : self.args.output_dim].to(self.args.rank)
                    output, _ = self.model(self.times, valid_coeffs)

                # optionally restrict validation to a subset of nodes:
                # 1) if explicit node_indices are provided, use them;
                # 2) otherwise, when spatial_resolution_test is True, keep only the first original_node_num nodes.
                if getattr(self.args, "node_indices", None):
                    node_idx = self.args.node_indices
                    label = label[:, :, node_idx, :]
                    output = output[:, :, node_idx, :]
                    if (
                        self.args.predictor_type == "NODE_decoder"
                        and self.args.decoder_field == "fullFG"
                    ):
                        label_lag = label_lag[:, :, node_idx, :]
                        c_t = c_t[:, :, node_idx, :]
                elif (
                    self.args.spatial_resolution_test
                    and self.args.original_node_num is not None
                ):
                    max_nodes = min(self.args.original_node_num, label.shape[2])
                    label = label[:, :, :max_nodes, :]
                    output = output[:, :, :max_nodes, :]
                    if (
                        self.args.predictor_type == "NODE_decoder"
                        and self.args.decoder_field == "fullFG"
                    ):
                        label_lag = label_lag[:, :, :max_nodes, :]
                        c_t = c_t[:, :, :max_nodes, :]

                if self.args.real_value:
                    label = self.scaler.inverse_transform(label)
                    if (
                        self.args.predictor_type == "NODE_decoder"
                        and self.args.decoder_field == "fullFG"
                    ):
                        label_lag = self.scaler.inverse_transform(label_lag)
                        c_t = self.scaler.inverse_transform(c_t)

                if (
                    self.args.predictor_type == "NODE_decoder"
                    and self.args.decoder_field == "fullFG"
                ):
                    if self.args.z_loss_elements == "both":
                        z_loss = self.loss(
                            output[:, self.args.lag :, :, :], label
                        ) + self.loss(output[:, : self.args.lag, :, :], label_lag)
                    elif self.args.z_loss_elements == "lag":
                        z_loss = self.loss(output[:, : self.args.lag, :, :], label_lag)
                    elif self.args.z_loss_elements == "horizon":
                        z_loss = self.loss(output[:, self.args.lag :, :, :], label)
                    else:
                        return ValueError("z_loss_elements is illdefined!")

                    if self.args.c_loss_val == "True":
                        if self.args.c_loss_elements == "both":
                            c_loss = self.loss(
                                c_t[:, self.args.lag :, :, :], label
                            ) + self.loss(c_t[:, : self.args.lag, :, :], label_lag)
                        elif self.args.c_loss_elements == "lag":
                            c_loss = self.loss(c_t[:, : self.args.lag, :, :], label_lag)
                        elif self.args.c_loss_elements == "horizon":
                            c_loss = self.loss(c_t[:, self.args.lag :, :, :], label)
                        else:
                            return ValueError("c_loss_elements is illdefined!")

                        if self.args.c_loss_scaling == "over_epoch":
                            loss = z_loss + (1 / epoch) * c_loss  # 0.15
                        elif self.args.c_loss_scaling == "over_z_loss":
                            loss = z_loss + (1 / z_loss) * c_loss
                        else:
                            loss = z_loss + float(self.args.c_loss_scaling) * c_loss
                    else:
                        c_loss = self.loss(label, label)
                        loss = z_loss
                else:
                    loss = self.loss(output, label)
                # a whole batch of Metr_LA is filtered
                if not torch.isnan(loss):
                    total_val_loss += batch_meta[0].shape[0] * loss.item()

        val_loss = total_val_loss / len(val_dataloader.dataset)
        if self.args.n_dp_gpus == 1:
            self.logger.info(
                "**********Val Epoch {}: average Loss: {:.6f}".format(epoch, val_loss)
            )
        elif self.args.rank == 0:
            self.logger.info(
                "**********Val Epoch {}: average Loss: {:.6f}".format(epoch, val_loss)
            )
        if self.args.tensorboard:
            self.w.add_scalar("val/loss", val_loss, epoch)
        return val_loss

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        for batch_idx, batch in enumerate(self.train_loader):
            with torch.autocast(device_type="cuda", dtype=self.args.precision_type):
                batch = tuple(b.to(self.device, dtype=torch.float) for b in batch)
                if (
                    self.args.predictor_type == "NODE_decoder"
                    and self.args.decoder_field == "fullFG"
                ):
                    train_coeffs, _, lag, target = (
                        batch[:4],
                        batch[4:8],
                        batch[8],
                        batch[9],
                    )
                    label = target[..., : self.args.output_dim].to(self.args.rank)
                    label_lag = lag[..., : self.args.output_dim].to(self.args.rank)
                    self.optimizer.zero_grad()

                    output, z_T, c_t = self.model(self.times, train_coeffs)
                else:
                    *train_coeffs, target = batch
                    label = target[..., : self.args.output_dim].to(self.args.rank)
                    self.optimizer.zero_grad()

                    output, z_T = self.model(self.times, train_coeffs)

                # optionally restrict training loss computation to a subset of nodes:
                # 1) if train_on_given_indices is True and node_indices are provided, use those;
                # 2) otherwise, if train_on_original_nodes_only is True, keep only the first original_node_num nodes.
                if getattr(self.args, "train_on_given_indices", False) and getattr(
                    self.args, "node_indices", None
                ):
                    node_idx = self.args.node_indices
                    label = label[:, :, node_idx, :]
                    output = output[:, :, node_idx, :]
                    if (
                        self.args.predictor_type == "NODE_decoder"
                        and self.args.decoder_field == "fullFG"
                    ):
                        label_lag = label_lag[:, :, node_idx, :]
                        c_t = c_t[:, :, node_idx, :]
                elif (
                    getattr(self.args, "train_on_original_nodes_only", False)
                    and getattr(self.args, "original_node_num", None) is not None
                ):
                    max_nodes = min(self.args.original_node_num, label.shape[2])
                    label = label[:, :, :max_nodes, :]
                    output = output[:, :, :max_nodes, :]
                    if (
                        self.args.predictor_type == "NODE_decoder"
                        and self.args.decoder_field == "fullFG"
                    ):
                        label_lag = label_lag[:, :, :max_nodes, :]
                        c_t = c_t[:, :, :max_nodes, :]

                if self.args.real_value:
                    label = self.scaler.inverse_transform(label)
                    if (
                        self.args.predictor_type == "NODE_decoder"
                        and self.args.decoder_field == "fullFG"
                    ):
                        label_lag = self.scaler.inverse_transform(label_lag)
                        c_t = self.scaler.inverse_transform(c_t)

                if (
                    self.args.predictor_type == "NODE_decoder"
                    and self.args.decoder_field == "fullFG"
                ):
                    c_loss = 0.0
                    if self.args.z_loss_elements == "both":
                        z_loss = self.loss(
                            output[:, self.args.lag :, :, :], label
                        ) + self.loss(output[:, : self.args.lag, :, :], label_lag)
                    elif self.args.z_loss_elements == "lag":
                        z_loss = self.loss(output[:, : self.args.lag, :, :], label_lag)
                    elif self.args.z_loss_elements == "horizon":
                        z_loss = self.loss(output[:, self.args.lag :, :, :], label)
                    else:
                        return ValueError("z_loss_elements is illdefined!")

                    if self.args.c_loss_train == "True":
                        if self.args.c_loss_elements == "both":
                            c_loss = self.loss(
                                c_t[:, self.args.lag :, :, :], label
                            ) + self.loss(c_t[:, : self.args.lag, :, :], label_lag)
                        elif self.args.c_loss_elements == "lag":
                            c_loss = self.loss(c_t[:, : self.args.lag, :, :], label_lag)
                        elif self.args.c_loss_elements == "horizon":
                            c_loss = self.loss(c_t[:, self.args.lag :, :, :], label)
                        else:
                            return ValueError("c_loss_train is illdefined!")

                        if self.args.c_loss_scaling == "over_epoch":
                            loss = z_loss + (1 / epoch) * c_loss  # 0.15
                        elif self.args.c_loss_scaling == "over_z_loss":
                            loss = z_loss + (1 / z_loss) * c_loss
                        else:
                            loss = z_loss + float(self.args.c_loss_scaling) * c_loss
                    else:
                        c_loss = self.loss(label, label)
                        loss = z_loss
                else:
                    loss = self.loss(output, label)

                if loss.item() == 0.0:
                    print("loss became zero")
                    import pdb

                    pdb.set_trace()

            # scale loss with gradscaler before backward pass and unscale
            scaled_loss = self.args.gradscaler.scale(loss)
            scaled_loss.backward()
            self.args.gradscaler.unscale_(self.optimizer)

            # self.log_params(self.model, epoch, every=1, full=False)

            # Calculate grad norm pre clipping (no clipping in here)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=float("inf")
            )

            # add max grad clipping
            if self.args.grad_norm:
                # torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=self.args.max_grad_norm, norm_type=2.0)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.args.max_grad_norm,
                    norm_type=2.0,
                )
                if self.args.tensorboard:
                    post_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=float("inf")
                    )
                    self.w.add_scalar(
                        "train/post_clip_grad_norm",
                        post_clip_grad_norm,
                        self.global_step,
                    )

            if self.args.tensorboard:
                self.w.add_scalar("train/batch_loss", loss.item(), self.global_step)
                self.w.add_scalar("train/grad_norm", grad_norm, self.global_step)
                hidden_norm = z_T.detach().norm(2).item()
                self.w.add_scalar(
                    "train/hidden_state_norm", hidden_norm, self.global_step
                )
                param_norm = torch.sqrt(
                    sum(p.data.norm(2) ** 2 for p in self.model.parameters())
                )
                self.w.add_scalar("train/param_norm", param_norm, self.global_step)

                current_lr = self.optimizer.param_groups[0]["lr"]
                self.w.add_scalar("lr_rate_batch", current_lr, self.global_step)

            # optimization step with gradscaler and update gradscaler
            self.args.gradscaler.step(self.optimizer)
            self.args.gradscaler.update()
            total_loss += loss.item()

            if self.args.lr_onecycle:
                self.lr_scheduler.step()
                lr_now = self.lr_scheduler.get_last_lr()[0]
                self.logger.info(f"Epoch {epoch:03d} | lr={lr_now:.3e}")
            # import pdb; pdb.set_trace()
            if batch_idx % self.args.log_step == 0:
                if (
                    self.args.predictor_type == "NODE_decoder"
                    and self.args.decoder_field == "fullFG"
                ):
                    if self.args.n_dp_gpus == 1:
                        self.logger.info(
                            "Train Epoch {}: {}/{} Loss: {:.6f} (z_loss: {:.6f} c_loss: {:.6f})".format(
                                epoch,
                                batch_idx + 1,
                                self.train_per_epoch,
                                loss.item(),
                                z_loss.item(),
                                c_loss.item(),
                            )
                        )
                    elif self.args.rank == 0:
                        self.logger.info(
                            "Train Epoch {}: {}/{} Loss: {:.6f} (z_loss: {:.6f} c_loss: {:.6f})".format(
                                epoch,
                                batch_idx + 1,
                                self.train_per_epoch,
                                loss.item(),
                                z_loss.item(),
                                c_loss.item(),
                            )
                        )
                else:
                    if self.args.n_dp_gpus == 1:
                        self.logger.info(
                            "Train Epoch {}: {}/{} Loss: {:.6f}".format(
                                epoch, batch_idx + 1, self.train_per_epoch, loss.item()
                            )
                        )
                    elif self.args.rank == 0:
                        self.logger.info(
                            "Train Epoch {}: {}/{} Loss: {:.6f}".format(
                                epoch, batch_idx + 1, self.train_per_epoch, loss.item()
                            )
                        )
            self.global_step += 1

        train_epoch_loss = total_loss / self.train_per_epoch
        # print("train_per epoch", self.train_per_epoch)
        if self.args.n_dp_gpus == 1:
            self.logger.info(
                "**********Train Epoch {}: averaged Loss: {:.6f}".format(
                    epoch, train_epoch_loss
                )
            )
        elif self.args.rank == 0:
            self.logger.info(
                "**********Train Epoch {}: averaged Loss: {:.6f}".format(
                    epoch, train_epoch_loss
                )
            )
        if self.args.tensorboard:
            self.w.add_scalar("train/loss", train_epoch_loss, epoch)
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.w.add_scalar("lr_rate", current_lr, epoch)

        # learning rate decay
        if self.args.lr_decay or self.args.lr_cyclic or self.args.lr_reduce_on_plateau:
            self.lr_scheduler.step()

        return train_epoch_loss

    def train(self):
        self.global_step = 0
        best_model = None
        best_loss = float("inf")
        not_improved_count = 0
        train_loss_list = []
        val_loss_list = []
        start_time = time.time()

        # Quick exit: run Leslie Smith LR range test to pick max_lr for OneCycleLR
        if getattr(self.args, "lr_range_test", False):
            self.lr_range_test()
            return

        for epoch in range(self.args.start_epoch, self.args.end_epoch + 1):
            train_epoch_loss = self.train_epoch(epoch)

            if self.val_loader == None:
                val_dataloader = self.test_loader
            else:
                val_dataloader = self.val_loader
            val_epoch_loss = self.val_epoch(epoch, val_dataloader)
            train_loss_list.append(train_epoch_loss)
            val_loss_list.append(val_epoch_loss)
            if train_epoch_loss > 1e6:
                if self.args.n_gp_gpus == 1:
                    self.logger.warning("Gradient explosion detected. Ending...")
                    break
                elif self.args.rank == 0:
                    self.logger.warning("Gradient explosion detected. Ending...")
                break

            if val_epoch_loss < best_loss:
                best_loss = val_epoch_loss
                not_improved_count = 0
                best_state = True
            else:
                not_improved_count += 1
                best_state = False

            # early stop
            if self.args.early_stop:
                if not_improved_count == self.args.early_stop_patience:
                    if self.args.n_dp_gpus == 1:
                        self.logger.info(
                            "Validation performance didn't improve for {} epochs. "
                            "Training stops.".format(self.args.early_stop_patience)
                        )
                    elif self.args.rank == 0:
                        self.logger.info(
                            "Validation performance didn't improve for {} epochs. "
                            "Training stops.".format(self.args.early_stop_patience)
                        )
                    break

            # save the best state
            if best_state == True:
                if self.args.n_dp_gpus == 1:
                    best_model = copy.deepcopy(self.model.state_dict())
                    self.logger.info(
                        "*********************************Current best model saved!"
                    )
                elif self.args.rank == 0:
                    best_model = copy.deepcopy(self.model.module.state_dict())
                    self.logger.info(
                        "*********************************Current best model saved!"
                    )

            if epoch % self.args.checkpoint_freq == 0:
                self.save_checkpoint(self.last_checkpoint_path, train_epoch_loss, epoch)
                torch.save(best_model, self.best_path)
                self.logger.info("Saving current best model to " + self.best_path)

        training_time = time.time() - start_time
        self.logger.info(
            "Total training time: {:.4f}min, best loss: {:.6f}".format(
                (training_time / 60), best_loss
            )
        )

        # save the best model to file
        if not self.args.debug:
            torch.save(best_model, self.best_path)
            self.logger.info("Saving current best model to " + self.best_path)

        if best_model is not None:
            if self.args.n_dp_gpus == 1:
                self.model.load_state_dict(best_model)
            else:
                self.model.module.load_state_dict(best_model)
            # self.val_epoch(self.args.epochs, self.test_loader)
            test_mae, test_rmse, test_mape = self.test(
                self.model,
                self.args,
                self.test_loader,
                self.scaler,
                self.logger,
                None,
                self.times,
            )

        # hp params for tensorboard:
        if self.args.tensorboard:
            if self.args.n_dp_gpus == 1:
                self.w.add_hparams(
                    {
                        "model_type": self.args.model_type,
                        "g_type": self.args.g_type,
                        "outer_g_type": self.args.outer_g_type,
                        "input_dim": self.args.input_dim,
                        "output_dim": self.args.output_dim,
                        "embed_dim": self.args.embed_dim,
                        "hid_dim": self.args.hid_dim,
                        "hid_hid_dim": self.args.hid_hid_dim,
                        "num_layers": self.args.num_layers,
                        "cheb_k": self.args.cheb_k,
                        "solver": self.args.solver,
                    },
                    {
                        "val_loss": min(val_loss_list),
                    },
                    run_name=".",
                )

            elif self.args.rank == 0:
                self.w.add_hparams(
                    {
                        "model_type": self.args.model_type,
                        "g_type": self.args.g_type,
                        "outer_g_type": self.args.outer_g_type,
                        "input_dim": self.args.input_dim,
                        "output_dim": self.args.output_dim,
                        "embed_dim": self.args.embed_dim,
                        "hid_dim": self.args.hid_dim,
                        "hid_hid_dim": self.args.hid_hid_dim,
                        "num_layers": self.args.num_layers,
                        "cheb_k": self.args.cheb_k,
                        "solver": self.args.solver,
                    },
                    {
                        "val_loss": min(val_loss_list),
                    },
                    run_name=".",
                )

        # save checkpoint
        self.save_checkpoint(self.last_checkpoint_path, train_epoch_loss, epoch)

    def save_checkpoint(self, file_path, loss, epoch):
        if self.args.n_dp_gpus == 1:
            state = {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.args,
                "loss": loss,
                "epoch": epoch,
            }
            torch.save(state, file_path)
            self.logger.info("Saving current last model to " + file_path)
        elif self.args.rank == 0:
            state = {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.args,
                "loss": loss,
                "epoch": epoch,
            }
            torch.save(state, file_path)
            self.logger.info("Saving current last model to " + file_path)

    @staticmethod
    def test(model, args, data_loader, scaler, logger, path, times):
        if path != None:
            state_dict = torch.load(path)
            model.load_state_dict(state_dict)
            model.to(args.device)
        model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                batch = tuple(b.to(args.device, dtype=torch.float) for b in batch)
                if (
                    args.predictor_type == "NODE_decoder"
                    and args.decoder_field == "fullFG"
                ):
                    *test_coeffs, target = batch
                    label = target[..., : args.output_dim]
                    output, _, _ = model(
                        times.to(args.device, dtype=torch.float), test_coeffs
                    )
                    y_true.append(label)
                    y_pred.append(output[:, args.lag :, :, :])
                else:
                    *test_coeffs, target = batch
                    label = target[..., : args.output_dim]
                    output, _ = model(
                        times.to(args.device, dtype=torch.float), test_coeffs
                    )
                    y_true.append(label)
                    y_pred.append(output)
        y_true = scaler.inverse_transform(torch.cat(y_true, dim=0))
        if args.real_value:
            y_pred = torch.cat(y_pred, dim=0)
        else:
            y_pred = scaler.inverse_transform(torch.cat(y_pred, dim=0))

        # optionally restrict evaluation to a subset of nodes:
        # 1) if explicit node_indices are provided, use them;
        # 2) otherwise, when spatial_resolution_test is True, keep only the first original_node_num nodes.
        if getattr(args, "node_indices", None):
            node_idx = args.node_indices
            y_true = y_true[:, :, node_idx, :]
            y_pred = y_pred[:, :, node_idx, :]
        elif (
            getattr(args, "spatial_resolution_test", False)
            and getattr(args, "original_node_num", None) is not None
        ):
            max_nodes = min(args.original_node_num, y_true.shape[2])
            y_true = y_true[:, :, :max_nodes, :]
            y_pred = y_pred[:, :, :max_nodes, :]

        np.save(
            args.log_dir + "/{}_true.npy".format(args.datasetname), y_true.cpu().numpy()
        )
        np.save(
            args.log_dir + "/{}_pred.npy".format(args.datasetname), y_pred.cpu().numpy()
        )
        for t in range(y_true.shape[1]):
            mae, rmse, mape, _, _ = All_Metrics(
                y_pred[:, t, ...], y_true[:, t, ...], args.mae_thresh, args.mape_thresh
            )
            if args.n_dp_gpus == 1:
                logger.info(
                    "Horizon {:02d}, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                        t + 1, mae, rmse, mape * 100
                    )
                )
            elif args.rank == 0:
                logger.info(
                    "Horizon {:02d}, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                        t + 1, mae, rmse, mape * 100
                    )
                )

        if args.n_dp_gpus == 1:
            mae, rmse, mape, _, _ = All_Metrics(
                y_pred, y_true, args.mae_thresh, args.mape_thresh
            )
            logger.info(
                "Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                    mae, rmse, mape * 100
                )
            )
        elif args.rank == 0:
            mae, rmse, mape, _, _ = All_Metrics(
                y_pred, y_true, args.mae_thresh, args.mape_thresh
            )
            logger.info(
                "Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                    mae, rmse, mape * 100
                )
            )

        return mae, rmse, mape

    @staticmethod
    def test_simple(model, args, data_loader, scaler, logger, path, times):
        if path != None:
            check_point = torch.load(path)
            state_dict = check_point["state_dict"]
            args = check_point["config"]
            model.load_state_dict(state_dict)
            model.to(args.device)
        model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # for batch_idx, (data, target) in enumerate(data_loader):
                batch = tuple(b.to(args.device, dtype=torch.float) for b in batch)
                *test_coeffs, target = batch
                # data = data[..., :args.input_dim]
                label = target[..., : args.output_dim]
                output = model(times.to(args.device, dtype=torch.float), test_coeffs)
                y_true.append(label)
                y_pred.append(output)
        y_true = scaler.inverse_transform(torch.cat(y_true, dim=0))
        if args.real_value:
            y_pred = torch.cat(y_pred, dim=0)
        else:
            y_pred = scaler.inverse_transform(torch.cat(y_pred, dim=0))

        # optionally restrict evaluation to a subset of nodes:
        # 1) if explicit node_indices are provided, use them;
        # 2) otherwise, when spatial_resolution_test is True, keep only the first original_node_num nodes.
        if getattr(args, "node_indices", None):
            node_idx = args.node_indices
            y_true = y_true[:, :, node_idx, :]
            y_pred = y_pred[:, :, node_idx, :]
        elif (
            getattr(args, "spatial_resolution_test", False)
            and getattr(args, "original_node_num", None) is not None
        ):
            max_nodes = min(args.original_node_num, y_true.shape[2])
            y_true = y_true[:, :, :max_nodes, :]
            y_pred = y_pred[:, :, :max_nodes, :]

        for t in range(y_true.shape[1]):
            mae, rmse, mape, _, _ = All_Metrics(
                y_pred[:, t, ...], y_true[:, t, ...], args.mae_thresh, args.mape_thresh
            )
        mae, rmse, mape, _, _ = All_Metrics(
            y_pred, y_true, args.mae_thresh, args.mape_thresh
        )
        logger.info(
            "Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                mae, rmse, mape * 100
            )
        )

    @staticmethod
    def _compute_sampling_threshold(global_step, k):
        """
        Computes the sampling probability for scheduled sampling using inverse sigmoid.
        :param global_step:
        :param k:
        :return:
        """
        return k / (k + math.exp(global_step / k))


def _add_weight_regularisation(total_loss, regularise_parameters, scaling=0.03):
    for parameter in regularise_parameters.parameters():
        if parameter.requires_grad:
            total_loss = total_loss + scaling * parameter.norm()
    return total_loss
