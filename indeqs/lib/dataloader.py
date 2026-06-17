import torch
import numpy as np
import torch.utils.data
from lib.add_window import Add_Window_Horizon
from lib.load_dataset import load_st_dataset
from lib.normalization import (
    NScaler,
    MinMax01Scaler,
    MinMax11Scaler,
    StandardScaler,
    ColumnMinMaxScaler,
)
import controldiffeq
from torch.utils.data.distributed import DistributedSampler


def normalize_dataset(data, normalizer, column_wise=False):
    if normalizer == "max01":
        if column_wise:
            minimum = data.min(axis=0, keepdims=True)
            maximum = data.max(axis=0, keepdims=True)
        else:
            minimum = data.min()
            maximum = data.max()
        scaler = MinMax01Scaler(minimum, maximum)
        data = scaler.transform(data)
        print("Normalize the dataset by MinMax01 Normalization")
    elif normalizer == "max11":
        if column_wise:
            minimum = data.min(axis=0, keepdims=True)
            maximum = data.max(axis=0, keepdims=True)
        else:
            minimum = data.min()
            maximum = data.max()
        scaler = MinMax11Scaler(minimum, maximum)
        data = scaler.transform(data)
        print("Normalize the dataset by MinMax11 Normalization")
    elif normalizer == "std":
        if column_wise:
            mean = np.nanmean(data, axis=0, keepdims=True)
            std = np.nanstd(data, axis=0, keepdims=True)
        else:
            mean = np.nanmean(data)
            std = np.nanstd(data)
        scaler = StandardScaler(mean, std)
        data = scaler.transform(data)
        print("Normalize the dataset by Standard Normalization")
    elif normalizer == "None":
        scaler = NScaler()
        data = scaler.transform(data)
        print("Does not normalize the dataset")
    elif normalizer == "cmax":
        # column min max, to be depressed
        # note: axis must be the spatial dimension, please check !
        scaler = ColumnMinMaxScaler(data.min(axis=0), data.max(axis=0))
        data = scaler.transform(data)
        print("Normalize the dataset by Column Min-Max Normalization")
    else:
        raise ValueError
    return data, scaler


def split_data_by_days(data, val_days, test_days, interval=60):
    """
    :param data: [B, *]
    :param val_days:
    :param test_days:
    :param interval: interval (15, 30, 60) minutes
    :return:
    """
    T = int((24 * 60) / interval)
    test_data = data[-T * test_days :]
    val_data = data[-T * (test_days + val_days) : -T * test_days]
    train_data = data[: -T * (test_days + val_days)]
    return train_data, val_data, test_data


def split_data_by_ratio(data, val_ratio, test_ratio):
    data_len = data.shape[0]
    test_data = data[-int(data_len * test_ratio) :]
    val_data = data[
        -int(data_len * (test_ratio + val_ratio)) : -int(data_len * test_ratio)
    ]
    train_data = data[: -int(data_len * (test_ratio + val_ratio))]
    return train_data, val_data, test_data


def data_loader_cde(X, Y, batch_size, shuffle=True, drop_last=True, n_dp_gpus=1):
    cuda = True if torch.cuda.is_available() else False
    TensorFloat = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    data = torch.utils.data.TensorDataset(*X, torch.tensor(Y))
    if n_dp_gpus == 1:
        dataloader = torch.utils.data.DataLoader(
            data, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last
        )
    else:
        dataloader = torch.utils.data.DataLoader(
            data,
            batch_size=batch_size,
            shuffle=False,
            drop_last=drop_last,
            sampler=DistributedSampler(data),
        )
    return dataloader


def data_loader_cde_ctrl(
    spline, ctrl, X, Y, batch_size, shuffle=True, drop_last=True, n_dp_gpus=1
):
    cuda = True if torch.cuda.is_available() else False
    TensorFloat = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    data = torch.utils.data.TensorDataset(
        *spline, *ctrl, torch.tensor(X), torch.tensor(Y)
    )
    if n_dp_gpus == 1:
        dataloader = torch.utils.data.DataLoader(
            data, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last
        )
    else:
        dataloader = torch.utils.data.DataLoader(
            data,
            batch_size=batch_size,
            shuffle=False,
            drop_last=drop_last,
            sampler=DistributedSampler(data),
        )
    return dataloader


def get_dataloader_cde(
    args, normalizer="std", tod=False, dow=False, weather=False, single=True
):
    # load raw st dataset
    data = load_st_dataset(args.dataset, args)  # B, N, D
    # normalize st data
    data, scaler = normalize_dataset(data, normalizer, args.column_wise)
    # spilit dataset by days or by ratio
    if args.test_ratio > 1:
        data_train, data_val, data_test = split_data_by_days(
            data, args.val_ratio, args.test_ratio
        )
    else:
        data_train, data_val, data_test = split_data_by_ratio(
            data, args.val_ratio, args.test_ratio
        )
    # add time window
    x_tra, y_tra = Add_Window_Horizon(
        data_train, args.lag, args.horizon, single, args.stride
    )
    x_val, y_val = Add_Window_Horizon(
        data_val, args.lag, args.horizon, single, args.stride
    )
    x_test, y_test = Add_Window_Horizon(
        data_test, args.lag, args.horizon, single, args.stride
    )
    args.logger.info(f"Train: x: {x_tra.shape}, y: {y_tra.shape}")
    args.logger.info(f"Val: x: {x_val.shape}, y: {y_val.shape}")
    args.logger.info(f"Test: x: {x_test.shape}, y: {y_test.shape}")

    # TODO: make argument for missing data
    if args.missing_test == True:
        generator = torch.Generator().manual_seed(56789)
        xs = np.concatenate([x_tra, x_val, x_test])
        for xi in xs:
            removed_points_seq = (
                torch.randperm(xs.shape[1], generator=generator)[
                    : int(xs.shape[1] * args.missing_rate)
                ]
                .sort()
                .values
            )
            removed_points_node = (
                torch.randperm(xs.shape[2], generator=generator)[
                    : int(xs.shape[2] * args.missing_rate)
                ]
                .sort()
                .values
            )

            for seq in removed_points_seq:
                for node in removed_points_node:
                    xi[seq, node] = float("nan")
        x_tra = xs[: x_tra.shape[0], ...]
        x_val = xs[x_tra.shape[0] : x_tra.shape[0] + x_val.shape[0], ...]
        x_test = xs[-x_test.shape[0] :, ...]
    ####
    # TODO: make argument for data category
    data_category = "traffic"
    if data_category == "traffic":
        times = torch.linspace(0, x_tra.shape[1] - 1, x_tra.shape[1])
    elif data_category == "token":
        times = torch.linspace(0, 6, 7)
    else:
        raise ValueError
    augmented_X_tra = []
    augmented_X_tra.append(
        times.unsqueeze(0)
        .unsqueeze(0)
        .repeat(x_tra.shape[0], x_tra.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_X_tra.append(torch.Tensor(x_tra[..., :]))

    # import pdb
    # pdb.set_trace()
    x_tra = torch.cat(augmented_X_tra, dim=3)
    augmented_X_val = []
    augmented_X_val.append(
        times.unsqueeze(0)
        .unsqueeze(0)
        .repeat(x_val.shape[0], x_val.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_X_val.append(torch.Tensor(x_val[..., :]))
    x_val = torch.cat(augmented_X_val, dim=3)
    augmented_X_test = []
    augmented_X_test.append(
        times.unsqueeze(0)
        .unsqueeze(0)
        .repeat(x_test.shape[0], x_test.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_X_test.append(torch.Tensor(x_test[..., :]))
    x_test = torch.cat(augmented_X_test, dim=3)

    if args.control_type == "cumulated":
        x_tra = torch.cumsum(x_tra, dim=1)
        x_val = torch.cumsum(x_val, dim=1)
        x_test = torch.cumsum(x_test, dim=1)

    train_coeffs = controldiffeq.natural_cubic_spline_coeffs(
        times, x_tra.transpose(1, 2)
    )
    valid_coeffs = controldiffeq.natural_cubic_spline_coeffs(
        times, x_val.transpose(1, 2)
    )
    test_coeffs = controldiffeq.natural_cubic_spline_coeffs(
        times, x_test.transpose(1, 2)
    )

    train_dataloader = data_loader_cde(
        train_coeffs,
        y_tra,
        args.batch_size,
        shuffle=True,
        drop_last=False,
        n_dp_gpus=args.n_dp_gpus,
    )

    if len(x_val) == 0:
        val_dataloader = None
    else:
        val_dataloader = data_loader_cde(
            valid_coeffs, y_val, args.batch_size, shuffle=False, drop_last=False
        )
    test_dataloader = data_loader_cde(
        test_coeffs, y_test, args.batch_size, shuffle=False, drop_last=False
    )
    return train_dataloader, val_dataloader, test_dataloader, scaler, times


def get_dataloader_cde_ctrl_loss(
    args, normalizer="std", tod=False, dow=False, weather=False, single=True
):
    # load raw st dataset
    data = load_st_dataset(args.dataset, args)  # B, N, D
    # normalize st data
    data, scaler = normalize_dataset(data, normalizer, args.column_wise)
    # spilit dataset by days or by ratio
    if args.test_ratio > 1:
        data_train, data_val, data_test = split_data_by_days(
            data, args.val_ratio, args.test_ratio
        )
    else:
        data_train, data_val, data_test = split_data_by_ratio(
            data, args.val_ratio, args.test_ratio
        )
    # add time window
    x_tra, y_tra = Add_Window_Horizon(
        data_train, args.lag, args.horizon, single, args.stride
    )
    x_val, y_val = Add_Window_Horizon(
        data_val, args.lag, args.horizon, single, args.stride
    )
    x_test, y_test = Add_Window_Horizon(
        data_test, args.lag, args.horizon, single, args.stride
    )
    args.logger.info(f"Train: x: {x_tra.shape}, y: {y_tra.shape}")
    args.logger.info(f"Val: x: {x_val.shape}, y: {y_val.shape}")
    args.logger.info(f"Test: x: {x_test.shape}, y: {y_test.shape}")

    # TODO: make argument for missing data
    if args.missing_test == True:
        generator = torch.Generator().manual_seed(56789)
        xs = np.concatenate([x_tra, x_val, x_test])
        for xi in xs:
            removed_points_seq = (
                torch.randperm(xs.shape[1], generator=generator)[
                    : int(xs.shape[1] * args.missing_rate)
                ]
                .sort()
                .values
            )
            removed_points_node = (
                torch.randperm(xs.shape[2], generator=generator)[
                    : int(xs.shape[2] * args.missing_rate)
                ]
                .sort()
                .values
            )

            for seq in removed_points_seq:
                for node in removed_points_node:
                    xi[seq, node] = float("nan")
        x_tra = xs[: x_tra.shape[0], ...]
        x_val = xs[x_tra.shape[0] : x_tra.shape[0] + x_val.shape[0], ...]
        x_test = xs[-x_test.shape[0] :, ...]
    ####
    # TODO: make argument for data category
    data_category = "traffic"
    if data_category == "traffic":
        times = torch.linspace(0, x_tra.shape[1] - 1, x_tra.shape[1])
        times_horizon = torch.linspace(0, y_tra.shape[1] - 1, y_tra.shape[1])
    elif data_category == "token":
        times = torch.linspace(0, 6, 7)
    else:
        raise ValueError
    augmented_X_tra = []
    augmented_X_tra.append(
        times.unsqueeze(0)
        .unsqueeze(0)
        .repeat(x_tra.shape[0], x_tra.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_X_tra.append(torch.Tensor(x_tra[..., :]))
    x_tra_lag = torch.cat(augmented_X_tra, dim=3)

    augmented_Y_tra = []
    augmented_Y_tra.append(
        times_horizon.unsqueeze(0)
        .unsqueeze(0)
        .repeat(y_tra.shape[0], y_tra.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_Y_tra.append(torch.Tensor(y_tra[..., :]))
    y_tra_control = torch.cat(augmented_Y_tra, dim=3)

    # import pdb
    # pdb.set_trace()
    augmented_X_val = []
    augmented_X_val.append(
        times.unsqueeze(0)
        .unsqueeze(0)
        .repeat(x_val.shape[0], x_val.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_X_val.append(torch.Tensor(x_val[..., :]))
    x_val_lag = torch.cat(augmented_X_val, dim=3)
    augmented_Y_val = []
    augmented_Y_val.append(
        times_horizon.unsqueeze(0)
        .unsqueeze(0)
        .repeat(y_val.shape[0], y_val.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_Y_val.append(torch.Tensor(y_val[..., :]))
    y_val_control = torch.cat(augmented_Y_val, dim=3)

    augmented_X_test = []
    augmented_X_test.append(
        times.unsqueeze(0)
        .unsqueeze(0)
        .repeat(x_test.shape[0], x_test.shape[2], 1)
        .unsqueeze(-1)
        .transpose(1, 2)
    )
    augmented_X_test.append(torch.Tensor(x_test[..., :]))
    x_test = torch.cat(augmented_X_test, dim=3)

    if args.control_type == "cumulated":
        x_tra_lag = torch.cumsum(x_tra_lag, dim=1)
        x_val_lag = torch.cumsum(x_val_lag, dim=1)
        x_test = torch.cumsum(x_test, dim=1)
        y_tra_control = torch.cumsum(y_tra_control, dim=1)
        y_val_control = torch.cumsum(y_val_control, dim=1)

    train_coeffs = controldiffeq.natural_cubic_spline_coeffs(
        times, x_tra_lag.transpose(1, 2)
    )
    valid_coeffs = controldiffeq.natural_cubic_spline_coeffs(
        times, x_val_lag.transpose(1, 2)
    )
    test_coeffs = controldiffeq.natural_cubic_spline_coeffs(
        times, x_test.transpose(1, 2)
    )

    train_coeffs_horizon = controldiffeq.natural_cubic_spline_coeffs(
        times_horizon, y_tra_control.transpose(1, 2)
    )
    valid_coeffs_horizon = controldiffeq.natural_cubic_spline_coeffs(
        times_horizon, y_val_control.transpose(1, 2)
    )
    train_dataloader = data_loader_cde_ctrl(
        train_coeffs,
        train_coeffs_horizon,
        x_tra,
        y_tra,
        args.batch_size,
        shuffle=True,
        drop_last=False,
        n_dp_gpus=args.n_dp_gpus,
    )

    if len(x_val) == 0:
        val_dataloader = None
    else:
        val_dataloader = data_loader_cde_ctrl(
            valid_coeffs,
            valid_coeffs_horizon,
            x_val,
            y_val,
            args.batch_size,
            shuffle=False,
            drop_last=False,
        )
    test_dataloader = data_loader_cde(
        test_coeffs, y_test, args.batch_size, shuffle=False, drop_last=False
    )
    return train_dataloader, val_dataloader, test_dataloader, scaler, times
