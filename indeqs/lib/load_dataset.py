import numpy as np


def load_st_dataset(dataset, args):
    if dataset[-12:-4] == "sim_data":
        data = np.load(dataset)["sim_data"]
        shape = data.shape
        data = data.transpose(0, 2, 1).reshape(-1, shape[1], 1)
    else:
        data = np.load(dataset)["data"]
        # raise ValueError
    if len(data.shape) == 2:
        data = np.expand_dims(data, axis=-1)

    print(data.shape)
    args.logger.info(
        f"Load {dataset} Dataset shaped: {data.shape} "
        f"max/min/mean/median: {data.max()} {data.min()} {data.mean()} {np.median(data)}"
    )
    return data
