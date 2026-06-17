import torch.nn as nn


def get_activation(name: str, **kw) -> nn.Module:
    name = (name or "relu").lower()
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "relu6":
        return nn.ReLU6(inplace=False)
    if name == "leaky_relu":
        return nn.LeakyReLU(
            negative_slope=kw.get("negative_slope", 0.01), inplace=False
        )
    if name == "elu":
        return nn.ELU(alpha=kw.get("alpha", 1.0), inplace=False)
    if name == "gelu":
        return nn.GELU(approximate=kw.get("approximate", "none"))
    if name == "silu":
        return nn.SiLU(inplace=False)  # swish
    if name == "mish":
        return nn.Mish()  # no inplace variant
    if name == "tanh":
        return nn.Tanh()
    if name == "identity":
        return nn.Identity()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "softplus":
        return nn.Softplus()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unknown activation: {name}")
