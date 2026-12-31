"""Shared contract for forward prediction and optional observation Jacobians."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import jax


@dataclass(frozen=True)
class Quantity:
    """Name and physical unit for one position in an operator input or output vector."""
    name: str
    unit: str
    description: str = ""


@dataclass(frozen=True)
class ForwardOperator:
    """Describe the input/output order and declare the differentiability of a forward model."""

    parameters: tuple[Quantity, ...]
    observations: tuple[Quantity, ...]
    forward: Callable
    jacobian: Callable | None = None
    gradient: Literal["none", "autodiff", "provided"] = "none"

    # 检查梯度来源声明与显式雅可比回调是否一致。
    def __post_init__(self):
        if self.gradient not in ("none", "autodiff", "provided"):
            raise ValueError(f"Unknown gradient declaration {self.gradient!r}")
        if (self.gradient == "provided") != (self.jacobian is not None):
            raise ValueError("Declare a provided gradient when supplying a Jacobian")

    def evaluate_jacobian(self, parameters, *args, **kwargs):
        """Return derivatives with output axes first and parameter axes last.
        Autodiff acts on the first argument. The remaining arguments describe the fixed
        forward-model context.
        """
        if self.gradient == "provided":
            return self.jacobian(parameters, *args, **kwargs)
        if self.gradient == "autodiff":
            return jax.jacrev(lambda values: self.forward(values, *args, **kwargs))(parameters)
        raise NotImplementedError("This forward operator has no declared gradients")
