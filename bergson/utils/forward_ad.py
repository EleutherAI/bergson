import torch
import torch.nn.functional as F
from torch import Tensor
from torch.overrides import TorchFunctionMode


class _MatchTangentDtype(torch.autograd.Function):
    """Return a copy of the input, casting its ``jvp`` tangent to its dtype.

    A copy, not a view: ``forward_ad`` requires a view's tangent to be a view
    of the input's tangent, which a cast tangent isn't."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor) -> Tensor:
        return x.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.dtype = output.dtype

    @staticmethod
    def jvp(ctx, tangent: Tensor) -> Tensor:  # type: ignore[override]
        return tangent.to(ctx.dtype)

    @staticmethod
    def backward(ctx, grad: Tensor) -> Tensor:  # type: ignore[override]
        return grad


class NormTangentDtype(TorchFunctionMode):
    """Keep the forward-mode tangent of layer and RMS norms in the input dtype.

    On CUDA, the forward-mode derivative of ``layer_norm`` and ``rms_norm`` is
    float32 for fp16 and bf16 inputs (pytorch/pytorch#207119, fix in
    pytorch/pytorch#207132), and the next linear layer then fails on mismatched
    dtypes. Wrap forward-mode AD (``torch.func.jvp`` or ``forward_ad``) in it.
    """

    norms = {F.layer_norm, F.rms_norm, torch.layer_norm, torch.rms_norm}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in self.norms and isinstance(out, Tensor):
            out = _MatchTangentDtype.apply(out)
        return out
