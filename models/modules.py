import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import InplaceFunction

from .fefet_runtime import quantize_weight


class Binarize(InplaceFunction):
    @staticmethod
    def forward(ctx, input, quant_mode="det", allow_scale=False, inplace=False):
        ctx.inplace = inplace
        if ctx.inplace:
            ctx.mark_dirty(input)
            output = input
        else:
            output = input.clone()

        scale = output.abs().max() if allow_scale else 1
        if quant_mode == "det":
            return output.div(scale).sign().mul(scale)

        noise = torch.rand_like(output).add(-0.5)
        return output.div(scale).add_(1).div_(2).add_(noise).clamp_(0, 1).round().mul_(2).add_(-1).mul(scale)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


def binarized(input, quant_mode="det"):
    return Binarize.apply(input, quant_mode)


class Quantize(InplaceFunction):
    @staticmethod
    def forward(ctx, input, quant_mode="det", numBits=4, inplace=False):
        ctx.inplace = inplace
        if ctx.inplace:
            ctx.mark_dirty(input)
            output = input
        else:
            output = input.clone()

        scale = (2**numBits - 1) / (output.max() - output.min())
        output = output.mul(scale).clamp(-2 ** (numBits - 1) + 1, 2 ** (numBits - 1))
        if quant_mode == "det":
            output = output.round().div(scale)
        else:
            output = output.round().add(torch.rand_like(output).add(-0.5)).div(scale)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


def quantize(input, quant_mode, numBits):
    return Quantize.apply(input, quant_mode, numBits)


class HingeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.margin = 1.0

    def hinge_loss(self, input, target):
        output = self.margin - input.mul(target)
        output[output.le(0)] = 0
        return output.mean()

    def forward(self, input, target):
        return self.hinge_loss(input, target)


class BinarizeLinear(nn.Linear):
    def forward(self, input):
        input_b = input if input.size(1) == 784 else binarized(input)
        weight_b = binarized(self.weight)
        out = nn.functional.linear(input_b, weight_b)
        if self.bias is not None:
            self.bias.org = self.bias.data.clone()
            out += self.bias.view(1, -1).expand_as(out)
        return out


class BinarizeConv2d(nn.Conv2d):
    def forward(self, input):
        input_b = input if input.size(1) == 3 else binarized(input)
        weight_b = binarized(self.weight)
        out = nn.functional.conv2d(
            input_b,
            weight_b,
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if self.bias is not None:
            self.bias.org = self.bias.data.clone()
            out += self.bias.view(1, -1, 1, 1).expand_as(out)
        return out


class Ternarize(InplaceFunction):
    @staticmethod
    def forward(
        ctx,
        input,
        quant_mode="det",
        high_threshold=None,
        low_threshold=None,
        threshold_temperature=0.02,
        inplace=False,
    ):
        ctx.inplace = inplace
        if ctx.inplace:
            ctx.mark_dirty(input)
            output = input
        else:
            output = input.clone()

        if high_threshold is None or low_threshold is None:
            abs_val = output.abs()
            delta = 0.7 * abs_val.mean()
            high = delta
            low = -delta
        else:
            high = high_threshold.to(dtype=output.dtype, device=output.device)
            low = low_threshold.to(dtype=output.dtype, device=output.device)

        ctx.save_for_backward(output, high, low)
        ctx.temperature = max(float(threshold_temperature), 1e-4)

        mask_zero = (output <= high) & (output >= low)
        output_sign = output.sign()
        output = output_sign.masked_fill(mask_zero, 0)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, high, low = ctx.saved_tensors
        t = ctx.temperature

        # Smooth surrogate for ternary gates:
        # y ~= sigmoid((x-high)/t) - sigmoid((low-x)/t)
        sig_pos = torch.sigmoid((input - high) / t)
        sig_neg = torch.sigmoid((low - input) / t)
        d_sig_pos = sig_pos * (1.0 - sig_pos) / t
        d_sig_neg = sig_neg * (1.0 - sig_neg) / t

        grad_input = grad_output * (d_sig_pos + d_sig_neg)
        grad_high = (-grad_output * d_sig_pos).sum().reshape_as(high)
        grad_low = (grad_output * d_sig_neg).sum().reshape_as(low)
        return grad_input, None, grad_high, grad_low, None, None


def ternarized(
    input,
    quant_mode="det",
    high_threshold=None,
    low_threshold=None,
    threshold_temperature=0.02,
):
    return Ternarize.apply(
        input,
        quant_mode,
        high_threshold,
        low_threshold,
        threshold_temperature,
    )


class TernarizeLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.runtime_name = self.__class__.__name__
        # Learnable symmetric thresholds:
        # high = center + span, low = center - span, span > 0 via softplus.
        self.threshold_center = nn.Parameter(torch.tensor(0.0))
        self.threshold_span_raw = nn.Parameter(torch.tensor(-2.97))  # softplus(-2.97) ~= 0.05
        self.threshold_temperature = 0.02

    def set_runtime_name(self, name):
        self.runtime_name = name

    def get_thresholds(self):
        span = F.softplus(self.threshold_span_raw) + 1e-6
        high = self.threshold_center + span
        low = self.threshold_center - span
        return high, low

    def forward(self, input):
        high, low = self.get_thresholds()
        weight_b = quantize_weight(
            self.weight,
            self.runtime_name,
            high_threshold=high,
            low_threshold=low,
            threshold_temperature=self.threshold_temperature,
            learnable_threshold=True,
        )
        out = nn.functional.linear(input, weight_b)
        if self.bias is not None:
            self.bias.org = self.bias.data.clone()
            out += self.bias.view(1, -1).expand_as(out)
        return out


class TernarizeConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.runtime_name = self.__class__.__name__
        self.threshold_center = nn.Parameter(torch.tensor(0.0))
        self.threshold_span_raw = nn.Parameter(torch.tensor(-2.97))
        self.threshold_temperature = 0.02

    def set_runtime_name(self, name):
        self.runtime_name = name

    def get_thresholds(self):
        span = F.softplus(self.threshold_span_raw) + 1e-6
        high = self.threshold_center + span
        low = self.threshold_center - span
        return high, low

    def forward(self, input):
        high, low = self.get_thresholds()
        weight_b = quantize_weight(
            self.weight,
            self.runtime_name,
            high_threshold=high,
            low_threshold=low,
            threshold_temperature=self.threshold_temperature,
            learnable_threshold=True,
        )
        out = nn.functional.conv2d(
            input,
            weight_b,
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if self.bias is not None:
            self.bias.org = self.bias.data.clone()
            out += self.bias.view(1, -1, 1, 1).expand_as(out)
        return out
