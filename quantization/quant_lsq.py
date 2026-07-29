import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from .lsq import LsqQuantizer4input, LsqQuantizer4weight

def linear_quantize(input, scale, zero_point, inplace=False):
    """
    Quantize floating point input tensor to integers with the given scaling factor and zeropoint.

    Parameters:
    ----------
    input: floating point input tensor to be quantized
    scale: scaling factor for quantization
    zero_pint: shift for quantization
    """
    # reshape scale and zeropoint for convolutional weights and activations
    if len(input.shape) == 4:
        scale = scale.view(-1, 1, 1, 1)
        zero_point = zero_point.view(-1, 1, 1, 1)
    # reshape scale and zeropoint for linear weights
    elif len(input.shape) == 2:
        scale = scale.view(-1, 1)
        zero_point = zero_point.view(-1, 1)
    else:
        scale = scale.view(-1)
        zero_point = zero_point.view(-1)
    if inplace:
        input.mul_(1. / scale).add_(zero_point).round_()
        return input
    return torch.round(1. / scale * input + zero_point)


class SymmetricQuantFunction(Function):
    """
    Class to quantize the given floating-point values using symmetric quantization with given range and bitwidth.
    """

    @staticmethod
    def forward(ctx, x, k, specified_scale=None):
        """
        x: floating point tensor to be quantized
        k: quantization bitwidth
        Note that the current implementation of SymmetricQuantFunction requires pre-calculated scaling factor.
        specified_scale: pre-calculated scaling factor for the tensor x
        """
        n = 2 ** (k - 1) - 1

        if specified_scale is not None:
            scale = specified_scale
        else:
            raise ValueError("The SymmetricQuantFunction requires a pre-calculated scaling factor")

        zero_point = torch.tensor(0.).to(x.device)

        new_quant_x = linear_quantize(x, scale, zero_point, inplace=False)

        new_quant_x = torch.clamp(new_quant_x, -n - 1, n)

        ctx.scale = scale
        return new_quant_x

    @staticmethod
    def backward(ctx, grad_output):

        scale = ctx.scale
        if len(grad_output.shape) == 4:
            scale = scale.view(-1, 1, 1, 1)
        # reshape scale and zeropoint for linear weights
        elif len(grad_output.shape) == 2:
            scale = scale.view(-1, 1)
        else:
            scale = scale.view(-1)

        return grad_output.clone() / scale, None, None, None

class QuanLinear(nn.Linear):
    """docstring for QuanConv"""

    def __init__(self, config, in_features, out_features, bias=True, quan_input=True, mode='lsq', nbit_w=8, nbit_a=8, psum_quan_IS=True):
        super(QuanLinear, self).__init__(
            in_features, out_features, bias)
        self.mode = mode
        self.nbit_w = nbit_w
        self.nbit_a = nbit_a
        self.w = torch.zeros(self.weight.shape)
        self.b = torch.zeros(self.weight.shape[0])
        self.quan_w  = LsqQuantizer4weight(
                        bit=self.nbit_w,
                        all_positive=False,
                        per_channel=True,
                        per_channel_num=self.weight.shape[0])
        self.quan_input = quan_input
        if self.quan_input:
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        self.psum_quan_IS = psum_quan_IS if config.use_psum else False
        if self.psum_quan_IS:
            self.Tt, self.Tn, self.Tm = config.Tt, config.Tn, config.Tm
            self.gs = config.gs
            self.pbit = 8
            self.lsq_p = nn.ModuleList()  # 使用nn.ModuleList来管理参数列表
            for i in range(self.weight.shape[1] // self.Tn):
                lsq_quantizer = LsqQuantizer4input(bit=self.pbit)
                self.lsq_p.append(lsq_quantizer)
            self.loss_type = nn.MSELoss()
            self.loss_weight = 1
            self.psum_loss = 0.0

    def psum_quantizer_IS_3(self, input, weight, bias):
        B, N, C = input.shape
        C_out = weight.shape[0]
        gs=self.gs
        Tn=self.Tn
        total_groups = int(torch.ceil(torch.tensor(C / (self.Tn)).to(input.device)))
        quan_acc_psum = torch.zeros((B, N, C_out), dtype=input.dtype).to(input.device)

        # H, W = 32, N // 32
        # input = input.transpose(1, 2).view(B, C, H, W)
        # quan_acc_psum = torch.zeros((B, C_out, H, W), dtype=input.dtype).to(input.device)
        # weight = weight.view(C_out, -1, 1, 1)
        for a in range(total_groups):
            psum = F.linear(input=input[:, :, Tn*a:Tn*a+Tn], 
                                weight=weight[:, Tn*a:Tn*a+Tn],
                                bias=None).to(input.device)
            # psum = F.conv2d(input=input[:, Tn*a:Tn*a+Tn, :, :], 
            #                     weight=weight[:, Tn*a:Tn*a+Tn, :, :],
            #                     bias=None).to(input.device)
            # if a == total_groups - 1: quan_acc_psum += psum
            # elif a % gs == 0:
            #     quan_acc_psum, _ = self.lsq_p[a](quan_acc_psum + psum)
            # else:
            #     quan_psum, _ = self.lsq_p[a](psum)
            #     quan_acc_psum += quan_psum
            if a % gs == 0:
                quan_acc_psum, _ = self.lsq_p[a](quan_acc_psum + psum)
            else:
                quan_psum, _ = self.lsq_p[a](psum)
                quan_acc_psum += quan_psum
        output = quan_acc_psum # .reshape(B, C_out, -1).transpose(1, 2)
        if bias is not None: output = output + bias
        else: output = output
        return output


    # @weak_script_method
    def forward(self, x, scale_x=None):
        if self.quan_input:
            x, scale_x = self.quan_a(x)
        # quantize input
        w = self.weight
        b = self.bias
        weight_integer, weight_scaling_factor = self.quan_w(w)
        weight_integer = weight_integer.to(x.device)
        weight_scaling_factor = weight_scaling_factor.to(x.device)

        if b is not None:
            b = b.to(x.device)
            bias_integer = SymmetricQuantFunction.apply(b, 16, scale_x * weight_scaling_factor.squeeze()) * scale_x * weight_scaling_factor.squeeze()
            bias_integer = bias_integer.to(x.device)
        else:
            bias_integer = None

        if self.psum_quan_IS:
            # output3 = F.linear(x, weight_integer, bias_integer) 
            output = self.psum_quantizer_IS_3(x, weight_integer, bias_integer) 
            # psum_loss = self.loss_type(output, output3)
        else:
            output = F.linear(x, weight_integer, bias_integer) 

        return output
   