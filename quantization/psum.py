import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from .lsq import LsqQuantizer4input, LsqQuantizer4weight
import warnings

   
class QuanGELU(nn.GELU):
    """docstring for QuanConv"""

    def __init__(self, quan_input=True, nbit_a=8):
        super(QuanGELU, self).__init__()
        self.quan_input = quan_input
        if self.quan_input:
            self.nbit_a = nbit_a
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        
    def forward(self, input, scale_x=None):
        if self.quan_input:
            input, scale_x = self.quan_a(input)
        else:
            assert scale_x is not None
        return F.gelu(input)

class QuanTanh(nn.Tanh):
    """docstring for QuanConv"""

    def __init__(self, quan_input=True, nbit_a=8):
        super(QuanTanh, self).__init__()
        self.quan_input = quan_input
        if self.quan_input:
            self.nbit_a = nbit_a
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        
    def forward(self, input, scale_x=None):
        if self.quan_input:
            input, scale_x = self.quan_a(input)
        else:
            assert scale_x is not None
        return torch.tanh(input)
    
class QuanSoftmax(nn.Softmax):
    """docstring for QuanConv"""

    def __init__(self, dim, quan_input=True, nbit_a=8):
        super(QuanSoftmax, self).__init__(dim)
        self.quan_input = quan_input
        if self.quan_input:
            self.nbit_a = nbit_a
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        
    def forward(self, input, scale_x=None, mask=None):
        if self.quan_input:
            input, scale_ = self.quan_a(input)
        else:
            assert scale_x is not None
        if mask is not None:
            input = input + mask
        return F.softmax(input, self.dim, _stacklevel=5)
    
class QuanLayerNorm(nn.LayerNorm): # 跟softmax一样的也是整条的
    """docstring for QuanConv"""

    def __init__(self, normalized_shape, eps=1e-5, quan_input=True, nbit_a=8):
        super(QuanLayerNorm, self).__init__(normalized_shape)
        self.quan_input = quan_input
        self.eps = eps
        self.nbit_a = nbit_a
        if self.quan_input:
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        self.quan_output  = LsqQuantizer4input(
                        bit=self.nbit_a,
                        all_positive=False,
                        per_channel=False)
        
    def forward(self, input, scale_x=None):
        if self.quan_input:
            input, scale_x = self.quan_a(input)
        else:
            assert scale_x is not None
        output = F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
        output, scale_output = self.quan_output(output)
        return output, scale_output
        
    
class QuanMM(nn.Module):
    """docstring for QuanConv"""

    def __init__(self, quan_input_a=True, quan_input_b=True, nbit_a=8):
        super(QuanMM, self).__init__()
        self.quan_input_a = quan_input_a
        self.quan_input_b = quan_input_b
        if self.quan_input_a:
            self.nbit_a = nbit_a
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        if self.quan_input_b:
            self.nbit_a = nbit_a
            self.quan_b  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        
    def forward(self, input_a, input_b, scale_a=None, scale_b=None):
        if self.quan_input_a:
            input_a, scale_a = self.quan_a(input_a)
        else:
            assert scale_a is not None
        if self.quan_input_b:
            input_b, scale_b = self.quan_b(input_b)
        else:
            assert scale_b is not None
        return input_a @ input_b

class QuanResidual(nn.Module):
    """docstring for QuanConv"""

    def __init__(self, quan_input_res=True, quan_input_out=True, nbit_a=8):
        super(QuanResidual, self).__init__()
        self.quan_input_res = quan_input_res
        self.quan_input_out = quan_input_out
        if self.quan_input_res:
            self.nbit_a = nbit_a
            self.quan_input_res  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        if self.quan_input_out:
            self.nbit_a = nbit_a
            self.quan_input_out  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)
        self.quan_output  = LsqQuantizer4input(
                        bit=self.nbit_a,
                        all_positive=False,
                        per_channel=False)
        
    def forward(self, input_res, input_out, scale_res=None, scale_out=None):
        if self.quan_input_res:
            input_res, scale_res = self.quan_input_res(input_res)
        else:
            assert scale_res is not None
        if self.quan_input_out:
            input_out, scale_out = self.quan_input_out(input_out) # TODO here
        else:
            assert scale_out is not None
        output = input_res + input_out
        output, scale_out = self.quan_output(output)
        return output, scale_out
    
# class QuanResidual(nn.Module):
#     """docstring for QuanConv"""

#     def __init__(self, quan_input=True, nbit_a=8):
#         super(QuanResidual, self).__init__()
#         self.quan_input = quan_input
#         if self.quan_input:
#             self.nbit_a = nbit_a
#             self.quan_input  = LsqQuantizer4input(
#                             bit=self.nbit_a,
#                             all_positive=False,
#                             per_channel=False)
        
#     def forward(self, input_res, input_out, scale_x=None):
#         if self.quan_input:
#             input_res, scale_x = self.quan_input(input_res)
#             input_out, scale_x = self.quan_input(input_out) # TODO here
#         else:
#             assert scale_x is not None
#         return input_res + input_out

class QuanConv(nn.Conv2d):
    """docstring for QuanConv"""

    def __init__(self, in_channels, out_channels, kernel_size, quan_input=True,
                 nbit_w=8, nbit_a=8, stride=1, padding=0, per_channel=True,
                 dilation=1, groups=1, max_init=False, bias=True):
        super(QuanConv, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            groups, bias)
        self.per_channel = per_channel
        self.all_positive = False
        self.nbit_w = nbit_w
        self.nbit_a = nbit_a
        self.w = torch.zeros(self.weight.shape)
        self.b = torch.zeros(self.weight.shape[0])
        self.max_init = max_init
        self.quan_w  = LsqQuantizer4weight(
                        bit=self.nbit_w,
                        all_positive=self.all_positive,
                        per_channel=self.per_channel,
                        per_channel_num=self.weight.shape[0],
                        max_init=self.max_init)
        self.quan_input = quan_input
        if self.quan_input:
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=self.all_positive,
                            per_channel=False)
            
    # @weak_script_method
    def forward(self, x, scale_x=None):
        global global_idx
        if self.quan_input:
            x, scale_x = self.quan_a(x)
        else:
            assert scale_x is not None

        w = self.weight
        b = self.bias

        weight_integer, weight_scaling_factor = self.quan_w(w)
        weight_integer = weight_integer.to(x.device)
        weight_scaling_factor = weight_scaling_factor.to(x.device)

        if b != None:
            b = b.to(x.device)
            bias_integer = SymmetricQuantFunction.apply(b, 16, scale_x * weight_scaling_factor.squeeze()) * scale_x * weight_scaling_factor.squeeze()
            bias_integer = bias_integer.to(x.device)
        else:
            bias_integer = None

        output = F.conv2d(x, weight_integer, bias_integer, self.stride, self.padding, self.dilation, self.groups) 
        return output

class QuanConv(nn.Conv2d):
    """docstring for QuanConv"""

    def __init__(self, in_channels, out_channels, kernel_size, quan_input=True,
                 nbit_w=8, nbit_a=8, stride=1, padding=0, per_channel=True,
                 dilation=1, groups=1, max_init=False, bias=True, fake=False):
        super(QuanConv, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            groups, bias)
        self.per_channel = per_channel
        self.all_positive = False
        self.nbit_w = nbit_w
        self.nbit_a = nbit_a
        self.w = torch.zeros(self.weight.shape)
        self.b = torch.zeros(self.weight.shape[0])
        self.max_init = max_init
        self.quan_w  = LsqQuantizer4weight(
                        bit=self.nbit_w,
                        all_positive=self.all_positive,
                        per_channel=self.per_channel,
                        per_channel_num=self.weight.shape[0],
                        max_init=self.max_init)
        self.quan_input = quan_input
        if self.quan_input:
            self.quan_a  = LsqQuantizer4input(
                            bit=self.nbit_a,
                            all_positive=False,
                            per_channel=False)

        self.psum_quan_IS = True
        if fake: self.psum_quan_IS = False
        if self.psum_quan_IS:
            self.Tn = 32
            self.gs = 6
            self.pbit = 8
            self.modified_init= True
            self.lsq_p = nn.ModuleList()  # 使用nn.ModuleList来管理参数列表
            for i in range(self.weight.shape[1] // self.Tn):
                lsq_quantizer = LsqQuantizer4input(
                                        bit=self.pbit,
                                        all_positive=False,
                                        per_channel=False)
                self.lsq_p.append(lsq_quantizer)
            self.loss_type = nn.MSELoss()
            self.loss_weight = 1
            self.psum_loss = 0.0
        
    def psum_quantizer_IS_2(self, input, weight, bias):
        B, C, H, W = input.shape
        gs=self.gs
        Tn=self.Tn
        kh, kw = weight.shape[2], weight.shape[3]
        weight = weight.reshape(-1, C//Tn, Tn, kh, kw).transpose(0, 1).reshape(-1, Tn, kh, kw)

        partial_sum_output = F.conv2d(input, weight, stride=1, bias=None, groups=C//Tn)  # Shape: (B * C//Tn, C_out*C//Tn, H, W)

        # 将 partial sum 的输出 reshape 回原来的形状并累加
        output = partial_sum_output.view(B, C // Tn, H, W).sum(dim=1, keepdim=True)

        
        if bias is not None: output = output + bias
        else: output = output
        return output


    # @weak_script_method
    def forward(self, x, scale_x=None):
        global global_idx
        if self.quan_input:
            x, scale_x = self.quan_a(x)
        else:
            assert scale_x is not None
            
        w = self.weight
        b = self.bias

        weight_integer, weight_scaling_factor = self.quan_w(w)
        weight_integer = weight_integer.to(x.device)
        weight_scaling_factor = weight_scaling_factor.to(x.device)
        
        if b != None:
            b = b.to(x.device)
            bias_integer = SymmetricQuantFunction.apply(b, 16, scale_x * weight_scaling_factor.squeeze()) * scale_x * weight_scaling_factor.squeeze()
            bias_integer = bias_integer.to(x.device)
        else:
            bias_integer = None

        if self.psum_quan_IS:
            output3 = F.conv2d(x, weight_integer, bias_integer, self.stride, self.padding, self.dilation, self.groups)
            output2 = self.psum_quantizer_IS_3(x, weight_integer, bias_integer) 
            psum_loss = self.loss_type(output2, output3)
        else:
            output2 = F.conv2d(x, weight_integer, bias_integer, self.stride, self.padding, self.dilation, self.groups) 

        return output2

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
