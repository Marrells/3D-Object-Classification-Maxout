import torch
import torch.nn as nn
from torch.nn import Linear
from torch.autograd import Function,Variable

#Max-out class adapted to 5-D input tensors from https://github.com/Usama113/Maxout-PyTorch/blob/master/Maxoutorch.ipynb:

###################################################################################################################################################################################
class MaxOut3D(Function):

    @staticmethod
    def forward(ctx, input):
        x = input
        max_out=2 #Maxout Parameter
        kernels = x.shape[1]  #number of input feature maps
        feature_maps = int(kernels / max_out) #number of output feature maps
        out_shape = (x.shape[0], feature_maps, max_out, x.shape[2], x.shape[3],x.shape[4])
        x= x.view(out_shape)
        y, indices = torch.max(x, 2)
        ctx.save_for_backward(input)
        ctx.indices=indices
        ctx.max_out=max_out
        return y

    @staticmethod
    def backward(ctx, grad_output):
        input1=ctx.saved_variables[0]
        indices=Variable(ctx.indices)
        max_out=ctx.max_out
        input=input1.clone()
        for i in range(max_out):
            a0=indices==i
            input[:,i:input.data.shape[1]:max_out]=a0.float()*grad_output
        return input