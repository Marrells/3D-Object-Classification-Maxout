import torch
from torch.autograd import Function,Variable

# Max-out Adapted to 5D input tensors from:
# https://github.com/Usama113/Maxout-PyTorch/blob/master/Maxout.ipynb

class MaxOut3D(Function):
    """Apply Maxout activation to 5D tensors by grouping
      channels in pairs."""
    @staticmethod
    def forward(ctx, input):
        """Group channels in pairs and retain the maximum
          of each pair.

        The input is expected to be a 5D tensor 
        (batch, channels, depth, height, width). 
        The channel dimension is reshaped to
        separate each group of channels before 
        computing the maximum.
        """
        x = input
        max_out = 2 #Maxout Parameter
        kernels = x.shape[1]  #number of input feature maps
        feature_maps = int(kernels / max_out) #number of output feature maps

        #Input shape (B, C, D, H, W) -> Output shape (B, C/2, 2, D, H, W) 
        # where after grouping there's C/2 channels, and the additional index that identifies the element of the channel pairs
        out_shape = (x.shape[0], feature_maps, max_out, x.shape[2], x.shape[3], x.shape[4])
        x= x.view(out_shape)
        y, indices = torch.max(x, 2)
        ctx.save_for_backward(input)
        ctx.indices = indices
        ctx.max_out = max_out
        return y

    @staticmethod
    def backward(ctx, grad_output):
        """Propagate gradients only through the selected maximum.

        The indices saved during the forward pass identify which
        channel in each pair produced the maximum. Gradients are
        propagated to those channels, while the others receive zero.
        """
        # Uses Variable and ctx.saved_variables. In newer PyTorch versions, 
        # tensors are retrieved via ctx.saved_tensors and Variable is no longer needed
        input1 = ctx.saved_variables[0]
        indices = Variable(ctx.indices)
        max_out = ctx.max_out
        input = input1.clone()
        for i in range(max_out):
            a0 = indices == i
            input[:, i:input.data.shape[1]:max_out] = a0.float() * grad_output
        return input