import torch
import torch.nn as nn
from torch.nn import (BatchNorm3d, Conv3d,
                      Dropout3d, Dropout,
                      MaxPool3d, Linear,
                      Softmax, Flatten,
                      ReLU)

from .MaxOut import MaxOut3D
#######################################################################################
class VoxNet(nn.Module):

    def __init__(self, Ni, n_classes):
        """Baseline VoxNet architecture for 3D object classification.
        Args:
            Ni: Number of input channels.
            n_classes: Number of output classes.
        """
        super().__init__()
        self.n_classes = n_classes
        self.Ni = Ni

        #1st conv
        self.conv1 = Conv3d(in_channels = Ni, out_channels = 32, kernel_size = 5, stride = 2)
        self.bn1 = BatchNorm3d(32)
        self.relu = ReLU()
        self.drop1 = Dropout(p = 0.3)
        
        #2nd conv
        self.conv2 = Conv3d(in_channels = 32, out_channels = 32, kernel_size = 3)
        self.bn2 = BatchNorm3d(32)
        self.relu = ReLU()
        self.maxp = MaxPool3d(kernel_size = (2,2,2))
        self.drop2 = Dropout(p = 0.4)

        #1st linear
        self.flat = Flatten()
        self.lin1 = Linear(in_features = 32*6*6*6, out_features = 128)
        self.relu = ReLU()  
        self.drop3 = Dropout(p = 0.5)
            
        #2nd linear
        self.lin2 = Linear( in_features = 128, out_features = n_classes)
        self.soft = Softmax(dim = 1)

        
        self.apply(self._init_weights)
        print('Network initialized')

    def _init_weights(self, module):
        """Initialize convolutional and linear layers"""
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
        if isinstance(module, torch.nn.Conv3d):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x):
        #1st conv
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.drop1(x)

        #2nd conv
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.maxp(x) # Max pooling
        x = self.drop2(x)
        x = self.flat(x)

        #1st linear
        x = self.lin1(x)
        x = self.relu(x)
        x = self.drop3(x)

        #2nd linear
        x = self.lin2(x)
        x = self.soft(x)
        return x
        
#######################################################################################
class Enhanced_VoxNet_v1(nn.Module):
    """
    ENHANCED VOXNET V1:
    VoxNet variant with Maxout after the second convolution.

    Maintains the dropout probabilities of the baseline VoxNet:
    0.3 after the first convolution, 0.4 after the second
    convolution, and 0.5 after the first fully connected layer.
    Adds MaxOut unit after 2nd conv layer, with a grouping param of 2
    """
    def __init__(self, Ni, n_classes):
        """
        Args:
            Ni: Number of input channels.
            n_classes: Number of output classes.
        """
        super().__init__()
        self.n_classes = n_classes
        self.Ni = Ni

        #1st conv layer
        self.conv1 = Conv3d(in_channels = Ni, out_channels = 32, kernel_size = 5, stride = 2)
        self.bn1 = BatchNorm3d(32)
        self.relu = ReLU()
        self.drop1 = Dropout3d(p = 0.3)

        #2nd conv layer
        self.conv2 = Conv3d(in_channels = 32, out_channels = 32, kernel_size = 3)
        self.bn2 = BatchNorm3d(32)
        self.mo = MaxOut3D.apply #halves the number of out channels
        self.maxp = MaxPool3d(kernel_size = (2,2,2))
        self.drop2 = Dropout3d(p = 0.4)
        
        #1st linear layer
        self.flat = Flatten()
        self.lin1 = Linear(in_features = 16*6*6*6, out_features = 128)
        self.relu = ReLU()
        self.drop3 = Dropout(p = 0.5)

        #2nd linear layer (output)
        self.lin2 = Linear(in_features = 128, out_features = n_classes)
        self.soft = Softmax(dim = 1)

        
        self.apply(self._init_weights)
        print('Network initialized')

    def _init_weights(self, module):
        """Initialize convolutional and linear layers"""
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
        if isinstance(module, torch.nn.Conv3d):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x):
        #1st conv
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.drop1(x)
        
        #2nd conv
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.mo(x)# MaxOut halves the feature channels
        x = self.maxp(x)# Max pooling
        x = self.drop2(x)
        x = self.flat(x)
        
        #1st linear
        x = self.lin1(x)
        x = self.relu(x)
        x = self.drop3(x)

        #2nd linear
        x = self.lin2(x)
        x = self.soft(x)
        return x
        
#######################################################################################
class Enhanced_VoxNet_v2(nn.Module):
    """
    ENHANCED VOXNET V2:
    Inspired by the extended ORION architecture, without
    its orientation-related output. The 4 convolutional layers
    use 32, 64, 128 and 256 feature maps, respectively.
    Max pooling applied after the fourth convolutional layer.

    Dropout probabilities:
        Convolutional layers: 0.1, 0.2, 0.2, 0.3
        First fully connected layer: 0.4
    """
    def __init__(self, Ni, n_classes):
        """
        Args:
            Ni: Number of input channels.
            n_classes: Number of output classes.
        """
        super().__init__()
        self.n_classes = n_classes
        self.Ni = Ni

        #1st conv layer
        self.conv1 = Conv3d(in_channels = Ni, out_channels = 32, kernel_size = 3, stride = 2)
        self.bn1 = BatchNorm3d(32)
        self.relu = ReLU()
        self.drop1 = Dropout3d(p = 0.1)
        
        #2nd conv layer
        self.conv2 = Conv3d(in_channels = 32, out_channels = 64, kernel_size = 3, stride = 1)
        self.bn2 = BatchNorm3d(64)
        self.relu = ReLU()
        self.drop2 = Dropout3d(p = 0.2)

        #3nd conv layer
        self.conv3 = Conv3d(in_channels = 64, out_channels = 128, kernel_size = 3, stride = 1)
        self.bn3 = BatchNorm3d(128)
        self.relu = ReLU()
        self.drop3 = Dropout3d(p = 0.2)
        
        #4th conv layer
        self.conv4 = Conv3d(in_channels = 128, out_channels = 256, kernel_size = 3, stride = 1)
        self.bn4 = BatchNorm3d(256)
        self.relu = ReLU()
        self.maxp = MaxPool3d(kernel_size = (2,2,2), stride = 2)
        self.drop4 = Dropout3d(p = 0.3)
        
        #1st linear layer
        self.flat = Flatten()
        self.lin1 = Linear(in_features = 256*4*4*4, out_features = 128)
        self.relu = ReLU()  
        self.drop5 = Dropout(p = 0.4)
            
        #2nd linear layer (output)
        self.lin2 = Linear(in_features = 128, out_features = n_classes)
        self.soft = Softmax(dim = 1)

        
        self.apply(self._init_weights)
        print('Network initialized')

    def _init_weights(self, module):
        """Initialize convolutional and linear layers"""
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
        if isinstance(module, torch.nn.Conv3d):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self,x):
        #1st conv
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.drop1(x)

        #2nd conv
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.drop2(x)

        #3rd conv
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.drop3(x)

        #4th conv
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.maxp(x)# Max pooling
        x = self.drop4(x)
        x = self.flat(x)

        #1st linear
        x = self.lin1(x)
        x = self.relu(x)
        x = self.drop5(x)

        #2nd linear
        x = self.lin2(x)
        x = self.soft(x)
        return x

#######################################################################################
class Enhanced_VoxNet_v3(nn.Module):
    """
    ENHANCED VOXNET V3:
    VoxNet variant with Maxout after convolutional layers 2-4.

    Same structure as V2, with the addition of Maxout, which reduces the 64 channels produced by each
    of the last three convolutional layers to 32. Max pooling
    is applied after the fourth convolutional layer with a stride
    of 1.
    """
    def __init__(self, Ni, n_classes):
        """
        Args:
            Ni: Number of input channels.
            n_classes: Number of output classes.
        """

        super().__init__()
        self.n_classes = n_classes
        self.Ni = Ni

        #1st conv layer
        self.conv1 = Conv3d(in_channels = Ni, out_channels = 32, kernel_size = 3, stride = 2)
        self.bn1 = BatchNorm3d(32)
        self.relu = ReLU()
        self.drop1 = Dropout3d(p = 0.2)
        
        #2nd conv layer
        self.conv2 = Conv3d(in_channels = 32, out_channels = 64, kernel_size = 3, stride = 1)
        self.bn2 = BatchNorm3d(64)
        self.mo = MaxOut3D.apply#halves the number of out channels
        self.drop2 = Dropout3d(p = 0.2)

        #3nd conv layer
        self.conv3 = Conv3d(in_channels = 32, out_channels = 64, kernel_size = 3, stride = 1)
        self.bn3 = BatchNorm3d(64)
        self.mo = MaxOut3D.apply#halves the number of out channels
        self.drop3 = Dropout3d(p = 0.2)
        
        #4th conv layer
        self.conv4 = Conv3d(in_channels = 32, out_channels = 64, kernel_size = 3, stride = 1)
        self.bn4 = BatchNorm3d(64)
        self.mo = MaxOut3D.apply#halves the number of out channels
        self.maxp = MaxPool3d(kernel_size = (2,2,2), stride = 1)
        self.drop4 = Dropout3d(p = 0.3)
        
        #1st linear layer
        self.flat = Flatten()
        self.lin1 = Linear(in_features = 32*8*8*8, out_features = 128)
        self.relu = ReLU()
        self.drop5 = Dropout(p = 0.4)
            
        #2nd linear layer
        self.lin2 = Linear( in_features = 128, out_features = n_classes)
        self.soft = Softmax(dim = 1)
        
        
        self.apply(self._init_weights)
        print('Network initialized')

    def _init_weights(self, module):
        """Initialize convolutional and linear layers"""
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
        if isinstance(module, torch.nn.Conv3d):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self,x):
        #1st conv
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.drop1(x)

        #2nd conv
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.mo(x)# MaxOut halves the feature channels
        x = self.drop2(x)

        #3rd conv
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.mo(x)# MaxOut halves the feature channels
        x = self.drop3(x)

        #4th conv
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.mo(x)# MaxOut halves the feature channels
        x = self.maxp(x)# Max pooling
        x = self.drop4(x)
        x = self.flat(x)      

        #1st linear
        x = self.lin1(x)
        x = self.relu(x)
        x = self.drop5(x)
        
        #2nd linear
        x = self.lin2(x)
        x = self.soft(x)
        return x