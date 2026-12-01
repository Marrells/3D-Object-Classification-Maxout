import torch
import torch.nn as nn
from torch.nn import BatchNorm3d,Conv3d,Dropout3d,Dropout,MaxPool3d,Linear,Softmax,Flatten,ReLU
from MaxOut import MaxOut3D

###################################################################################################################################################################################
class Orion(nn.Module):

    def __init__(self, Ni, n_classes, pose_plan):
        """
        Ni - Input size
        n_classes - number of output neurons
        pose_plan - list containing the number of orientational labels per class
        """
        super().__init__()
        self.n_classes=n_classes
        self.Ni=Ni
        self.pose_plan=pose_plan

        #1st conv
        self.conv1=Conv3d(in_channels=Ni, out_channels=32, kernel_size=5, stride=2)
        self.bn1=BatchNorm3d(32)
        self.relu=ReLU()
        self.drop1=Dropout(p=0.3)
        
        #2nd conv
        self.conv2=Conv3d( in_channels=32, out_channels=32, kernel_size=3)
        self.bn2=BatchNorm3d(32)
        self.relu=ReLU()
        self.maxp=MaxPool3d(kernel_size=(2, 2, 2))
        self.drop2=Dropout(p=0.4)
         
        #1st linear
        self.flat=Flatten()
        self.lin1=Linear(in_features=32*6*6*6, out_features=128)
        self.relu=ReLU()
        self.drop3=Dropout(p=0.5)
            
        #2nd Linear:
        self.lin2=Linear(in_features=128, out_features=n_classes)#class_task
        self.soft=Softmax(dim=1)
        self.orient_layer=Linear(in_features=128, out_features=pose_plan)#orient_task
        self.soft=Softmax(dim=1)
        
        #Uniformly initialize weights and initialize biases to 0
        self.apply(self._init_weights)
        print('Network initialized')

    def _init_weights(self, module):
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
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        x=self.drop1(x)
        #2nd conv
        x=self.conv2(x)
        x=self.bn2(x)
        x=self.relu(x)
        x=self.maxp(x)#maxpooling
        x=self.drop2(x)
        x=self.flat(x)
        #1st linear
        x=self.lin1(x)
        x=self.relu(x)
        x=self.drop3(x)
        #2nd linear
        lin2=self.lin2(x)
        lin2=self.soft(lin2)#class
        orient_output=self.orient_layer(x)
        orient_output=self.soft(orient_output)#orientation
        return lin2,orient_output
 
#######################################################################################
class Enhanced_OrionNet_v1(nn.Module):
    """
    ENHANCED ORION V1:
    Same dropout probabilities as base Voxnet (1st conv, 2nd conv, 1st lin)=(0.3,0.4,0.5)
    Added MaxOut unit after 2nd conv layer, MaxOutParam=2
    """
    def __init__(self, Ni, n_classes, pose_plan):
        """
        Ni - Input size
        n_classes - number of output neurons
        pose_plan - list containing the number of orientational labels per class
        """
        super().__init__()
        self.n_classes=n_classes
        self.Ni=Ni
        self.pose_plan=pose_plan

        #1st conv
        self.conv1=Conv3d(in_channels=Ni, out_channels=32, kernel_size=5, stride=2)
        self.bn1=BatchNorm3d(32)
        self.relu=ReLU()
        self.drop1=Dropout3d(p=0.3)

        #2nd conv
        self.conv2=Conv3d(in_channels=32, out_channels=32, kernel_size=3)
        self.bn2=BatchNorm3d(32)
        self.mo=MaxOut3D.apply #halves the number of out channels
        self.maxp=MaxPool3d(kernel_size=(2,2,2))
        self.drop2=Dropout3d(p=0.4)
        
        #1st linear
        self.flat=Flatten()
        self.lin1=Linear(in_features=16*6*6*6, out_features=128)
        self.relu=ReLU()
        self.drop3=Dropout(p=0.5)

        #2nd linear
        self.lin2=Linear(in_features=128, out_features=n_classes)#class_task
        self.soft=Softmax(dim=1)
        self.orient_layer=Linear(in_features=128, out_features=pose_plan)#orient_task
        self.soft=Softmax(dim=1)
        
        #Uniformly initialize weights and initialize biases to 0
        self.apply(self._init_weights)
        print('Network initialized')

    def _init_weights(self, module):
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
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        x=self.drop1(x)
        #2nd conv
        x=self.conv2(x)
        x=self.bn2(x)
        x=self.mo(x)#MaxOut
        x=self.maxp(x)#maxpooling
        x=self.drop2(x)
        x=self.flat(x)
        #1st linear
        x=self.lin1(x)
        x=self.relu(x)
        x=self.drop3(x)
        #2nd linear
        lin2=self.lin2(x)
        lin2=self.soft(lin2)#class
        orient_output=self.orient_layer(x)
        orient_output=self.soft(orient_output)#orientation
        return lin2,orient_output
        
#######################################################################################
class Enhanced_OrionNet_v2(nn.Module):
    """
    ENHANCED ORION V2:
    Same as extended orion
    4 conv layers, feature maps: 32->64->128->256
    Maxpool after conv layers, stride 2, kernel size (2x2x2)
    Dropout probs (1st conv,2nd conv,3rd conv,4th conv,1st lin)=(0.1,0.2,0.2,0.3,0.4)   
    """
    def __init__(self, Ni, n_classes, pose_plan):
        """
        Ni - Input size
        n_classes - number of output neurons
        pose_plan - list containing the number of orientational labels per class
        """
        super().__init__()
        self.n_classes=n_classes
        self.Ni=Ni
        self.pose_plan=pose_plan

        #1st conv
        self.conv1=Conv3d(in_channels=Ni, out_channels=32, kernel_size=3, stride=2)
        self.bn1=BatchNorm3d(32)
        self.relu=ReLU()
        self.drop1=Dropout3d(p=0.1)
        
        #2nd conv
        self.conv2=Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        self.bn2=BatchNorm3d(64)
        self.relu=ReLU()
        self.drop2=Dropout3d(p=0.2)

        #3nd conv
        self.conv3=Conv3d(in_channels=64, out_channels=128, kernel_size=3, stride=1)
        self.bn3=BatchNorm3d(128)
        self.relu=ReLU()
        self.drop3=Dropout3d(p=0.2)
        
        #4th conv
        self.conv4=Conv3d(in_channels=128, out_channels=256, kernel_size=3, stride=1)
        self.bn4=BatchNorm3d(256)
        self.relu=ReLU()
        self.maxp=MaxPool3d(kernel_size=(2,2,2), stride=2)
        self.drop4=Dropout3d(p=0.3)
        
        #1st linear
        self.flat=Flatten()
        self.lin1=Linear(in_features=256*4*4*4, out_features=128)
        self.relu=ReLU()  
        self.drop5=Dropout(p=0.4)
        
        #2nd linear
        self.lin2=Linear(in_features=128, out_features=n_classes)#class_task
        self.soft=Softmax(dim=1)
        self.orient_layer=Linear(in_features=128, out_features=pose_plan)#orient_task
        self.soft=Softmax(dim=1)
        
        #Uniformly initialize weights and initialize biases to 0
        self.apply(self._init_weights)
        print('Network initialized')




    def _init_weights(self, module):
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
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        x=self.drop1(x)
        #2nd conv
        x=self.conv2(x)
        x=self.bn2(x)
        x=self.relu(x)
        x=self.drop2(x)
        #3rd conv
        x=self.conv3(x)
        x=self.bn3(x)
        x=self.relu(x)
        x=self.drop3(x)
        #4th conv
        x=self.conv4(x)
        x=self.bn4(x)
        x=self.relu(x)
        x=self.maxp(x)#maxpooling
        x=self.drop4(x)
        x=self.flat(x)
        #1st linear
        x=self.lin1(x)
        x=self.relu(x)
        x=self.drop5(x)
        #2nd linear
        lin2=self.lin2(x)
        lin2=self.soft(lin2)#class
        orient_output=self.orient_layer(x)
        orient_output=self.soft(orient_output)#orientation
        return lin2,orient_output
        
#######################################################################################
class Enhanced_OrionNet_v3(nn.Module):
    """
    #ENHANCED ORION V3:
    same as V2, but MaxOut unit after every convolutional layer except the first one,
    different number of kernels per layer and MaxPooling stride=1
    """
    def __init__(self, Ni, n_classes, pose_plan):
        """
        Ni - Input size
        n_classes - number of output neurons
        pose_plan - list containing the number of orientational labels per class
        """
        super().__init__()
        self.n_classes=n_classes
        self.Ni=Ni
        self.pose_plan=pose_plan

        #1st conv
        self.conv1=Conv3d(in_channels=Ni, out_channels=32, kernel_size=3, stride=2)
        self.bn1=BatchNorm3d(32)
        self.relu=ReLU()
        self.drop1=Dropout3d(p=0.2)
        
        #2nd conv
        self.conv2=Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        self.bn2=BatchNorm3d(64)
        self.mo=MaxOut3D.apply#halves the number of out channels, instead of 2nd ReLU
        self.drop2=Dropout3d(p=0.2)

        #3nd conv
        self.conv3=Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        self.bn3=BatchNorm3d(64)
        self.mo=MaxOut3D.apply#instead of 3rd ReLU
        self.drop3=Dropout3d(p=0.2)
        
        #4th conv
        self.conv4=Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        self.bn4=BatchNorm3d(64)
        self.mo=MaxOut3D.apply# instead of 4th ReLU
        self.maxp=MaxPool3d(kernel_size=(2,2,2),stride=1)
        self.drop4=Dropout3d(p=0.3)
        
        #1st linear
        self.flat=Flatten()
        self.lin1=Linear(in_features=32*8*8*8, out_features=128)
        self.relu=ReLU()
        self.drop5=Dropout(p=0.4)
            
        #2nd linear
        self.lin2=Linear(in_features=128, out_features=n_classes)#class_task
        self.soft=Softmax(dim=1)
        self.orient_layer=Linear(in_features=128, out_features=pose_plan )#orient_task
        self.soft=Softmax(dim=1)
        
        #Uniformly initialize weights and initialize biases to 0
        self.apply(self._init_weights)
        print('Network initialized')

    def _init_weights(self, module):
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
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)#ReLU
        x=self.drop1(x)
        #2nd conv
        x=self.conv2(x)
        x=self.bn2(x)
        x=self.mo(x)#MaxOut
        x=self.drop2(x)
        #3rd conv
        x=self.conv3(x)
        x=self.bn3(x)
        x=self.mo(x)#MaxOut
        x=self.drop3(x)
        #4th conv
        x=self.conv4(x)
        x=self.bn4(x)
        x=self.mo(x)#MaxOut
        x=self.maxp(x)#maxpooling
        x=self.drop4(x)
        x=self.flat(x)
        #1st linear
        x=self.lin1(x)
        x=self.relu(x)
        x=self.drop5(x)
        #2nd linear
        lin2=self.lin2(x)
        lin2=self.soft(lin2)#class
        orient_output=self.orient_layer(x)
        orient_output=self.soft(orient_output)#orientation
        return lin2,orient_output
        