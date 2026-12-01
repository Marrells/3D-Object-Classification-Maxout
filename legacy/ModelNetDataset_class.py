import os
import numpy as np
import glob
import re
import trimesh

import torch
from torch.utils.data import Dataset
import torchvision.transforms.v2 as transforms

rng = np.random.default_rng()

####################################################################################################################################################

class ModelNetDataset(Dataset):

    def __init__(self, root_folder, class_list, pose_plan, mode='train', transform=None ):
        #root_folder is where the dataset is located
        #pose_plan is a list whose i-eth element contains the number of rotation labels of i-eth class (sorted by alphabetic order)

        self.root_folder = root_folder
        self.mode=mode
        self.transform = transform
        self.cumulative_rot=np.cumsum(pose_plan)#find base rotational label/index (of the unrotated item) for i-eth item
        self.nrot=pose_plan #contains the number of rotation labels per class
        self.classes = sorted( class_list )
        self.n_classes = len(self.classes)
        print("folders:",self.root_folder,"\n")
        print("classes:",self.classes,"\n")

        dirname = 'train' if mode=="train" else 'test'

        self.paths=[]

        for paths in glob.glob(os.path.join(self.root_folder, dirname, '*.binvox')): 
            self.paths.append(paths)


    def __len__(self):
        return len(self.paths)


    def __getitem__(self, index ):
        
        file_name=self.paths[index] 
        class_name=re.split(r"_+\d+\.binvox",os.path.basename(file_name))[0]#get the class name
        class_index=self.classes.index(class_name)#get the index associated to the name
        voxel_grid = trimesh.load(file_name)#load voxel grid as numpy array
        #Add channel dimension
        voxel_data = torch.from_numpy(voxel_grid.matrix.astype(np.float32)).unsqueeze(0)
        
        #Rotate along z axis of a random integer and associate rotation label:
        angle=rng.choice([0,90,180,270],size=1)
        #voxel_data shape = (c,x,y,z)
        tvoxel_data=torch.swapaxes(voxel_data,1,2)
        #tvoxel_data shape = (c,y,x,z)
        tvoxel_data=torch.swapaxes(tvoxel_data,1,3)
        #tvoxel_data= (c,z,x,y)
        tvoxel_data=transforms.functional.rotate(tvoxel_data,angle)
        #tvoxel_data= (c,z,x,y)
        tvoxel_data=torch.swapaxes(tvoxel_data,3,1)
        #tvoxel_data= (c,y,x,z)
        voxel_data=torch.swapaxes(tvoxel_data,1,2)
        #voxel_data= (c,x,y,z)
        
        #Assign rotational index
        rotation_index=self.cumulative_rot[class_index]+np.mod(angle,self.nrot[class_index])
        rotation_index = rotation_index % sum(self.nrot)
        
        if self.transform:
            tensor = self.transform(voxel_data)
        else: tensor=voxel_data

        return (tensor,class_index,rotation_index)
