#ModelNetDataset_class.py
import os
import numpy as np
import glob
import re
import trimesh

import torch
from torch.utils.data import Dataset
import torchvision.transforms.v2 as transforms


####################################################################################################################################################

class ModelNetDataset(Dataset):
    """
    Dataset class for loading ModelNet voxel grids and their class and orientation labels.
    Loads .binvox files from the train or test directory, converts voxel grids into tensors, and applies a random rotation around the z-axis. Returns the voxel grid, class index, orientation index, and applied rotation angle.
    """
    def __init__(self, root_folder, class_list, pose_plan, mode='train', transform=None ):
        """
        Initialize the dataset and collect the paths to the voxel files.

        Args:
            root_folder: Directory containing the train and test subdirectories.
            class_list: List of class names used to assign class indices.
            pose_plan: List containing the number of orientation labels for each class, ordered alphabetically by class name.
            mode: Dataset split to load ('train' or 'test').
            transform: Optional transform applied to the voxel tensor.
        """

        self.root_folder = root_folder
        self.mode=mode
        self.transform = transform
        
        # Compute the starting orientation index for each class (labels assigned in contiguous range across all classes)
        self.cumulative_rot = np.concatenate(([0], np.cumsum(pose_plan)[:-1]))
        
        self.nrot=pose_plan # Number of orientation labels assigned to each class
        
        self.classes = sorted( class_list )# Alphabetical sorting for consistent class indices
        self.n_classes = len(self.classes)
        print("folders:",self.root_folder,"\n")
        print("classes:",self.classes,"\n")

        dirname = 'train' if mode=="train" else 'test'

        self.paths=[]

        # Collect the paths to all voxel files in the selected split
        for paths in glob.glob(os.path.join(self.root_folder, dirname, '*.binvox')): 
            self.paths.append(paths)


    def __len__(self):
        """
        Return the number of voxel files in the dataset.
        """
        return len(self.paths)


    def __getitem__(self, index ):
        """
        Load a voxel grid and return its class and orientation labels.
        The voxel grid is converted into a tensor, randomly rotated around the z-axis, and assigned an orientation index based on its class and the applied rotation.

        Args:
            index: Index of the voxel file to load.
        Returns:
            A tuple containing the voxel tensor, class index, orientation index and rotation angle.
        """
        file_name=self.paths[index] 
        # Extract class name from voxel file name
        class_name=re.split(r"_+\d+\.binvox",os.path.basename(file_name))[0]

        
        class_index=self.classes.index(class_name)# Get class index from the alphabetically sorted class list
        
        voxel_grid = trimesh.load(file_name)
        
        #Convert to torch tensor and add channel dimension
        voxel_data = torch.from_numpy(voxel_grid.matrix.astype(np.float32)).unsqueeze(0)

        # Randomly rotate the voxel grid around the z-axis
        angle = np.random.choice([0, 90, 180, 270])

        # Permute the tensor axes to apply the rotation in the xy-plane
        # voxel_data: (c, x, y, z)

        tvoxel_data=torch.swapaxes(voxel_data,1,2)
        # tvoxel_data: (c, y, x, z)

        tvoxel_data=torch.swapaxes(tvoxel_data,1,3)
        # tvoxel_data: (c, z, x, y)

        tvoxel_data=transforms.functional.rotate(tvoxel_data,angle)
        # tvoxel_data: (c, z, x, y)

        # Restore the original axis order.
        tvoxel_data=torch.swapaxes(tvoxel_data,3,1)
        # tvoxel_data: (c, y, x, z)

        voxel_data=torch.swapaxes(tvoxel_data,1,2)
        # voxel_data: (c, x, y, z)


        # Assign the orientation index using the bins defined for this class.       
        bins = np.arange(0, self.nrot[class_index]) / self.nrot[class_index] * 360
        relative_rotation_index = np.digitize(angle, bins=bins) - 1

        # Convert the relative orientation index into a global index using the starting index assigned to the current class
        rotation_index = self.cumulative_rot[class_index] + relative_rotation_index

        #Assign rotational index (old method, incorrect)
        #rotation_index = self.cumulative_rot[class_index] + np.mod(angle,self.nrot[class_index])
        #rotation_index = rotation_index % sum(self.nrot) 
        
        if self.transform:
            tensor = self.transform(voxel_data)
        else: tensor=voxel_data

        return (tensor, class_index, rotation_index, angle)
