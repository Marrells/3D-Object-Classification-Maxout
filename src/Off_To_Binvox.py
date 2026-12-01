#!/usr/bin/env python
# coding: utf-8

import glob
import re
import trimesh
import os
import time
from tqdm import tqdm


#Single item conversion
def VoxConversion(load_path,fraction,radius,dirname,save_path):
    """
    Convert an .off mesh file into a .binvox voxel grid.

    The mesh is voxelized around its centroid using the specified voxel size and radius. The resulting voxel grid is saved in the designated directory and is only generated if the output file does not already exist.

    Args:
        load_path: Path to the input .off mesh file.
        fraction: Factor used to determine voxel size from the mesh scale.
        radius: Radius of the voxelization region in voxel units.
        dirname: Dataset split directory ('train' or 'test').
        save_path: Root directory where the voxel grids are saved.
    """
    # Extract the mesh file name without its extension and set binvox file name
    name = re.split(r".off", os.path.basename(load_path))[0]
    save_name=os.path.join(save_path,dirname,name+".binvox")
    
    # Skip conversion if the voxel file already exists
    if not os.path.exists(save_name):
        # Load mesh from .off file
        mesh = trimesh.load(load_path)

        # Voxelize the mesh around its centroid
        voxel_grid = trimesh.voxel.creation.local_voxelize(mesh, mesh.centroid, pitch=mesh.scale/fraction, radius=radius, fill=True)
        # Free memory
        del mesh 

        # Export voxel grid in .binvox format
        voxel_grid.export(save_name,file_type="binvox")

        # Free memory
        del voxel_grid

######################################################################################

# Define the input dataset and output voxel-grid directories
dataset_folder="./data/ModelNet10"
save_folder="./data/BinvoxModelNet10"

# Retrieve and sort the dataset class names
classes = sorted([f for f in os.listdir(dataset_folder) if os.path.isdir(os.path.join(dataset_folder,f))] )
print(classes)

# Collect the paths to all .off meshes in the training split
train_paths=[]
test_paths=[]
train_dirname="train"
for j in classes:
            for paths in glob.glob(os.path.join(dataset_folder,j,train_dirname,'*.off')):
                train_paths.append(paths)
                
# Same operation for test split
test_dirname="test"
for j in classes:
            for paths in glob.glob(os.path.join(dataset_folder,j,test_dirname,'*.off')):
                test_paths.append(paths)

for i in tqdm(train_paths):
    VoxConversion(i,fraction=30,radius=15,dirname="train",save_path=save_folder)
for i in tqdm(test_paths):
    VoxConversion(i,fraction=30,radius=15,dirname="test",save_path=save_folder)

