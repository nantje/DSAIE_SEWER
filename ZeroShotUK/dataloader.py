import os
import pandas as pd
import numpy as np

import torch
from torch.utils.data import Dataset
from torchvision.datasets.folder import default_loader

Labels = ["RB","OB","PF","DE","FS","IS","RO","IN","AF","BE","FO","GR","PH","PB","OS","OP","OK", "VA", "ND"]



'''
These claases are used to extract the information from images when training and predicting.
'''



class MultiLabelDataset(Dataset):
    def __init__(self, annRoot, imgRoot, split="Train", transform=None, loader=default_loader, onlyDefects=False):
        super(MultiLabelDataset, self).__init__()

        # Store the root directory of the images and annotations, as well as the split (Train, Val, Test)
        self.imgRoot = imgRoot
        self.annRoot = annRoot
        self.split = split

        # Store the transform (rotation, scaling, etc.) and loader functions
        self.transform = transform
        self.loader = default_loader

        # Store the label names, excluding "VA" and "ND"
        self.LabelNames = Labels.copy()
        self.LabelNames.remove("VA")
        self.LabelNames.remove("ND")
        self.onlyDefects = onlyDefects

        self.num_classes = len(self.LabelNames)

        self.loadAnnotations()
        self.class_weights = self.getClassWeights()

    def loadAnnotations(self):
          
        '''
        Load the annotations from the CSV file corresponding to the specified split (Train, Val, Test).
        If onlyDefects is True, filter the annotations to include only images with defects.
        '''

        gtPath = os.path.join(self.annRoot, "SewerML_{}.csv".format(self.split))
        gt = pd.read_csv(gtPath, sep=",", encoding="utf-8", usecols = self.LabelNames + ["Filename", "Defect"])

        if self.onlyDefects:
            gt = gt[gt["Defect"] == 1]

        self.imgPaths = gt["Filename"].values
        self.labels = gt[self.LabelNames].values
        
    def __len__(self):
        return len(self.imgPaths)

    def __getitem__(self, index):

        '''
        Get the image and its corresponding labels at the specified index. Load the image using the loader function.
        Apply any specified transformations, and return the image, labels, and image path.
        '''

        path = self.imgPaths[index]

        img = self.loader(os.path.join(self.imgRoot, path))
        if self.transform is not None:
            img = self.transform(img)

        target = self.labels[index, :]

        return img, target, path

    def getClassWeights(self):

        '''
        Calculate class weights for each defect class based on the number of positive and negative samples in the dataset.
        The class weight for each defect is calculated as the ratio of negative samples to positive samples.
        Positive samples are those with a kind of defect (label = 1), while negative samples are those without the defect (label = 0).
        Return the class weights as a PyTorch tensor.
        Prepare the images and weights and targets for the dataloader to be used in training the model.
        '''

        data_len = self.labels.shape[0]
        class_weights = []

        for defect in range(self.num_classes):
            pos_count = len(self.labels[self.labels[:,defect] == 1])
            neg_count = data_len - pos_count

            class_weight = neg_count/pos_count if pos_count > 0 else 0
            class_weights.append(np.asarray([class_weight]))
        return torch.as_tensor(class_weights).squeeze()


class MultiLabelDatasetInference(Dataset):

    '''
    Similar to MultiLabelDataset, but used for inference. It loads images and their paths without labels.
    Prepare the images for inference by applying any specified transformations and returning the image and its path.
    In other words, prediction.
    '''

    def __init__(self, annRoot, imgRoot, split="Train", transform=None, loader=default_loader, onlyDefects=False):
        super(MultiLabelDatasetInference, self).__init__()
        self.imgRoot = imgRoot
        self.annRoot = annRoot
        self.split = split

        self.transform = transform
        self.loader = default_loader

        self.LabelNames = Labels.copy()
        self.LabelNames.remove("VA")
        self.LabelNames.remove("ND")
        self.onlyDefects = onlyDefects

        self.num_classes = len(self.LabelNames)

        self.loadAnnotations()

    def loadAnnotations(self):
        gtPath = os.path.join(self.annRoot, "SewerML_{}.csv".format(self.split)) # CHANGE HERE Name of CSV file for inference
        gt = pd.read_csv(gtPath, sep=",", encoding="utf-8", usecols = ["Filename"])

        self.imgPaths = gt["Filename"].values # Change here the column name to match the CSV file for inference ! IMPORTANT
        
    def __len__(self):
        return len(self.imgPaths)

    def __getitem__(self, index):
        path = self.imgPaths[index]

        img = self.loader(os.path.join(self.imgRoot, path))
        if self.transform is not None:
            img = self.transform(img)

        return img, path


class BinaryRelevanceDataset(Dataset):

    '''
    This class is used to indentify the presence of a specific defect in the images.
    You can specify this defect when traning the model.
    '''

    def __init__(self, annRoot, imgRoot, split="Train", transform=None, loader=default_loader, defect=None):
        super(BinaryRelevanceDataset, self).__init__()
        self.imgRoot = imgRoot
        self.annRoot = annRoot
        self.split = split

        self.transform = transform
        self.loader = default_loader

        self.LabelNames = Labels.copy()
        self.LabelNames.remove("VA")
        self.LabelNames.remove("ND")
        self.defect = defect

        assert self.defect in self.LabelNames

        self.num_classes = 1

        self.loadAnnotations()
        self.class_weights = self.getClassWeights()

    def loadAnnotations(self):
        gtPath = os.path.join(self.annRoot, "SewerML_{}.csv".format(self.split))
        gt = pd.read_csv(gtPath, sep=",", encoding="utf-8", usecols = ["Filename", self.defect])

        self.imgPaths = gt["Filename"].values
        self.labels =  gt[self.defect].values.reshape(self.imgPaths.shape[0], 1)
        
    def __len__(self):
        return len(self.imgPaths)

    def __getitem__(self, index):
        path = self.imgPaths[index]

        img = self.loader(os.path.join(self.imgRoot, path))
        if self.transform is not None:
            img = self.transform(img)

        target = self.labels[index]

        return img, target, path

    def getClassWeights(self):
        pos_count = len(self.labels[self.labels == 1])
        neg_count = self.labels.shape[0] - pos_count
        class_weight = np.asarray([neg_count/pos_count])

        return torch.as_tensor(class_weight)


class BinaryDataset(Dataset):

    '''
    This class identifies the presence of any defect in the images.
    '''

    def __init__(self, annRoot, imgRoot, split="Train", transform=None, loader=default_loader):
        super(BinaryDataset, self).__init__()
        self.imgRoot = imgRoot
        self.annRoot = annRoot
        self.split = split

        self.transform = transform
        self.loader = default_loader

        self.num_classes = 1

        self.loadAnnotations()
        self.class_weights = self.getClassWeights()

    def loadAnnotations(self):
        gtPath = os.path.join(self.annRoot, "SewerML_{}.csv".format(self.split))
        gt = pd.read_csv(gtPath, sep=",", encoding="utf-8", usecols = ["Filename", "Defect"])

        self.imgPaths = gt["Filename"].values
        self.labels =  gt["Defect"].values.reshape(self.imgPaths.shape[0], 1)
        print(self.labels.shape)
        
    def __len__(self):
        return len(self.imgPaths)

    def __getitem__(self, index):
        path = self.imgPaths[index]

        img = self.loader(os.path.join(self.imgRoot, path))
        if self.transform is not None:
            img = self.transform(img)

        target = self.labels[index]

        return img, target, path

    def getClassWeights(self):
        pos_count = len(self.labels[self.labels == 1])
        neg_count = self.labels.shape[0] - pos_count
        class_weight = np.asarray([neg_count/pos_count])

        return torch.as_tensor(class_weight)



if __name__ == "__main__":
    from torch.utils.data import DataLoader
    import torchvision.transforms as transforms

    # Define the transformations to be applied to the images, including resizing and converting to tensor
    transform = transforms.Compose(
        [transforms.Resize((224,224)),
        transforms.ToTensor()])

    # All images
    train = MultiLabelDataset(annRoot="./annotations", imgRoot="./Data", split="Train", transform=transform)
    # Only images with defects, multi-label
    train_defect = MultiLabelDataset(annRoot="./annotations", imgRoot="./Data", split="Train", transform=transform, onlyDefects=True)
    # All images, 0 for normal and 1 for have defects
    binary_train = BinaryDataset(annRoot="./annotations", imgRoot="./Data", split="Train", transform=transform)
    # All images. For example RB, 0 for no RB and 1 for have RB defect.
    binary_relevance_train = BinaryRelevanceDataset(annRoot="./annotations", imgRoot="./Data", split="Train", transform=transform, defect="RB")

    print(len(train), len(train_defect), len(binary_train), len(binary_relevance_train))
    print(train.class_weights, train_defect.class_weights, binary_train.class_weights, binary_relevance_train.class_weights)

    