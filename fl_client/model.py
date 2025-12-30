import torch
import torch.nn as nn
import torch.nn.functional as F


class FL_CNN(nn.Module):
    """
    CNN semplice per classificazione di immagini (es. CIFAR-10). su Federated Learning.
    Formula: 
    Output_Dim = ((Input_Dim + 2*Padding - KernelSize) / Stride) + 1 

    Architettura:
    - Conv Layer 1: (3,32,32) -> (32,32,32), ReLU, MaxPool (16,16)
    - Conv Layer 2: (32,16,16) -> (64,16,16), ReLU, MaxPool (8,8)
    - Conv Layer 3: (64,8,8) -> (128,8,8), ReLU, MaxPool (4,4)
    - Fully Connected Layer 1: (128*4*4) -> 256, ReLU
    - Fully Connected Layer 2: 256 -> num_classes   
    
    """

    def __init__(self, num_classes: int = 10):
        super(FL_CNN,self).__init__()

        # --- Convolutional layers ---
        # Input: (3, 32, 32) -> (32+(2*1)-3)+1=32 ->Output: (32, 32, 32)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        
        # Pooling (32-2/2)+1=15+1=16)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Input: (32, 16, 16) -> Output: (64, 16, 16)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        #pooling (16-2/2)+1=7+1=8)

        # Input: (64, 8, 8) -> Output: (128, 8, 8)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        #pooling (8-2/2)+1=3+1=4)

        # --- Dense Layers -----
        # Input: (128*4*4) flatten -> Output: 256 neurons 
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        # Input: 256 neurons -> Output: num_classes (10)
        self.fc2 = nn.Linear(256, num_classes)


    def forward(self, x):
        # Layer 1: Conv (32x32) -> Relu -> Pool (16x16)
        x = self.pool(F.relu(self.conv1(x)))
        # Layer 2: Conv (16x16) -> Relu -> Pool (8x8)
        x = self.pool(F.relu(self.conv2(x)))
        # Layer 3: Conv (8x8) -> Relu -> Pool (4x4)
        x = self.pool(F.relu(self.conv3(x)))

        # Flatten: (Batch, 128, 4, 4) -> (Batch, 2048)
        x = torch.flatten(x, 1)

        # Fully Connected Layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x



def get_model(num_classes: int = 10) -> nn.Module:
    """
    Factory function per creare il modello.
    Utile per mantenere il codice pulito in client.py
    """
    return FL_CNN(num_classes=num_classes)
