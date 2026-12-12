import os
import sys

import Network

import torch

base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "Testing_Processed_Images.pt")
model_path = os.path.join(base_dir, "Model.pt")

dataset = torch.load(data_path, map_location="cpu")
AlexNet = Network.AlexNet()
AlexNet.load_state_dict(torch.load(model_path, map_location="cpu"))

x, y = dataset

AlexNet.eval()

with torch.no_grad():
    correct = (torch.argmax(AlexNet(x), dim=1) == y).sum()

    percentage = correct / y.shape[0]
    print(percentage)

input("Press Enter to exit...")