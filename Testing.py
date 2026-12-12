import os
import sys

import Network

import torch

base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "Testing_Processed_Images.pt")
model_path = os.path.join(base_dir, "Model.pt")

dataset = torch.load(data_path, map_location="cpu")
AlexNet = Network.AlexNet()
AlexNet.load_state_dict(torch.load(model_path, map_location="cpu"))

x, y = dataset

AlexNet.eval()

with torch.no_grad():
    correct = 0
    for i in range(0, x.shape[0], 500):
        out = AlexNet(x[i:i + 500])
        correct += (torch.argmax(out, dim=1) == y[i:i + 500]).sum().item()

print(f"Accuracy: {correct / y.shape[0]:.2%}")

input("Press Enter to exit...")