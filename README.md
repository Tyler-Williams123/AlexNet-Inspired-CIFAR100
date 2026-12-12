# AlexNet-Inspired CIFAR-100 Classifier

An image classifier inspired by AlexNet, built with PyTorch and trained on the CIFAR-100 dataset (100 classes of 32x32 color images).

Paper: [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)

## Download

[**Download Testing.zip**](https://github.com/Tyler-Williams123/AlexNet-Inspired-CIFAR100/releases/latest/download/Testing.zip) (64-bit Windows). No Python needed.

1. Extract the **whole** zip. The exe needs the files in the folder next to it.
2. Run the exe inside.
3. It tests the trained model on the 10,000 CIFAR-100 test images and prints the accuracy. This can take a little while.
4. Press Enter to close the window.

## Results

| Measure | Accuracy |
| --- | --- |
| Testing (best) | 42.10% |
| Testing (current) | 38.97% |
| Training | 40.88% |

## Network

Four convolutional layers followed by two fully connected layers. Like AlexNet, it uses ReLU activations, max pooling, local response normalization and dropout.

| Layer | Details |
| --- | --- |
| `conv1` | 3 to 64 channels, 3x3, then ReLU, local response normalization and 2x2 max pool |
| `conv2` | 64 to 128 channels, 3x3, then ReLU, local response normalization and 2x2 max pool |
| `conv3` | 128 to 100 channels, 3x3, then ReLU and 2x2 max pool |
| `conv4` | 100 to 100 channels, 3x3, then ReLU |
| `linear5` | 100 to 100, then ReLU and dropout (0.5) |
| `linear6` | 100 to 100 (class scores) |

## Training Settings

- Optimizer: stochastic gradient descent
- Loss: cross entropy
- Dataset: CIFAR-100
- Initial learning rate: 0.1
- Learning rate decay: multiplied by 0.75 every 500 batches, down to a minimum of 0.0001
- Batch size: 128
- Momentum: 0.5
- Weight decay: 0.0005

## Running from Source

Datasets and libraries are not included in the repository, to keep it small.

### Requirements

- Python 3
- PyTorch
- torchvision
- A CUDA GPU (only for training; `Training.py` is set to use one)

```bash
git clone https://github.com/Tyler-Williams123/AlexNet-Inspired-CIFAR100.git
cd AlexNet-Inspired-CIFAR100
pip install torch torchvision
```

### Prepare the Data

```bash
python Preprocessing_Training.py
python Preprocessing_Testing.py
```

These download CIFAR-100 into `data/` and create `Processed_Images.pt` and `Testing_Processed_Images.pt`. Move both of those files into the `data/` folder, since that is where the other scripts look for them.

### Test the Model

```bash
python Testing.py
```

This loads the included `Model.pt` and prints the accuracy on the test set.

### Train the Model

```bash
python Training.py
```

If `Model.pt` exists, training continues from it. The weights are saved to `Model.pt` when training finishes, or when you stop it with `Ctrl+C`. **This overwrites the included model**, so back it up first if you want to keep it.

`TrainingDataAccuracy.py` measures accuracy on the training set.

## Project Structure

| File | Description |
| --- | --- |
| `Network.py` | Network definition |
| `Training.py` | Training loop |
| `Testing.py` | Measures accuracy on the test set |
| `TrainingDataAccuracy.py` | Measures accuracy on the training set |
| `Preprocessing_Training.py` | Prepares the training data |
| `Preprocessing_Testing.py` | Prepares the test data |
| `Model.pt` | Trained model weights |

## Status

This is a work in progress. My current target is 70% test accuracy.
