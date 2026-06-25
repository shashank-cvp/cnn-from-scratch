# CNN Architectures from Scratch

Implementing CNN architectures progressively from scratch in PyTorch — understanding what each architectural innovation actually solved.

No pretrained weights. Trained on CIFAR-10 from scratch.

---

## Architectures Implemented

| Architecture | Year | Innovation | Status |
|---|---|---|---|
| LeNet-5 | 1998 | First practical CNN | ⬜ |
| AlexNet | 2012 | Deep CNNs + ReLU + Dropout | ⬜ |
| VGG-16 | 2014 | Depth with small filters | ⬜ |
| ResNet-34 | 2015 | Residual connections | ⬜ |

---

## Structure

```
cnn-from-scratch/
├── models/
│   ├── lenet.py
│   ├── alexnet.py
│   ├── vgg.py
│   └── resnet.py
├── notebooks/
│   ├── 01_lenet_walkthrough.ipynb
│   ├── 02_alexnet_walkthrough.ipynb
│   ├── 03_vgg_walkthrough.ipynb
│   └── 04_resnet_residual_connections.ipynb
├── data/
│   └── dataset.py             # CIFAR-10 loader
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

---

## Key Concepts Covered

- Convolution, pooling, stride, padding — from scratch
- Why ReLU replaced sigmoid/tanh
- Why deep networks fail without residual connections (vanishing gradients)
- Batch normalization
- The evolution from LeNet → ResNet

---

## Training

Runs on Colab free T4. CIFAR-10 downloads automatically.

```bash
python train.py --model resnet --epochs 20
python evaluate.py --model resnet --checkpoint checkpoints/resnet_best.pth
```

---

## Setup

```bash
git clone https://github.com/shashank-cvp/cnn-from-scratch
cd cnn-from-scratch
pip install -r requirements.txt
```

---

## Requirements

```
torch
torchvision
matplotlib
jupyter
```
