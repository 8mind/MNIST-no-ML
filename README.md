# 96.91% on MNIST with 1-nearest neighbour

How well can you recognise handwritten digits by comparing their pixels directly? On the standard MNIST test set, assigning each image the label of its closest training image gets **9,691 out of 10,000 predictions correct (96.91%)**.

Inference on all 10,000 test images takes about 30 seconds on an NVIDIA T4 GPU.

[Watch the MNIST demo on YouTube](https://www.youtube.com/watch?v=Tb4-YTIX1O0)

## How it works

1. Treat each 28 × 28 grayscale image as a vector of 784 pixel values.
2. For each test image, compute its Euclidean distance to all 60,000 training images.
3. Predict the digit using the label of the closest training image.

This is **1-nearest neighbour**, a supervised classification method that fits no parameters. The trade-off is that every prediction scans the full training set.

## Run it

Open the [notebook](simple_MNIST.ipynb) to see the experiment and its saved output, or run the Python script:

```bash
python -m pip install torch torchvision matplotlib
python simple_mnist.py
```

The script downloads MNIST on the first run and uses a CUDA GPU when available. Otherwise it runs on the CPU.
