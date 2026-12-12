# Neural Network from Scratch in C++

Handwritten digit recognition (MNIST) using a neural network I wrote from scratch in C++17. No machine learning libraries: the data loading, forward pass, backpropagation and training loop are all my own code.

**Test accuracy: 96.6%** on 10,000 images the network never saw during training.

## Skills Demonstrated

- C++17: vectors, references, header/source file organization, binary file I/O
- Neural network fundamentals: forward pass, cross-entropy loss, backpropagation, gradient descent
- Model evaluation: separate train and test sets, tracking loss across epochs
- Reading a raw binary format (MNIST idx files with big-endian headers)

## How It Works

The network has three layers:

- **Input:** 784 values (one per pixel of a 28x28 image)
- **Hidden:** 64 neurons with sigmoid activation
- **Output:** 10 neurons (digits 0 to 9) with softmax, giving a probability for each digit

For each of the 60,000 training images, the program:

1. Runs the image through the network to get 10 probabilities
2. Measures the error with cross-entropy loss
3. Uses backpropagation to compute how much each weight contributed to the error
4. Adjusts every weight slightly to reduce the error (learning rate 0.1)

This repeats for 3 passes over the data (epochs). The trained network is then scored on the separate 10,000-image test set.

## Results

| Epoch | Avg Training Loss |
|-------|-------------------|
| 1     | 0.136             |
| 2     | 0.122             |
| 3     | 0.078             |

Final test accuracy: **96.6%**

## Files

- `main.cpp`: weight setup, training loop, test evaluation
- `neuron.cpp`, `neuron.h`: layer math, sigmoid, softmax, forward pass
- `mnist.cpp`, `mnist.h`: reads the MNIST data files

## Build and Run

Place the four MNIST files in a `data/` folder:
`train-images.idx3-ubyte`, `train-labels.idx1-ubyte`, `t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`

```
g++ -std=c++17 -Wall -O2 main.cpp mnist.cpp neuron.cpp -o nn
./nn
```

## Future Work

- Shuffle training data each epoch
- Try ReLU activation and a larger hidden layer
- Quantize the model to 8-bit integers and run inference on my systolic array hardware design
