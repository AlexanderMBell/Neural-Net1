#include <fstream>
#include <iostream>
#include <cstdint>
#include <vector>
#include <random>
#include "neuron.h"
#include "mnist.h"
#include <cmath>
using namespace std;

int main()
{
    uint32_t rows;
    uint32_t cols;

    // load labels and images
    vector<unsigned char> labels = loadLabels("data/train-labels.idx1-ubyte");
    vector<unsigned char> images = loadImages("data/train-images.idx3-ubyte", rows, cols);

    // Randomized weight initialization + baises
    vector<double> b1(64);
    vector<double> b2(10);
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-0.01, 0.01);
    vector<vector<double>> w1(64, vector<double>(rows * cols));
    vector<vector<double>> w2(10, vector<double>(64));
    for (int r = 0; r < 64; r++)
    {
        for (int c = 0; c < w1[r].size(); c++)
        {
            w1[r][c] = dist(gen);
        }
    }
    for (int r = 0; r < 10; r++)
    {
        for (int c = 0; c < w2[r].size(); c++)
        {
            w2[r][c] = dist(gen);
        }
    }

    // ----- FORWARD PASS (Guessing) -----

    // -- Input Vector
    vector<double> img0(rows * cols);
    for (uint32_t i = 0; i < size(img0); i++)
    {
        img0[i] = images[i] / 255.0;
    }

    // --Weighted sum + bais (Hidden Layer)
    vector<double> hiddenI = layer(img0, w1, b1);

    // --Activation
    vector<double> hiddenF(size(hiddenI));
    for (int i = 0; i < size(hiddenI); i++)
    {
        hiddenF[i] = sigmoid(hiddenI[i]);
    }

    // --Repeat per layer (Output Logits)
    vector<double> last = layer(hiddenF, w2, b2);

    // --Softmax
    vector<double> probs = softmax(last);

    // --Prediction (argmax)
    int maxIdx = 0;
    double maxP = probs[0];
    for (int i = 0; i < size(probs); i++)
    {
        if (maxP < probs[i])
        {
            maxIdx = i;
            maxP = probs[i];
        }
    }

    // ----- Back Propagation (Learning) -----

    // --Loss (Cross-Entropy)
    double loss = -(std::log(probs[labels[0]]));

    // --Output error
    vector<double> outError(size(probs));
    double expec;
    for (int i = 0; i < size(probs); i++)
    {
        if (i == labels[0])
        {
            expec = 1;
        }
        else
        {
            expec = 0;
        }
        outError[i] = probs[i] - expec;
    }

    // --Weight Gradients + Bais Gradients (Copy of outErr)
    vector<vector<double>> gradW2(size(w2), vector<double>(size(w2[0])));
    for (int r = 0; r < size(w2); r++)
    {
        for (int c = 0; c < size(w2[r]); c++)
        {
            gradW2[r][c] = outError[r] * hiddenF[c];
        }
    }
    vector<double> gradB2 = outError;

    // --Hidden Error
    vector<double> hidError(size(hiddenI));
    double sum;
    for (int r = 0; r < size(hiddenI); r++)
    {
        sum = 0;
        for (int c = 0; c < size(last); c++)
        {
            sum = sum + (w2[c][r] * outError[c]);
        }
        hidError[r] = sum;
    }
    // Reverse adjust sigmoid
    for (int i = 0; i < size(hidError); i++)
    {
        hidError[i] = hidError[i] * (hiddenF[i] * (1 - hiddenF[i]));
    }

    // --Weight Gradients for Layer 1 + Bais Gradients
    vector<vector<double>> gradW1(size(w1), vector<double>(size(w1[0])));
    for (int r = 0; r < size(w1); r++)
    {
        for (int c = 0; c < size(w1[r]); c++)
        {
            gradW1[r][c] = hidError[r] * img0[c];
        }
    }
    vector<double> gradB1 = hidError;

    // print img + solution
    uint32_t k = 0;
    printImg(images, rows, cols, k);
    std::cout << (int)labels[k] << endl;
    // print selection:
    std::cout << maxIdx << endl;

    return 0;
}

// g++ -std=c++17 -Wall -O2 main.cpp mnist.cpp neuron.cpp -o nn; if ($?) { .\nn }