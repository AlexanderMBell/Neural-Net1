#include <fstream>
#include <iostream>
#include <cstdint>
#include <vector>
#include <random>
#include "neuron.h"
#include "mnist.h"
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

    // Hidden Layer
    vector<double> img0(rows * cols);
    for (uint32_t i = 0; i < size(img0); i++)
    {
        img0[i] = images[i] / 255.0;
    }
    vector<double> hiddenI = layer(img0, w1, b1);
    vector<double> hiddenF(size(hiddenI));
    for (int i = 0; i < size(hiddenI); i++)
    {
        hiddenF[i] = sigmoid(hiddenI[i]);
    }

    // Last Layer
    vector<double> last = layer(hiddenF, w2, b2);
    vector<double> probs = softmax(last);

    // argmax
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

    // print img + solution
    uint32_t k = 59999;
    printImg(images, rows, cols, k);
    std::cout << (int)labels[k] << endl;

    // print selection:
    std::cout << maxIdx << endl;

    return 0;
}

// g++ -std=c++17 -Wall -O2 main.cpp mnist.cpp neuron.cpp -o nn; if ($?) { .\nn }