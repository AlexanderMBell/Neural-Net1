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
    // open files
    std::ifstream file("data/train-images.idx3-ubyte", std::ios::binary);
    std::ifstream labelFile("data/train-labels.idx1-ubyte", std::ios::binary);

    // open checks
    if (!file)
    {
        std::cout << "Could not open image file" << endl;
        return 1;
    }
    if (!labelFile)
    {
        std::cout << "Could not open label file" << endl;
        return 1;
    }

    // pull information from both files
    uint32_t magic = readU32(file);
    uint32_t images = readU32(file);
    uint32_t rows = readU32(file);
    uint32_t cols = readU32(file);
    uint32_t magic2 = readU32(labelFile);
    uint32_t images2 = readU32(labelFile);

    // Vector of all solutions
    uint32_t k = 59999;
    vector<unsigned char> label(images2);
    labelFile.read(reinterpret_cast<char *>(label.data()), label.size());

    // Vector of all images
    vector<unsigned char> img(rows * cols * images);
    file.read(reinterpret_cast<char *>(img.data()), img.size());

    // print img + solution
    printImg(img, rows, cols, k);
    std::cout << (int)label[k] << endl;

    // Randomized weight initialization
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-0.01, 0.01);
    // Generate random weights for initializastion:
    vector<vector<double>> w(10, vector<double>(rows * cols));
    for (int r = 0; r < 10; r++)
    {
        for (int c = 0; c < w[r].size(); c++)
        {
            w[r][c] = dist(gen);
        }
    }
    // baises
    vector<double> b(10);

    // vector that holds image 0 of img
    vector<double> img0(rows * cols);
    for (uint32_t i = 0; i < size(img0); i++)
    {
        img0[i] = img[i] / 255.0;
    }

    //
    vector<double> scores = layer(img0, w, b);

    std::cout << scores[0];

    return 0;
}

// g++ -std=c++17 -Wall -O2 mnist.cpp -o mnist; if ($?) { .\mnist }

// Both Files
// g++ -std=c++17 -Wall -O2 mnist.cpp neuron.cpp -o mnist; if ($?) { .\mnist }