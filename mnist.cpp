#include <fstream>
#include <iostream>
#include <cstdint>
#include <vector>
#include <random>
#include "neuron.h"
using namespace std;

// function to read 32 bits
uint32_t readU32(ifstream &file)
{
    // read first 4 bytes (header)
    unsigned char buf[4];
    file.read(reinterpret_cast<char *>(buf), 4);
    // create 32 bit header with critical file information (Cast each value to unsigned 32int)
    return (((uint32_t)buf[0] << 24 | (uint32_t)buf[1] << 16 | (uint32_t)buf[2] << 8 | (uint32_t)buf[3]));
}

// function to print image k (28x28 pixels)
void printImg(const vector<unsigned char> &img, uint32_t rows, uint32_t cols, uint32_t k)
{
    uint32_t start = k * rows * cols;
    for (uint32_t r = 0; r < rows; r++)
    {
        for (uint32_t c = 0; c < cols; c++)
        {
            if ((img[r * cols + c + start]) > 128)
            {
                std::cout << "#";
            }
            else
            {
                std::cout << ".";
            }
        }
        std::cout << endl;
    }
}

int main()
{
    // open data file
    std::ifstream file("data/train-images.idx3-ubyte", std::ios::binary);
    // label file
    std::ifstream labelFile("data/train-labels.idx1-ubyte", std::ios::binary);

    // check file 1 open
    if (!file)
    {
        std::cout << "Could not open image file" << endl;
        return 1;
    }

    // check file 2 open
    if (!labelFile)
    {
        std::cout << "Could not open label file" << endl;
        return 1;
    }

    // pull first 16 bytes for file 1 info
    uint32_t magic = readU32(file);
    uint32_t images = readU32(file);
    uint32_t rows = readU32(file);
    uint32_t cols = readU32(file);

    // pull first 8 bytes for file 2 info
    uint32_t magic2 = readU32(labelFile);
    uint32_t images2 = readU32(labelFile);

    // 9th byte of label file onward are single byte solutions
    uint32_t k = 59999;
    vector<unsigned char> label(images2);
    labelFile.read(reinterpret_cast<char *>(label.data()), label.size());

    // read the next rows*columns bytes to represnt each pixels data of img
    vector<unsigned char> img(rows * cols * images);
    file.read(reinterpret_cast<char *>(img.data()), img.size());

    // print img
    printImg(img, rows, cols, k);

    // solution to printed img
    std::cout << (int)label[k] << endl;

    // Generate random weights for training, cant be sym.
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

    return 0;
}

// g++ -std=c++17 -Wall -O2 mnist.cpp -o mnist; if ($?) { .\mnist }

// Both Files
// g++ -std=c++17 -Wall -O2 mnist.cpp neuron.cpp -o mnist; if ($?) { .\mnist }