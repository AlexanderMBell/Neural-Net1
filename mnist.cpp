#include <fstream>
#include <iostream>
#include <cstdint>
#include <vector>
using namespace std;

// function to read header from data file
uint32_t readU32(ifstream &file)
{
    // read first 4 bytes (header)
    unsigned char buf[4];
    file.read(reinterpret_cast<char *>(buf), 4);
    // create 32 bit header with critical file information (Cast each value to unsigned 32int)
    return (((uint32_t)buf[0] << 24 | (uint32_t)buf[1] << 16 | (uint32_t)buf[2] << 8 | (uint32_t)buf[3]));
}

int main()
{
    // open data file
    std::ifstream file("data/train-images.idx3-ubyte", std::ios::binary);

    // verify file open or fail
    if (!file)
    {
        std::cout << "File error";
        return 1;
    }
    std::cout << "File opened!" << endl;

    uint32_t magic = readU32(file);
    uint32_t images = readU32(file);
    uint32_t rows = readU32(file);
    uint32_t cols = readU32(file);

    vector<unsigned char> img(rows * cols);
    file.read(reinterpret_cast<char *>(img.data()), rows * cols);

    for (int r = 0; r < 28; r++)
    {
        for (int c = 0; c < 28; c++)
            if ((img[r * cols + c]) > 128)
            {
                std::cout << "#";
            }
            else
            {
                std::cout << ".";
            }
        std::cout << endl;
    }

    return 0;
}

// g++ -std=c++17 -Wall -O2 mnist.cpp -o mnist; if ($?) { .\mnist }