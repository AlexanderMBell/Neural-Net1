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

// function to print 28x28 pixel image
void printImg(const vector<unsigned char> &img, uint32_t rows, uint32_t cols)
{
    for (uint32_t r = 0; r < rows; r++)
    {
        for (uint32_t c = 0; c < cols; c++)
        {
            if ((img[r * cols + c]) > 128)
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
    uint8_t label;
    labelFile.read(reinterpret_cast<char *>(&label), 1);

    // read the next rows*columns bytes to represnt each pixels data of img
    vector<unsigned char> img(rows * cols);
    file.read(reinterpret_cast<char *>(img.data()), rows * cols);

    // print img
    printImg(img, rows, cols);

    // solution to printed img
    std::cout << (int)label << endl;

    return 0;
}

// g++ -std=c++17 -Wall -O2 mnist.cpp -o mnist; if ($?) { .\mnist }