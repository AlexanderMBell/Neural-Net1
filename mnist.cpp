#include <vector>
#include <fstream>
#include <cstdint>
#include <iostream>
using namespace std;

// Function 1: Read 32 bits
uint32_t readU32(ifstream &file)
{
    // read 4 bytes
    unsigned char buf[4];
    file.read(reinterpret_cast<char *>(buf), 4);
    // return file information
    return (((uint32_t)buf[0] << 24 | (uint32_t)buf[1] << 16 | (uint32_t)buf[2] << 8 | (uint32_t)buf[3]));
}

// Function 2: Print Image K
void printImg(const vector<unsigned char> &img, uint32_t rows, uint32_t cols, uint32_t k)
{
    // Buffer to skip previous images
    uint32_t start = k * rows * cols;
    // Nested for loop: cycle through rows and columns
    for (uint32_t r = 0; r < rows; r++)
    {
        for (uint32_t c = 0; c < cols; c++)
        {
            // if more than 50% activation, light pixel.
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

// Function 3: generate labels vector
vector<unsigned char> loadLabels(const string &file)
{
    std::ifstream labelFile(file, std::ios::binary);
    uint32_t magic = readU32(labelFile);
    uint32_t count = readU32(labelFile);
    vector<unsigned char> sols(count);
    labelFile.read(reinterpret_cast<char *>(sols.data()), sols.size());
    return sols;
}

// Function 4: generate images vector
vector<unsigned char> loadImages(const string &file, uint32_t &rows, uint32_t &cols)
{
    std::ifstream imageFile(file, std::ios::binary);
    uint32_t magic = readU32(imageFile);
    uint32_t count = readU32(imageFile);
    rows = readU32(imageFile);
    cols = readU32(imageFile);
    vector<unsigned char> imgs(rows * cols * count);
    imageFile.read(reinterpret_cast<char *>(imgs.data()), imgs.size());
    return imgs;
}
