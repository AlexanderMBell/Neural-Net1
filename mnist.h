#pragma once
#include <fstream>
#include <vector>
#include <iostream>
#include <cstdint>
#include <string>
using namespace std;

uint32_t readU32(ifstream &file);
void printImg(const vector<unsigned char> &img, uint32_t rows, uint32_t cols, uint32_t k);
vector<unsigned char> loadLabels(const string &file);
vector<unsigned char> loadImages(const string &file, uint32_t &rows, uint32_t &cols);
