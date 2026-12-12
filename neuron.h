// limit to 1 inclusion
#pragma once
#include <vector>
using namespace std;

vector<double> softmax(vector<double> a);
double sigmoid(double a);
vector<double> layer(const vector<double> &a, const vector<vector<double>> &w, const vector<double> &b);
vector<double> forward(vector<double> imgk, vector<vector<double>> w1, vector<double> b1, vector<vector<double>> w2, vector<double> b2, vector<double> &hiddenF);