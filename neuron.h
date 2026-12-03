// limit to 1 inclusion
#pragma once
#include <vector>
using namespace std;

vector<double> softmax(vector<double> a);
double sigmoid(double a);
vector<double> layer(const vector<double> &a, const vector<vector<double>> &w, const vector<double> &b);