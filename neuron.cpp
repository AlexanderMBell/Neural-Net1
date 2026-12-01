#include <iostream>
#include <vector>
#include <cmath>
using namespace std;

// function for sigmoid
double sigmoid(double a)
{
    return 1 / (1 + (exp(-a)));
}

int main()
{

    vector<double> act_start = {0.2, 0.6, 0.8};
    vector<vector<double>> w_start =
        {
            {2, -2, 3},
            {1, 3, -2}};
    vector<double> neur_sum = {0, 0};
    vector<double> bais = {5, 3};

    int neurons = 2;
    double sig_res = 0;

    for (int j = 0; j < neurons; j++)
    {
        double sumi = 0;
        // For loop to perform summation for neuron
        for (int i = 0; i < size(act_start); i = i + 1)
        {
            sumi = act_start[i] * w_start[j][i];
            neur_sum[j] = neur_sum[j] + sumi;
        }
        // account for bais
        neur_sum[j] = neur_sum[j] + bais[j];
        // perform sigmoid function
        std::cout << sigmoid(neur_sum[j]) << endl;
    }
    return 0;
}

// g++ -std=c++17 -Wall -O2 neuron.cpp -o neuron; if ($?) { .\neuron }