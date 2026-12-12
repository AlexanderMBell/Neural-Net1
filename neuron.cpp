#include <iostream>
#include <vector>
#include <cmath>
using namespace std;

// Function 1: sigmoid (map into 0-1 range)
double sigmoid(double a)
{
    return 1 / (1 + (exp(-a)));
}

// Function 2: softmax (turn into probabilities)
vector<double> softmax(vector<double> a)
{
    double sum = 0;
    vector<double> probs(size(a));
    // sum of exp(activations) for softmax calculation
    for (size_t i = 0; i < size(a); i++)
    {
        sum = sum + exp(a[i]);
    }
    // calculate probabilities (meaningless until training)
    for (size_t j = 0; j < size(a); j++)
    {
        probs[j] = exp(a[j]) / sum;
    }
    return probs;
}

// Function 3: activations*weights for layer of neurons
vector<double> layer(const vector<double> &a, const vector<vector<double>> &w, const vector<double> &b)
{
    vector<double> result;

    // loop to go through all neurons of a layer
    for (int j = 0; j < size(w); j++)
    {
        double sumi = 0;
        // For loop to perform summation for singular neuron
        for (int i = 0; i < size(a); i = i + 1)
        {
            sumi = sumi + (a[i] * w[j][i]);
        }
        // account for bais per neuron
        sumi = sumi + b[j];
        // perform sigmoid function per neuron and append to result
        result.push_back(sumi);
    }
    // return activaion of layers neurons
    return result;
}

vector<double> forward(vector<double> imgk, vector<vector<double>> w1, vector<double> b1, vector<vector<double>> w2, vector<double> b2, vector<double> &hiddenF)
{
    // --Weighted sum + bais (Hidden Layer)
    vector<double> hiddenI = layer(imgk, w1, b1);

    // --Activation
    hiddenF.resize(size(hiddenI));
    for (int i = 0; i < size(hiddenI); i++)
    {
        hiddenF[i] = sigmoid(hiddenI[i]);
    }

    // --Repeat per layer
    vector<double> last = layer(hiddenF, w2, b2);

    // --Softmax into probabilities
    vector<double> probs = softmax(last);

    return probs;
}

/*
int main()
{
    // output
    vector<double> res;

    // inputs
    vector<double> act_start = {0.2, 0.6, 0.8};
    vector<vector<double>> w_start =
        {
            {2, -2, 3},
            {1, 3, -2}};
    vector<double> bais = {5, 3};

    res = layer(act_start, w_start, bais);

    for (int i = 0; i < size(res); i++)
    {
        std::cout << res[i] << endl;
    }

    return 0;
}
*/

// g++ -std=c++17 -Wall -O2 neuron.cpp -o neuron; if ($?) { .\neuron }