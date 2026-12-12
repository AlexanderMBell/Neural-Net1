#include <fstream>
#include <iostream>
#include <cstdint>
#include <vector>
#include <random>
#include "neuron.h"
#include "mnist.h"
#include <cmath>
using namespace std;

int main()
{
    uint32_t rows;
    uint32_t cols;

    // load labels and images
    vector<unsigned char> labels = loadLabels("data/train-labels.idx1-ubyte");
    vector<unsigned char> images = loadImages("data/train-images.idx3-ubyte", rows, cols);

    // Randomized weight initialization + baises
    vector<double> b1(64);
    vector<double> b2(10);
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-0.01, 0.01);
    vector<vector<double>> w1(64, vector<double>(rows * cols));
    vector<vector<double>> w2(10, vector<double>(64));
    for (int r = 0; r < 64; r++)
    {
        for (int c = 0; c < w1[r].size(); c++)
        {
            w1[r][c] = dist(gen);
        }
    }
    for (int r = 0; r < 10; r++)
    {
        for (int c = 0; c < w2[r].size(); c++)
        {
            w2[r][c] = dist(gen);
        }
    }

    int count = 0;
    double totalLoss = 0;
    double avgLoss = 0;

    // --------------------* TRAIN LOOP *--------------------
    for (int epoch = 0; epoch < 3; epoch++)
    {
        // Training through 60k images
        for (int k = 0; k < 60000; k++)
        {
            // ----- FORWARD PASS (Guessing) -----

            // -- Input Vector
            vector<double> imgk(rows * cols);
            for (uint32_t i = 0; i < size(imgk); i++)
            {
                imgk[i] = images[i + (rows * cols * k)] / 255.0;
            }

            vector<double> hiddenF;
            vector<double> probs = forward(imgk, w1, b1, w2, b2, hiddenF);

            // ----- Back Propagation (Learning) -----

            // --Loss (Cross-Entropy)
            double loss = -(std::log(probs[labels[k]]));

            // --Output error
            vector<double> outError(size(probs));
            double expec;
            for (int i = 0; i < size(probs); i++)
            {
                if (i == labels[k])
                {
                    expec = 1;
                }
                else
                {
                    expec = 0;
                }
                outError[i] = probs[i] - expec;
            }

            // --Weight Gradients + Bais Gradients (Copy of outErr)
            vector<vector<double>> gradW2(size(w2), vector<double>(size(w2[0])));
            for (int r = 0; r < size(w2); r++)
            {
                for (int c = 0; c < size(w2[r]); c++)
                {
                    gradW2[r][c] = outError[r] * hiddenF[c];
                }
            }
            vector<double> gradB2 = outError;

            // --Hidden Error
            vector<double> hidError(size(hiddenF));
            double sum;
            for (int r = 0; r < size(hiddenF); r++)
            {
                sum = 0;
                for (int c = 0; c < size(probs); c++)
                {
                    sum = sum + (w2[c][r] * outError[c]);
                }
                hidError[r] = sum;
            }
            // Reverse adjust sigmoid
            for (int i = 0; i < size(hidError); i++)
            {
                hidError[i] = hidError[i] * (hiddenF[i] * (1 - hiddenF[i]));
            }

            // --Weight Gradients for Layer 1 + Bais Gradients
            vector<vector<double>> gradW1(size(w1), vector<double>(size(w1[0])));
            for (int r = 0; r < size(w1); r++)
            {
                for (int c = 0; c < size(w1[r]); c++)
                {
                    gradW1[r][c] = hidError[r] * imgk[c];
                }
            }

            double learnRate = 0.1;

            vector<double> gradB1 = hidError;

            // Adjust weight 2 based on gradients
            for (int r = 0; r < size(w2); r++)
            {
                for (int c = 0; c < size(w2[r]); c++)
                {
                    w2[r][c] = w2[r][c] - (learnRate * gradW2[r][c]);
                }
            }

            // Adjust weight 1 based on gradients
            for (int r = 0; r < size(w1); r++)
            {
                for (int c = 0; c < size(w1[r]); c++)
                {
                    w1[r][c] = w1[r][c] - (learnRate * gradW1[r][c]);
                }
            }

            // Adjust bais 2 based on gradients
            for (int i = 0; i < size(b2); i++)
            {
                b2[i] = b2[i] - (learnRate * gradB2[i]);
            }

            // Adjust bais 1 based on gradients
            for (int i = 0; i < size(b1); i++)
            {
                b1[i] = b1[i] - (learnRate * gradB1[i]);
            }

            count++;
            totalLoss = totalLoss + loss;
            if (count == 1000)
            {
                avgLoss = totalLoss / count;
                totalLoss = 0;
                count = 0;
            }
        }
        std::cout << "Average Loss for Epoch " << epoch << ": " << avgLoss << endl;
    }

    // --------------------* TEST LOOP *--------------------

    vector<unsigned char> tst_labels = loadLabels("data/t10k-labels.idx1-ubyte");
    vector<unsigned char> tst_images = loadImages("data/t10k-images.idx3-ubyte", rows, cols);
    int correct = 0;

    for (int k = 0; k < 10000; k++)
    {
        // Input
        vector<double> imgk(rows * cols);
        for (uint32_t i = 0; i < size(imgk); i++)
        {
            imgk[i] = tst_images[i + (rows * cols * k)] / 255.0;
        }

        // Forward Pass
        vector<double> hiddenF;
        vector<double> probs = forward(imgk, w1, b1, w2, b2, hiddenF);

        // Prediction (argmax)
        int maxIdx = 0;
        double maxP = probs[0];
        for (int i = 0; i < size(probs); i++)
        {
            if (maxP < probs[i])
            {
                maxIdx = i;
                maxP = probs[i];
            }
        }

        if (maxIdx == tst_labels[k])
        {
            correct++;
        }
    }

    std::cout << "Test Accuracy: " << (correct / 10000.0) << endl;
    return 0;
}

// g++ -std=c++17 -Wall -O2 main.cpp mnist.cpp neuron.cpp -o nn; if ($?) { .\nn }