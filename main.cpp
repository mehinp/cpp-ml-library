#include <bits/stdc++.h>
#include "load_data.h"
#include "./neural-net/nn.h"
using namespace std;


int main(){

    MNISTImages train_images = read_mnist_images("./mnist-data/train-images.idx3-ubyte");
    vector<uint8_t> train_labels = read_mnist_labels("./mnist-data/train-labels.idx1-ubyte");

    MNISTImages test_images = read_mnist_images("./mnist-data/t10k-images.idx3-ubyte");
    vector<uint8_t> test_labels = read_mnist_labels("./mnist-data/t10k-labels.idx1-ubyte");
    

    Matrix Y_train = digit_one_hot_encoding(train_labels, 10);
    Matrix Y_test = digit_one_hot_encoding(test_labels, 10);


    Matrix X_train = fill_matrix(train_images.images);
    Matrix X_test = fill_matrix(test_images.images);
    X_train = normalize(X_train, 255.0);
    X_test = normalize(X_test, 255.0);


    vector<int> neurons = {128, 10};
    vector<string> activations = {"relu", "softmax"};
    NeuralNet nn(2, neurons, activations, X_train);

    if (filesystem::exists("mnist.nn")) {
        nn.load("mnist.nn");
        cout << "Loaded pretrained model" << '\n';
    } else {
        nn.train_neural_net(X_train, Y_train, 200, 0.1, 3);
        nn.save("mnist.nn");
    }
    
    nn.test_neural_net(X_test, Y_test);
    nn.test_range_digits(X_test, 600, 610);
}
