#pragma once
#include <bits/stdc++.h>
#include "../matrix-func/matrix.h"


class NeuralNet{
    private:
        int num_layers;
        std::map<int, std::pair<int, std::string>> details;
        std::map<int, Matrix> weights;
        std::map<int, std::vector<double>> biases;
        std::map<int, Matrix> preds;
        std::map<int, Matrix> inputs;
    
    public:
        NeuralNet(int num_layers, std::vector<int> &neurons, std::vector<std::string> &activations, Matrix &X);
        
        int get_num_layers() const;
        void print_nn_info() const;
        Matrix get_weights(int index) const;
        int get_num_neurons(int index) const;
        void set_weights(int index, Matrix &new_weights);
        std::string get_activation(int index) const;
        std::vector<double> get_biases(int index) const;
        void set_biases(int index, std::vector<double> &new_biases);
        void set_pred(int index, const Matrix &P);
        Matrix get_pred(int index) const;
        void set_input(int index, const Matrix &I);
        Matrix get_input(int index) const;
        Matrix forward_nn(const Matrix &X);
        void backward_nn(const Matrix &Y, double alpha=0.01);
        void train_neural_net(const Matrix &X_train, const Matrix &Y_train, int batch_size=200, double alpha=0.01, int num_epochs=5);
        void test_neural_net(const Matrix &X_test, const Matrix &Y_test);
        void test_single_digit(const Matrix &X_test);
        void test_range_digits(const Matrix &X_test, int start_idx, int end_idx);
        void save_matrix(std::ofstream &out, const Matrix &M);
        Matrix load_matrix(std::ifstream &in);
        void save(const std::string &path);
        void load(const std::string &path);
};