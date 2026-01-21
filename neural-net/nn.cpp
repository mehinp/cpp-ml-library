#include <bits/stdc++.h>
#include "../matrix-func/matrix.h"
#include "nn.h"
#include "../gradients/grads.h"
#include "../load_data.h"
using namespace std;

NeuralNet::NeuralNet(int num_layers, vector<int> &neurons, vector<string> &activations, Matrix &X) {
    if (num_layers != (int)neurons.size() || num_layers != (int)activations.size()) {
        throw runtime_error("Invalid neural network configuration");
    }
    this->num_layers = num_layers;
    for (int i = 0; i < num_layers; i++) {
        if (i < num_layers - 1 && activations[i] == "softmax") {
            throw runtime_error("Avoid using softmax in hidden layers");
        }
        if (!(activations[i] == "relu" || activations[i] == "lin" || activations[i] == "softmax" || activations[i] == "sig")) {
            throw runtime_error(string("Invalid activation function: \"") + activations[i] + string("\""));
        }
        this->details[i] = {neurons[i], activations[i]};
        Matrix A;
        A.rows = neurons[i];
        i == 0 ? A.cols = X.cols : A.cols = neurons[i-1];
        A = fill_rand_data(A);
        this->weights[i] = A;
        this->biases[i] = vector<double>(neurons[i], 0.0);
    }
}

int NeuralNet::get_num_layers() const {
    return this->num_layers;
}

void NeuralNet::print_nn_info() const {
    cout << "Total layers: " <<get_num_layers() << "\n\n";
    for (int i = 0; i < num_layers; i++){
        cout << "Layer " << i + 1 << ": " << details.at(i).first << "neurons" << ", " << "activation " << details.at(i).second;
    }
}

Matrix NeuralNet::get_weights(int index) const {
    return this->weights.at(index);
}

int NeuralNet::get_num_neurons(int index) const {
    return this->details.at(index).first;
}

void NeuralNet::set_weights(int index, Matrix &new_weights){
    this->weights[index] = new_weights;
}

string NeuralNet::get_activation(int index) const {
    return this->details.at(index).second;
}

vector<double> NeuralNet::get_biases(int index) const {
    return this->biases.at(index);
}

void NeuralNet::set_biases(int index, vector<double> &new_biases) {
    this->biases[index] = new_biases;
}

void NeuralNet::set_pred(int index, const Matrix &P) {
    this->preds[index] = P;
}

Matrix NeuralNet::get_pred(int index) const {
    return this->preds.at(index);
}

void NeuralNet::set_input(int index, const Matrix &I) {
    this->inputs[index] = I;
}

Matrix NeuralNet::get_input(int index) const {
    return this->inputs.at(index);
}

Matrix NeuralNet::forward_nn(const Matrix &X){
    int m = get_num_layers();
    Matrix prev = X;

    for (int i = 0; i < m; i++){
        Matrix weights = get_weights(i);
        vector<double> bias = get_biases(i);
        string activation = get_activation(i);
        Matrix pred;
        if (i == 0){
            set_input(i, X);
        } else {
            set_input(i, prev);
        }
        if (activation == "lin"){
            pred = make_lin_pred(weights, prev, bias);
        } else if (activation == "sig"){
            pred = make_sig_pred(weights, prev, bias);
        } else if (activation == "relu"){
            pred = make_relu_pred(weights, prev, bias);
        } else if (activation == "softmax"){
            pred = make_softmax_pred(weights, prev, bias);
        }
        set_pred(i, pred); 
        prev = pred;
    }
    return prev;
}

void NeuralNet::backward_nn(const Matrix &Y, double alpha){
    int m = get_num_layers();
    Matrix W_next; 
    Matrix A; 
    Matrix A_prev;  
    Matrix dZ_next;
    Matrix dZ;
    pair<Matrix, vector<double>> grads;
    vector<double> b; 

    for (int i = m-1; i >= 0; i--){
        A = get_pred(i);
        A_prev = get_input(i);

        if (i == m-1){
            dZ = mat_subtract(A, Y);
            grads = compute_gradient(dZ, A_prev);

            dZ_next = dZ;
        } else {
            W_next = get_weights(i+1);
            dZ = mat_mul(dZ_next, W_next);

            if (get_activation(i) == "sig"){
                A = get_pred(i);
                for (int j = 0; j < (int)A.len(); j++){
                    dZ.data[j] *= (A.data[j] * (1 - A.data[j]));
                }
            } else if (get_activation(i) == "relu"){
                A = get_pred(i);
                for (int j = 0; j < (int)A.len(); j++){
                    if (A.data[j] <= 0){
                        dZ.data[j] = 0;
                    }
                }
            }

            grads = compute_gradient(dZ, A_prev);
            dZ_next = dZ;
        }

        Matrix W = get_weights(i);
        vector<double> b = get_biases(i);

        Matrix new_weights = mat_subtract(W, mul_scalar(grads.first, alpha));
        vector<double> new_biases = vec_subtract(b, vec_mul(grads.second, alpha));

        set_weights(i, new_weights);
        set_biases(i, new_biases);
    }
}

void NeuralNet::train_neural_net(const Matrix &X_train, const Matrix &Y_train, int batch_size, double alpha, int num_epochs){
    int num_layers = get_num_layers();
    int training_rows = X_train.rows;
    string ll_activation = get_activation(num_layers - 1);

    Matrix X_batch, Y_batch;
    X_batch.rows = batch_size;
    Y_batch.rows = batch_size;
    X_batch.cols = X_train.cols;
    Y_batch.cols = Y_train.cols;


    for (int i = 0; i < num_epochs; i++){
        double total_cost = 0.0;
        cout << '\n';
        for (int j = 0; j < (training_rows / batch_size); j++){
            int start = j * batch_size;

            X_batch.data.assign(X_train.data.begin() + start * X_train.cols, X_train.data.begin() + (start + batch_size) * X_train.cols);
            Y_batch.data.assign(Y_train.data.begin() + start * Y_train.cols, Y_train.data.begin() + (start + batch_size) * Y_train.cols);
            Matrix pred = forward_nn(X_batch);

            cout << "Avg cost at epoch " << i+1 << ", batch " << j+1 << "/" << training_rows/batch_size << ": ";
            if (ll_activation == "lin" || ll_activation == "relu"){
                total_cost += mse_cost(pred, Y_batch);
                cout << total_cost / (j+1); 
            } else if (ll_activation == "sig"){
                total_cost += bce_cost(pred, Y_batch);
                cout << total_cost / (j+1);
            } else if (ll_activation == "softmax"){
                total_cost += ce_cost(pred, Y_batch);
                cout << total_cost / (j+1);
            }
            cout << '\r';
            cout.flush();
            backward_nn(Y_batch, alpha);
        }
    }

    cout << "\n\n";
}


void NeuralNet::test_neural_net(const Matrix &X_test, const Matrix &Y_test){
    Matrix pred = forward_nn(X_test);
    int m = Y_test.rows;
    int n = Y_test.cols;

    int correct = 0;
    double total_correct_confidence = 0.0;
    double total_incorrect_confidence = 0.0;

    map<int, double> incorrect_freq;
    map<int, double> appearance_freq;

    for (int i = 0; i < m; i++){
        int mx_pred_idx = 0;
        double mx_pred = 0.0;
        int mx_actual_idx = 0;
        for (int j = 0; j < n; j++){
            if (pred.data[i * n + j] > mx_pred){
                mx_pred_idx = j;
                mx_pred = pred.data[i * n + j];
            }
            if (Y_test.data[i * n + j] >= 0.99){
                mx_actual_idx = j;
            }
        }
        appearance_freq[mx_actual_idx]++;
        if (mx_pred_idx == mx_actual_idx){      
            correct++;
            total_correct_confidence += mx_pred;
        } else {
            incorrect_freq[mx_pred_idx]++;
            total_incorrect_confidence += mx_pred;
        }
    }

    cout << "Test results: " << correct << " / " << m << "\n\n";
    cout << "Average correct confidence:  " << total_correct_confidence / correct << '\n';
    cout << "Average incorrect confidence: " << total_incorrect_confidence / (m - correct) << "\n\n"; 

    for (int i = 0; i < (int)incorrect_freq.size(); i++){
        cout << i << " error pct: " << incorrect_freq[i] << "/" << appearance_freq[i];

        cout << " (" << (incorrect_freq[i] / appearance_freq[i]) * 100 << "%)" << '\n';
    }

    cout << '\n';
}

void NeuralNet::test_single_digit(const Matrix &X_test){
    Matrix pred = forward_nn(X_test);

    cout << "Prediction distribution: " << '\n';
    print_mat(pred);
}

void NeuralNet::test_range_digits(const Matrix &X_test, int start_idx, int end_idx){
    int m = X_test.rows;
    int n = X_test.cols;


    if (start_idx < 0 || end_idx >= m){
        throw runtime_error("Invalid chocie of indices");
    }

    Matrix X_test_single;
    X_test_single.rows = 1;
    X_test_single.cols = X_test.cols;
    X_test_single.data.resize(X_test.len());

    for (int i = start_idx; i <= end_idx; i++){
        for (int j = 0; j < n; j++){
            X_test_single.data[j] = X_test.data[i * n + j];
        }
        vector<uint8_t> img = read_mnist_images("./mnist-data/t10k-images.idx3-ubyte").images[i];
        string img_path = "./images/" + to_string(i) + ".pgm"; 
        save_pgm(img, img_path);
        show_image(img_path);
        test_single_digit(X_test_single);

        cout << "\n\n";
    }
}

void NeuralNet::save_matrix(std::ofstream &out, const Matrix &M) {
    out.write((char*)&M.rows, sizeof(int));
    out.write((char*)&M.cols, sizeof(int));
    out.write((char*)M.data.data(), M.data.size() * sizeof(double));
}

Matrix NeuralNet::load_matrix(std::ifstream &in) {
    Matrix M;
    in.read((char*)&M.rows, sizeof(int));
    in.read((char*)&M.cols, sizeof(int));
    M.data.resize(M.rows * M.cols);
    in.read((char*)M.data.data(), M.data.size() * sizeof(double));
    return M;
}


void NeuralNet::save(const string &path){
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Could not open file");


    out.write((char*)&num_layers, sizeof(int));

    for (int i = 0; i < num_layers; i++) {
        int neurons = details[i].first;
        int len = details[i].second.size();

        out.write((char*)&neurons, sizeof(int));
        out.write((char*)&len, sizeof(int));
        out.write(details[i].second.data(), len);
    }

    for (int i = 0; i < num_layers; i++) {
        save_matrix(out, weights[i]);

        int bsz = biases[i].size();
        out.write((char*)&bsz, sizeof(int));
        out.write((char*)biases[i].data(), bsz * sizeof(double));
    }

    out.close();
}

void NeuralNet::load(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Model file not found");

    in.read((char*)&num_layers, sizeof(int));

    details.clear();
    weights.clear();
    biases.clear();

    for (int i = 0; i < num_layers; i++) {
        int neurons, len;
        in.read((char*)&neurons, sizeof(int));
        in.read((char*)&len, sizeof(int));

        std::string act(len, ' ');
        in.read(&act[0], len);

        details[i] = {neurons, act};
    }

    for (int i = 0; i < num_layers; i++) {
        weights[i] = load_matrix(in);

        int bsz;
        in.read((char*)&bsz, sizeof(int));
        biases[i].resize(bsz);
        in.read((char*)biases[i].data(), bsz * sizeof(double));
    }

    in.close();
}
