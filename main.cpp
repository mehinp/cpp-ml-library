#include <bits/stdc++.h>
#include "load_data.cpp"
using namespace std;

struct Matrix{
    int rows;
    int cols;
    int len() const{
        return rows * cols;
    }
    vector<double> data;
};


Matrix fill_rand_data(Matrix &A){
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<> dist(0.0, sqrt(2.0 / A.cols)); // He initialization
    for (int i = 0; i < (int)A.len(); i++){
        A.data.push_back(dist(gen));
    }
    return A;
}

class NeuralNet{
    private:
        int num_layers;
        map<int, pair<int, string>> details;
        map<int, Matrix> weights;
        map<int, vector<double>> biases;
        map<int, Matrix> preds;
        map<int, Matrix> inputs; 
    public:
        NeuralNet(int num_layers, vector<int> &neurons, vector<string> &activations, Matrix &X){
            if (num_layers != (int)neurons.size() || num_layers != (int)activations.size()){
                throw runtime_error("Invalid neural network configuration");
            }
            this->num_layers = num_layers;
            for (int i = 0; i < num_layers; i++){
                if (i < num_layers - 1 && activations[i] == "softmax"){
                    throw runtime_error("Avoid using softmax in hidden layers");
                }
                if (!(activations[i] == "relu" || activations[i] == "lin" || activations[i] == "softmax" || activations[i] == "sig")){
                    throw runtime_error(string("Invalid activation function: \"") + activations[i] + string("\""));
                }
                this->details[i] = {neurons[i], activations[i]};
                Matrix A;
                A.rows = neurons[i];
                if (i == 0){
                    A.cols = X.cols;
                } else {
                    A.cols = neurons[i-1];
                }
                A = fill_rand_data(A);
                this->weights[i] = A;
                this->biases[i] = vector<double>(neurons[i], 0);
            }
        }

        int get_num_layers(){
            return this->num_layers;
        }

        void print_nn_info(){
            cout << get_num_layers() << '\n';
            for (int i = 0; i < num_layers; i++){
                cout << "Layer " << i+1 << ": " << details[i].first << "neurons" << ", " << "activation " << details[i].second;
            }
        }

        Matrix get_weights(int index){
            return this->weights[index];
        }

        int get_num_neurons(int index){
            return this->details[index].first;
        }

        void set_weights(int index, Matrix &new_weights){
            this->weights[index] = new_weights; 
        }

        string get_activation(int index){
            return this->details[index].second;
        }

        vector<double> get_biases(int index){
            return this->biases[index];
        }

        void set_biases(int index, vector<double> &new_biases){
            this->biases[index] = new_biases;
        }

        void set_pred(int index, const Matrix &P){
            this->preds[index] = P;
        }

        Matrix get_pred(int index){
            return this->preds[index];
        }

        void set_input(int index, const Matrix &I){
            this->inputs[index] = I;
        }

        Matrix get_input(int index){
            return this->inputs[index];
        }

};


template <typename T>
Matrix fill_matrix(const vector<vector<T>> &a){
    static_assert(is_arithmetic_v<T>, "fill_matrix requires numeric type");
    Matrix A;
    A.rows = a.size();
    A.cols = a[0].size();

    for (int i = 0; i < A.rows; i++){
        for (int j = 0; j < A.cols; j++){
            A.data.push_back(static_cast<double>(a[i][j]));
        }
    }
    return A;
}

Matrix normalize(const Matrix &A, double factor){
    Matrix norm = A;
    for (auto &x : norm.data){
        x /= factor;
    }
    return norm;
}

Matrix mat_create(const vector<vector<double>> &input){
    Matrix A;
    int m = input.size();
    int n = input[0].size();
    A.rows = m;
    A.cols = n;

    for (int i = 0; i < m; i++){
        for (int j = 0; j < n; j++){
            A.data.push_back(input[i][j]);
        }
    }
    return A;
}   

Matrix digit_one_hot_encoding(const vector<uint8_t> &input, int desired_size=10){
    Matrix A;
    int m = input.size();
    A.rows = m;
    A.cols = desired_size;


    A.data.resize(m*desired_size, 0.0);
    for (int i = 0; i < m; i++){
        A.data[i * desired_size + input[i]] = 1.0;
    }

    return A;
}

Matrix transpose(const Matrix &A){
    Matrix T;
    int rows = A.cols;
    int cols = A.rows;
    T.rows = rows;
    T.cols = cols;

    for (int i = 0; i < rows; i++){
        for (int j = i; j < (int)T.len(); j+=rows){
            T.data.push_back(A.data[j]);
        }
    }

    return T;
}

void print_mat(const Matrix &A){
    for (int i = 0; i < (int)A.len(); i++){
        cout << A.data[i] << ' '; 
        if ((i + 1) % A.cols == 0){
            cout << '\n';
        }
    }
}

Matrix mat_mul(const Matrix &A, const Matrix &B){
    if (A.cols != B.rows){
        throw runtime_error("Cannot multiply - incompatible matrices");
    }

    Matrix C;
    C.rows = A.rows;
    C.cols = B.cols;

    double sum = 0;
    for (int k = 0; k < (int)A.rows; k++){
        for (int i = 0; i < (int)B.cols; i++){
            sum = 0;
            for (int j = 0; j < (int)B.rows; j++){
                sum += (A.data[k * A.cols + j] * B.data[j * B.cols + i]);
            }
            C.data.push_back(sum);
        }
    }
    return C;
}

Matrix mat_add(const Matrix &A, const Matrix &B){
    if (A.rows != B.rows || (A.cols != B.cols)){
        throw runtime_error("Cannot add - incompatible matrices");
    }

    Matrix C;
    C.rows = A.rows;
    C.cols = A.cols;
    for (int i = 0; i < (int)C.len(); i++){
        C.data.push_back(A.data[i] + B.data[i]);
    }
    return C;
}

Matrix mat_subtract(const Matrix &A, const Matrix &B){
    if (A.rows != B.rows || (A.cols != B.cols)){
        throw runtime_error("Cannot subtract - incompatible matrices");
    }

    Matrix C;
    C.rows = A.rows;
    C.cols = A.cols;
    for (int i = 0; i < (int)C.len(); i++){
        C.data.push_back(A.data[i] - B.data[i]);
    }
    return C;
}

Matrix add_scalar(const Matrix &A, const double b){
    Matrix C = A;
    for (double &x : C.data){
        x += b;
    }
    return C;
}

Matrix mul_scalar(const Matrix &A, const double s){
    Matrix C = A;
    for (double &x : C.data){
        x *= s;
    }
    return C;
}

Matrix make_lin_pred(const Matrix &W, const Matrix &X, const vector<double> b){
    Matrix WX = mat_mul(X, transpose(W));
    int m = WX.rows;
    int n = WX.cols;
    
    for (int i = 0; i < m; i++){
        for (int j = 0; j < n; j++){
            WX.data[i * n + j] += b[j];
        }
    }
    return WX;
}

Matrix make_sig_pred(const Matrix &W, const Matrix &X, const vector<double> b){
    Matrix pred = make_lin_pred(W, X, b);
    Matrix p;
    p.rows = pred.rows;
    p.cols = pred.cols;

    for (int i = 0; i < (int)p.len(); i++){
        p.data.push_back(1 / (1 + exp(-pred.data[i])));
    }
    return p; 
}

Matrix make_relu_pred(const Matrix &W, const Matrix &X, const vector<double> b){
    Matrix relu_pred = make_lin_pred(W, X, b);
    
    for (int i = 0; i < (int)relu_pred.len(); i++){
        relu_pred.data[i] = max(0.0, relu_pred.data[i]);
    }

    return relu_pred;
}

Matrix make_softmax_pred(const Matrix &W, const Matrix &X, const vector<double> b){
    int m = X.rows;
    int n = W.rows;
    
    Matrix Z = make_lin_pred(W, X, b);
    

    for (int i = 0; i < m; i++){
        double den = 0.0;
        for (int j = 0; j < n; j++){
            den += exp(Z.data[i * n + j]);
        }
        for (int k = 0; k < n; k++){
            Z.data[i * n + k] = exp(Z.data[i * n + k]) / den;
        }
    }

    return Z; 
}

vector<double> vec_mul(const vector<double> &b, const double scalar){
    vector<double> out = b;
    for (double &x : out){
        x *= scalar;
    }
    return out;
}

vector<double> vec_subtract(const vector<double> &a, const vector<double> &b){
    vector<double> out = a;
    for (int i = 0; i < (int)out.size(); i++){
        out[i] -= b[i];
    }
    return out; 
}

double mse_cost(const Matrix &pred, const Matrix &Y){
    double total_cost = 0;
    int m = Y.rows;

    Matrix err = mat_subtract(pred, Y);
    for (int i = 0; i < (int)err.len(); i++){
        total_cost += err.data[i] * err.data[i];
    }
    return total_cost / (2 * m);
}   

double bce_cost(Matrix pred, Matrix Y){
    int m = Y.rows;
    Matrix log_p = pred;
    for (auto &a : log_p.data){
        a = log(a);
    }

    double first_half = mat_mul(transpose(Y), log_p).data[0];

    for (int i = 0; i < m; i++){
        Y.data[i] = 1 - Y.data[i];
        pred.data[i] = log(1 - pred.data[i]);
    }
    double second_half = mat_mul(transpose(Y), pred).data[0];

    return -(first_half + second_half) / Y.rows;
}

double ce_cost(const Matrix &pred, const Matrix &Y){
    double loss = 0.0;

    for (int i = 0; i < (int)pred.len(); i++){
        loss += Y.data[i] * log(pred.data[i] + 1e-12); // add epsilon in case pred = 0
    }

    return -loss / Y.rows;
} 

pair<Matrix, vector<double>> compute_gradient(const Matrix &dZ, const Matrix &A_prev){    
    Matrix dW = mat_mul(transpose(dZ), A_prev);

    for (double &a : dW.data){
        a /= A_prev.rows; 
    }

    int m = dZ.rows;
    int n = dZ.cols;

    vector<double> db(n, 0.0);

    for (int j = 0; j < n; j++){
        for (int i = 0; i < m; i++){
            db[j] += dZ.data[i * n + j];
        }
        db[j] /= m;
    }

  
    return {dW, db};
}

Matrix forward_nn(NeuralNet &NN, const Matrix &X){
    int m = NN.get_num_layers();
    Matrix prev = X;

    for (int i = 0; i < m; i++){
        Matrix weights = NN.get_weights(i);
        vector<double> bias = NN.get_biases(i);
        string activation = NN.get_activation(i);
        Matrix pred;
        if (i == 0){
            NN.set_input(i, X);
        } else {
            NN.set_input(i, prev);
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
        NN.set_pred(i, pred); 
        prev = pred;
    }
    return prev;
}

void backward_nn(NeuralNet &NN, const Matrix &Y, double alpha=0.01){
    int m = NN.get_num_layers();
    Matrix W_next; 
    Matrix A; 
    Matrix A_prev;  
    Matrix dZ_next;
    Matrix dZ;
    pair<Matrix, vector<double>> grads;
    vector<double> b; 

    for (int i = m-1; i >= 0; i--){
        A = NN.get_pred(i);
        A_prev = NN.get_input(i);

        if (i == m-1){
            dZ = mat_subtract(A, Y);
            grads = compute_gradient(dZ, A_prev);

            dZ_next = dZ;
        } else {
            W_next = NN.get_weights(i+1);
            dZ = mat_mul(dZ_next, W_next);

            if (NN.get_activation(i) == "sig"){
                A = NN.get_pred(i);
                for (int j = 0; j < (int)A.len(); j++){
                    dZ.data[j] *= (A.data[j] * (1 - A.data[j]));
                }
            } else if (NN.get_activation(i) == "relu"){
                A = NN.get_pred(i);
                for (int j = 0; j < (int)A.len(); j++){
                    if (A.data[j] <= 0){
                        dZ.data[j] = 0;
                    }
                }
            }

            grads = compute_gradient(dZ, A_prev);
            dZ_next = dZ;
        }

        Matrix W = NN.get_weights(i);
        vector<double> b = NN.get_biases(i);

        Matrix new_weights = mat_subtract(W, mul_scalar(grads.first, alpha));
        vector<double> new_biases = vec_subtract(b, vec_mul(grads.second, alpha));

        NN.set_weights(i, new_weights);
        NN.set_biases(i, new_biases);
    }
}

void train_neural_net(NeuralNet &NN, const Matrix &X_train, const Matrix &Y_train, int batch_size=100, double alpha=0.01, int num_epochs=5){
    int num_layers = NN.get_num_layers();
    int training_rows = X_train.rows;
    string ll_activation = NN.get_activation(num_layers - 1);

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
            Matrix pred = forward_nn(NN, X_batch);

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
            backward_nn(NN, Y_batch, alpha);
        }
    }

    cout << "\n\n";
}

void test_neural_net(NeuralNet &NN, const Matrix &X_test, const Matrix &Y_test){
    Matrix pred = forward_nn(NN, X_test);
    int m = Y_test.rows;
    int n = Y_test.cols;

    int correct = 0;
    double total_correct_confidence = 0.0;
    double total_incorrect_confidence = 0.0;

    map<int, double> incorrect_freq;
    map<int, double> appearance_freq;
    pair<int, double> max_wrong = {0, 0.0};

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
            if (mx_pred > max_wrong.second){
                max_wrong.first = i;
                max_wrong.second = mx_pred;
            }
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

void test_single_digit(NeuralNet &NN, const Matrix &X_test){
    Matrix pred = forward_nn(NN, X_test);

    cout << "Prediction distribution: " << '\n';
    print_mat(pred);
}

void test_range_digits(NeuralNet &NN, const Matrix &X_test, int start_idx, int end_idx){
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
        vector<uint8_t> img = read_mnist_images("data/t10k-images.idx3-ubyte").images[i];
        string img_path = "./images/" + to_string(i) + ".pgm"; 
        save_pgm(img, img_path);
        show_image(img_path);
        test_single_digit(NN, X_test_single);

        cout << "\n\n";
    }
}

int main(){

    MNISTImages train_images = read_mnist_images("./data/train-images.idx3-ubyte");
    vector<uint8_t> train_labels = read_mnist_labels("./data/train-labels.idx1-ubyte");

    MNISTImages test_images = read_mnist_images("./data/t10k-images.idx3-ubyte");
    vector<uint8_t> test_labels = read_mnist_labels("./data/t10k-labels.idx1-ubyte");
    

    Matrix Y_train = digit_one_hot_encoding(train_labels, 10);
    Matrix Y_test = digit_one_hot_encoding(test_labels, 10);


    Matrix X_train = fill_matrix(train_images.images);
    Matrix X_test = fill_matrix(test_images.images);
    X_train = normalize(X_train, 255.0);
    X_test = normalize(X_test, 255.0);


    vector<int> neurons = {128, 10};
    vector<string> activations = {"relu", "softmax"};
    NeuralNet nn(2, neurons, activations, X_train);
    
    train_neural_net(nn, X_train, Y_train, 200, 0.1, 3);
    test_neural_net(nn, X_test, Y_test);

    test_range_digits(nn, X_test, 600, 610);

}
