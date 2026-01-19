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
        loss += Y.data[i] * log(pred.data[i] + 1e-12);
    }

    return -loss / Y.rows;
} 


// pair<Matrix, double> compute_gradient(Matrix &W, const Matrix &X, vector<double> b, const Matrix &Y, const string model){
//     Matrix err;
//     if (model == "lin"){
//         err = mat_subtract(make_lin_pred(W, X, b), Y);
//     } else if (model == "sig"){
//         err = mat_subtract(make_sig_pred(W, X, b), Y);
//     }
//     Matrix dW = mat_mul(transpose(err), X);

//     for (double &a : dW.data){
//         a /= X.rows;
//     }

//     double db = 0;
//     for (double x : err.data){
//         db += x;
//     }
//     db /= X.rows;
//     return {dW, db};
// }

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

void train_neural_net(NeuralNet &NN, const Matrix &X, const Matrix &Y, int batch_size = 50, double alpha=0.01, int num_epochs=10){
    int num_layers = NN.get_num_layers();
    int training_rows = X.rows;
    string ll_activation = NN.get_activation(num_layers - 1);

    Matrix X_batch, Y_batch;
    X_batch.rows = batch_size;
    Y_batch.rows = batch_size;
    X_batch.cols = X.cols;
    Y_batch.cols = Y.cols;



    for (int i = 0; i < num_epochs; i++){
        for (int j = 0; j < (training_rows / batch_size); j++){
            int start = j * batch_size;

            X_batch.data.assign(X.data.begin() + start * X.cols, X.data.begin() + (start + batch_size) * X.cols);
            Y_batch.data.assign(Y.data.begin() + start * Y.cols, Y.data.begin() + (start + batch_size) * Y.cols);
            Matrix pred = forward_nn(NN, X_batch);
            if ((i + 1) % (num_epochs / 3) == 0){
                cout << "Cost at epoch " << i+1 << ": ";
                if (ll_activation == "lin" || ll_activation == "relu"){
                    cout << mse_cost(pred, Y_batch);
                } else if (ll_activation == "sig"){
                    cout << bce_cost(pred, Y_batch);
                } else if (ll_activation == "softmax"){
                    cout << ce_cost(pred, Y_batch);
                }
                cout << '\n';
            }
            backward_nn(NN, Y_batch, alpha);
    }
 }
        
}


int main(){


    MNISTImages train_images = read_mnist_images("/Users/mehinhome/dev/algo/fun/train-images.idx3-ubyte");
    vector<uint8_t> train_labels = read_mnist_labels("/Users/mehinhome/dev/algo/fun/train-labels.idx1-ubyte");
    

    cout << train_images.images.size() << ' ' << train_labels.size() << "\n";
    Matrix Y = digit_one_hot_encoding(train_labels, 10);

    cout << Y.rows << ' ' << Y.cols << '\n'; 
    Matrix X = fill_matrix(train_images.images);
    X = normalize(X, 255.0);
    cout << X.rows << ' ' << X.cols << '\n';

    // Matrix X_small;
    // X_small.rows = 100;
    // X_small.cols = X.cols;
    // X_small.data.assign(X.data.begin(), X.data.begin() + 100 * X.cols);

    // Matrix Y_small;
    // Y_small.rows = 100;
    // Y_small.cols = Y.cols;
    // Y_small.data.assign(Y.data.begin(), Y.data.begin() + 100 * Y.cols);




    // pair<Matrix, double> p = gradient_descent(Wc, X, b, Y, "lin");
    vector<int> neurons = {784, 128, 64, 10};
    vector<string> activations = {"relu", "relu", "relu", "softmax"};
    NeuralNet nn(4, neurons, activations, X);
    
    train_neural_net(nn, X, Y, 200, 0.01, 3);

    // for (int i = 0; i < (int)neurons.size(); i++){
    //     print_mat(nn.get_weights(i));
    //     cout << '\n';
    //     vector<double> bias = nn.get_biases(i);
    //     for (int i = 0; i < (int)bias.size(); i++){
    //         cout << bias[i] << '\n';
    //     }
    //     cout << '\n';
    // }

    // Matrix W;
    // W.rows = 1;
    // W.cols = 4;
    // for (int i = 0; i < (int)W.len(); i++){
    //     W.data[i] = 1;
    // }

    // vector<double> b = {0};

    // auto p = gradient_descent(W, X, b, Y, "sig", 0.05, 500);


}
