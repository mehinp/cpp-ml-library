#include <bits/stdc++.h>
using namespace std;

struct Matrix{
    int rows;
    int cols;
    int len() const{
        return rows * cols;
    }
    vector<double> data;
};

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
        throw runtime_error("Cannot multiply: incompatible matrices");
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
        throw runtime_error("Cannot add: incompatible matrices");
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
        throw runtime_error("Cannot subtract: incompatible matrices");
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

Matrix make_lin_pred(const Matrix &W, const Matrix &X, const double b){
    Matrix WX = mat_mul(X, transpose(W));
    return add_scalar(WX, b);
}

Matrix make_sig_pred(const Matrix &W, const Matrix &X, const double b){
    Matrix pred = make_lin_pred(W, X, b);
    Matrix p;
    p.rows = pred.rows;
    p.cols = pred.cols;

    for (int i = 0; i < (int)p.len(); i++){
        p.data.push_back(1 / (1 + exp(-pred.data[i])));
    }
    return p; 
}

double compute_lin_cost(const Matrix &W, const Matrix &X, const double b, const Matrix &Y){
    double total_cost = 0;
    int m = X.rows;

    Matrix err = mat_subtract(make_lin_pred(W, X, b), Y);

    for (int i = 0; i < (int)err.len(); i++){
        total_cost += err.data[i] * err.data[i];
    }
    return total_cost / (2 * m);
}

double compute_sig_cost(const Matrix &W, const Matrix &X, const double b, Matrix Y){
    int m = Y.rows;

    Matrix p = make_sig_pred(W, X, b);
    Matrix log_p = p;
    for (auto &a : log_p.data){
        a = log(a);
    }

    double first_half = mat_mul(transpose(Y), log_p).data[0];

    for (int i = 0; i < m; i++){
        Y.data[i] = 1 - Y.data[i];
        p.data[i] = log(1 - p.data[i]);
    }
    double second_half = mat_mul(transpose(Y), p).data[0];

    return -(first_half + second_half) / Y.rows;
}

pair<Matrix, double> compute_gradient(Matrix &W, const Matrix &X, double b, const Matrix &Y, const string model){
    Matrix err;
    if (model == "lin"){
        err = mat_subtract(make_lin_pred(W, X, b), Y);
    } else if (model == "sig"){
        err = mat_subtract(make_sig_pred(W, X, b), Y);
    }
    Matrix dW = mat_mul(transpose(err), X);

    for (double &a : dW.data){
        a /= X.rows;
    }

    double db = 0;
    for (double x : err.data){
        db += x;
    }
    db /= X.rows;
    return {dW, db};
}

pair<Matrix, double> gradient_descent(Matrix W, const Matrix &X, double b, const Matrix &Y, const string model="lin", double alpha=0.05, int num_iters=500){
    for (int i = 0; i < num_iters; i++){
        pair<Matrix, double> gradients = compute_gradient(W, X, b, Y, model);
        Matrix dj_dw = mul_scalar(gradients.first, alpha);
        double dj_db = gradients.second * alpha;
        W = mat_subtract(W, dj_dw);
        b -= dj_db;
        if ((i+1) % (num_iters / 10) == 0){
            cout << "Cost at iteration " << i+1 << ": ";
            if (model == "lin"){
                cout << compute_lin_cost(W, X, b, Y) << '\n';
            } else if (model == "sig"){
                cout << compute_sig_cost(W, X, b, Y) << '\n';
            }
        }
    }

    cout << "W found by gradient descent:\n";
    print_mat(W);
    cout << "b found by gradient descent: " << b;
    return {W, b};
}


int main(){

    Matrix W = mat_create({{1, 2}});
    Matrix X = mat_create({{1, 2}, {2, 4}});
    Matrix Y = mat_create({{5}, {10}});
    double b = 5;

    pair<Matrix, double> p = gradient_descent(W, X, b, Y, "lin");
}



