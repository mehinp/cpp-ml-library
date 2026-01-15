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

    int sum = 0;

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

Matrix add_scalar(Matrix &A, const double b){
    int n = A.len();
    for (int i = 0; i < n; i++){
        A.data[i] += b;
    }
    return A;
}

Matrix make_pred(const Matrix &W, const Matrix &X, const double b){
    Matrix WX = mat_mul(W, transpose(X));
    return add_scalar(WX, b);
}

double compute_cost(Matrix &W, Matrix &X, double b, Matrix &Y){
    double total_cost = 0;
    int m = X.rows;

    Matrix err = mat_subtract(make_pred(W, X, b), Y);

    for (int i = 0; i < (int)err.len(); i++){
        total_cost += err.data[i] * err.data[i];
    }

    return total_cost / (2 * m);
}

pair<double, double> compute_gradient(Matrix &W, Matrix &X, double b, Matrix &Y){
    Matrix err_w = mat_subtract(make_pred(W, X, b), Y);
    err_w = mat_mul(err_w, X);

    Matrix err_b = mat_subtract(make_pred(W, X, b), Y);

    pair<double, double> w_and_b;

    int m = X.rows;
    double total_w = 0;
    double total_b = 0;
    for (int i = 0; i < m; i++){
        total_w += err_w.data[i];
        total_b += err_b.data[i];
    }

    total_w /= m;
    total_b /= m;

    w_and_b.first = total_w;
    w_and_b.second = total_b;

    return w_and_b;
}


int main(){
    Matrix W;
    W.rows = 1, W.cols = 3;
    W.data = {5, 4, 6};

    Matrix X;
    X.rows = 2, X.cols = 3, X.data = {1, 2, 3, 4, 5, 6};

    double b = 0.5;

    Matrix Y;
    Y.rows = 1, Y.cols = 2, Y.data = {5, 8};


    double total_cost = compute_cost(W, X, b, Y);
    pair<double, double> p = compute_gradient(W, X, b, Y);

    cout << p.first << ' ' << p.second;
}   



