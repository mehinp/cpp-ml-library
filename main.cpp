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

Matrix make_pred(const Matrix &W, const Matrix &X, const double b){
    Matrix WX = mat_mul(W, transpose(X));
    return add_scalar(WX, b);
}

double compute_cost(const Matrix &W, const Matrix &X, double b, const Matrix &Y){
    double total_cost = 0;
    int m = X.rows;

    Matrix err = mat_subtract(make_pred(W, X, b), transpose(Y));

    for (int i = 0; i < (int)err.len(); i++){
        total_cost += err.data[i] * err.data[i];
    }
    return total_cost / (2 * m);
}

pair<Matrix, double> compute_gradient(Matrix &W, const Matrix &X, double b, const Matrix &Y){
    Matrix err = mat_subtract(make_pred(W, X, b), transpose(Y));
    Matrix dW = mat_mul(err, X);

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

pair<Matrix, double> gradient_descent(Matrix W, const Matrix &X, double b, const Matrix &Y, double alpha=0.01, int num_iters=2000){
    for (int i = 0; i < num_iters; i++){
        pair<Matrix, double> gradients = compute_gradient(W, X, b, Y);
        Matrix dj_dw = mul_scalar(gradients.first, alpha);
        double dj_db = gradients.second * alpha;
        W = mat_subtract(W, dj_dw);
        b -= dj_db;
        if ((i+1) % (num_iters / 10) == 0){
            cout << "Cost at iteration " << i+1 << ": " << compute_cost(W, X, b, Y) << '\n';
        }
    }

    cout << "W found by gradient descent:\n";
    print_mat(W);
    cout << "b found by gradient descent: " << b;
    return {W, b};
}


int main(){
    Matrix W;
    W.rows = 1, W.cols = 1;
    W.data = {1};

    Matrix X;
    X.rows = 1, X.cols = 1, X.data = {6};

    double b = 0;

    Matrix Y;
    Y.rows = 1, Y.cols = 1, Y.data = {12};


    // double total_cost = compute_cost(W, X, b, Y);
    // pair<double, double> p = compute_gradient(W, X, b, Y);

    pair<Matrix, double> res = gradient_descent(W, X, b, Y);

}   



