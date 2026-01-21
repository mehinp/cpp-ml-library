#include <bits/stdc++.h>
#include "../matrix-func/matrix.h"
#include "grads.h"

Matrix make_lin_pred(const Matrix &W, const Matrix &X, const std::vector<double> b){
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

Matrix make_sig_pred(const Matrix &W, const Matrix &X, const std::vector<double> b){
    Matrix pred = make_lin_pred(W, X, b);
    Matrix p;
    p.rows = pred.rows;
    p.cols = pred.cols;

    for (int i = 0; i < (int)p.len(); i++){
        p.data.push_back(1 / (1 + exp(-pred.data[i])));
    }
    return p; 
}

Matrix make_relu_pred(const Matrix &W, const Matrix &X, const std::vector<double> b){
    Matrix relu_pred = make_lin_pred(W, X, b);
    
    for (int i = 0; i < (int)relu_pred.len(); i++){
        relu_pred.data[i] = std::max(0.0, relu_pred.data[i]);
    }

    return relu_pred;
}

Matrix make_softmax_pred(const Matrix &W, const Matrix &X, const std::vector<double> b){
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

std::pair<Matrix, std::vector<double>> compute_gradient(const Matrix &dZ, const Matrix &A_prev){    
    Matrix dW = mat_mul(transpose(dZ), A_prev);

    for (double &a : dW.data){
        a /= A_prev.rows; 
    }

    int m = dZ.rows;
    int n = dZ.cols;

    std::vector<double> db(n, 0.0);

    for (int j = 0; j < n; j++){
        for (int i = 0; i < m; i++){
            db[j] += dZ.data[i * n + j];
        }
        db[j] /= m;
    }

    return {dW, db};
}
