#include <bits/stdc++.h>
#include "matrix.h"
using namespace std;


Matrix fill_rand_data(Matrix &A){
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<> dist(0.0, sqrt(2.0 / A.cols)); // He initialization
    for (int i = 0; i < (int)A.len(); i++){
        A.data.push_back(dist(gen));
    }
    return A;
}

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

    for (int i = 0; i < T.rows; i++){
        for (int j = 0; j < T.cols; j++){
            T.data.push_back(A.data[j * T.rows + i]);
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