#pragma once
#include <bits/stdc++.h>

struct Matrix{
    int rows;
    int cols;
    int len() const{
        return rows * cols;
    }
    std::vector<double> data;
};

Matrix fill_rand_data(Matrix &A);
template <typename T>
Matrix fill_matrix(const std::vector<std::vector<T>> &a);
Matrix normalize(const Matrix &A, double factor);
Matrix mat_create(const std::vector<std::vector<double>> &input);
Matrix digit_one_hot_encoding(const std::vector<uint8_t> &input, int desired_size=10);
Matrix transpose(const Matrix &A);
void print_mat(const Matrix &A);
Matrix mat_mul(const Matrix &A, const Matrix &B);
Matrix mat_add(const Matrix &A, const Matrix &B);
Matrix mat_subtract(const Matrix &A, const Matrix &B);
Matrix add_scalar(const Matrix &A, const double b);
Matrix mul_scalar(const Matrix &A, const double s);
std::vector<double> vec_mul(const std::vector<double> &b, const double scalar);
std::vector<double> vec_subtract(const std::vector<double> &a, const std::vector<double> &b);