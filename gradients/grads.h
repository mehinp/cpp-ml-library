#pragma once
#include <bits/stdc++.h>
#include "../matrix-func/matrix.h"

Matrix make_lin_pred(const Matrix &W, const Matrix &X, const std::vector<double> b);
Matrix make_sig_pred(const Matrix &W, const Matrix &X, const std::vector<double> b);
Matrix make_relu_pred(const Matrix &W, const Matrix &X, const std::vector<double> b);
Matrix make_softmax_pred(const Matrix &W, const Matrix &X, const std::vector<double> b);
double mse_cost(const Matrix &pred, const Matrix &Y);
double bce_cost(Matrix pred, Matrix Y);
double ce_cost(const Matrix &pred, const Matrix &Y);
std::pair<Matrix, std::vector<double>> compute_gradient(const Matrix &dZ, const Matrix &A_prev);
