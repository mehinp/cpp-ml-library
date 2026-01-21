#pragma once
#include <bits/stdc++.h>

struct MNISTImages {
    uint32_t num_images;
    uint32_t rows;
    uint32_t cols;
    std::vector<std::vector<uint8_t>> images;
};

uint32_t read_be_uint32(std::ifstream& file);

MNISTImages read_mnist_images(const std::string& path);
std::vector<uint8_t> read_mnist_labels(const std::string& path);

void save_pgm(std::vector<uint8_t> img, const std::string& filename, int row=28, int cols=28);

void show_image(const std::string& filename);
