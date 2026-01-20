#include <bits/stdc++.h>
using namespace std;

uint32_t read_be_uint32(ifstream& file) {
    uint32_t value = 0;
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    return __builtin_bswap32(value); 
}

struct MNISTImages{
    uint32_t num_images;
    uint32_t rows;
    uint32_t cols;
    vector<vector<uint8_t>> images;
};

MNISTImages read_mnist_images(const string &path){
    ifstream file(path, ios::binary);
    if (!file){
        throw runtime_error("Cannot open image file");
    }

    uint32_t magic = read_be_uint32(file);
    uint32_t num_images = read_be_uint32(file);
    uint32_t rows = read_be_uint32(file);
    uint32_t cols = read_be_uint32(file);

    if (magic != 2051){
        throw runtime_error("Invalid MNIST image file");
    }

    MNISTImages dataset;
    dataset.num_images = num_images;
    dataset.rows = rows;
    dataset.cols = cols;

    const int image_size = rows * cols;
    dataset.images.resize(num_images, vector<uint8_t>(image_size));

    for (uint32_t i = 0; i < num_images; i++){
        for (int j = 0; j < image_size; j++){
            uint8_t pixel;
            file.read(reinterpret_cast<char*>(&pixel), 1);
            dataset.images[i][j] = pixel;
        }
    }
    return dataset;
}

vector<uint8_t> read_mnist_labels(const string &path){
    ifstream file(path, ios::binary);
    if (!file){
        throw runtime_error("Cannot open output label file");
    }

    uint32_t magic = read_be_uint32(file);
    uint32_t num_labels = read_be_uint32(file);

    if (magic != 2049){
        throw runtime_error("Invalid MNIST label file");
    }

    vector<uint8_t> labels(num_labels);
    file.read(reinterpret_cast<char*>(labels.data()), num_labels);
    return labels;
}


void save_pgm(const vector<uint8_t> img, const string& filename, int rows = 28, int cols = 28) {
    ofstream out(filename, ios::binary);
    out << "P5\n" << cols << " " << rows << "\n255\n";

    for (uint8_t pixel : img) {
        out.write(reinterpret_cast<char*>(&pixel), 1);
    }
}

void show_image(const string &path){
    string cmd = "imgcat -W 100px " + path;
    system(cmd.c_str());
    this_thread::sleep_for(chrono::milliseconds(300));
}

// int main(){
//     vector<uint8_t> img = read_mnist_images("./data/t10k-images.idx3-ubyte").images[4615];
//     save_pgm(img, "./images/4615.pgm");
// }
