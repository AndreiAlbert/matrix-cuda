#include <cstdint>
#include <iostream>
#include <fstream>
#include <vector>
#include "./include/nn.cuh"
#include "./include/matrix.cuh"

uint32_t swap_endian(uint32_t val) {
    val = ((val << 8) & 0xFF00FF00) | ((val >> 8) & 0xFF00FF); 
    return (val << 16) | (val >> 16);
}

bool read_mnist_images(const std::string& filename, Matrix& data, int& num_items) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return false;
    }
    uint32_t magic = 0, num_images = 0, rows = 0, cols = 0;
    file.read((char*)&magic, 4);
    file.read((char*)&num_images, 4);
    file.read((char*)&rows, 4);
    file.read((char*)&cols, 4);

    magic = swap_endian(magic);
    num_images = swap_endian(num_images);
    rows = swap_endian(rows);
    cols = swap_endian(cols);

    // Sanity check
    if (magic != 2051) {
        std::cerr << "Error: Invalid magic number in " << filename << " (Expected 2051, got " << magic << ")" << std::endl;
        return false;
    }

    std::cout << "Reading " << num_images << " images from " << filename << "..." << std::endl;
    
    if (num_images < num_items) num_items = num_images;

    std::vector<uint8_t> buffer(num_items * rows * cols);
    file.read((char*)buffer.data(), buffer.size());
    if (!file) {
         std::cerr << "Error: Unexpected end of file while reading images." << std::endl;
         return false;
    }
    float* d_ptr = data.data();
    for (int i = 0; i < num_items; ++i) {
        for (int p = 0; p < rows * cols; ++p) {
            float val = buffer[i * (rows * cols) + p] / 255.0f;
            d_ptr[p * num_items + i] = val;
        }
    }
    return true;
}

bool read_mnist_labels(const std::string& filename, Matrix& targets, int num_items) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return false;
    }

    uint32_t magic = 0, num_labels = 0;
    file.read((char*)&magic, 4);
    file.read((char*)&num_labels, 4);
    
    magic = swap_endian(magic);
    num_labels = swap_endian(num_labels);

    if (magic != 2049) {
        std::cerr << "Error: Invalid magic number in " << filename << " (Expected 2049, got " << magic << ")" << std::endl;
        return false;
    }

    std::vector<uint8_t> buffer(num_items);
    file.read((char*)buffer.data(), num_items);
    
    if (!file) {
         std::cerr << "Error: Unexpected end of file while reading labels." << std::endl;
         return false;
    }
    targets.fill(0.0f);
    float* d_ptr = targets.data();

    for (int i = 0; i < num_items; ++i) {
        int label = buffer[i];
        if (label < 0 || label > 9) {
            std::cerr << "Warning: Weird label found: " << label << std::endl;
            continue;
        }
        d_ptr[label * num_items + i] = 1.0f;
    }
    return true;
}

int get_argmax(const Matrix& m, int col_index) {
    int max_index = 0;
    float max_val = m.get(0, col_index);
    
    for(int row = 1; row < m.rows(); ++row) {
        float val = m.get(row, col_index);
        if(val > max_val) {
            max_val = val;
            max_index = row;
        }
    }
    return max_index;
}

float calculate_accuracy(NeuralNetwork& nn, const Matrix& inputs, const Matrix& targets) {
    int correct = 0;
    int total = inputs.cols();

    Matrix predictions = nn.feedforward(inputs);

    for (int i = 0; i < total; ++i) {
        int predicted_label = get_argmax(predictions, i);
        int actual_label = get_argmax(targets, i);

        if (predicted_label == actual_label) {
            correct++;
        }
    }
    return (float)correct / total * 100.0f;
}

int main() {
    const std::string TRAIN_IMG = "data/train-images-idx3-ubyte";
    const std::string TRAIN_LBL = "data/train-labels-idx1-ubyte";
    const std::string TEST_IMG  = "data/t10k-images-idx3-ubyte";
    const std::string TEST_LBL  = "data/t10k-labels-idx1-ubyte";

    int TRAIN_SIZE = 60000;
    int TEST_SIZE = 10000;
    int EPOCHS = 200;
    float LR = 0.5f;

    Matrix train_inputs(784, TRAIN_SIZE);
    Matrix train_targets(10, TRAIN_SIZE);

    std::cout << "--- Loading Training Data ---" << std::endl;
    if (!read_mnist_images(TRAIN_IMG, train_inputs, TRAIN_SIZE)) return -1;
    if (!read_mnist_labels(TRAIN_LBL, train_targets, TRAIN_SIZE)) return -1;
    std::vector<int> layers = {784, 128, 10};
    NeuralNetwork nn(layers);

    std::cout << "\n--- Starting Training (" << EPOCHS << " epochs) ---" << std::endl;
    nn.train(train_inputs, train_targets, EPOCHS, LR);

    Matrix test_inputs(784, TEST_SIZE);
    Matrix test_targets(10, TEST_SIZE);

    std::cout << "\n--- Loading Test Data ---" << std::endl;
    if (!read_mnist_images(TEST_IMG, test_inputs, TEST_SIZE)) return -1;
    if (!read_mnist_labels(TEST_LBL, test_targets, TEST_SIZE)) return -1;

    std::cout << "\n--- Verifying Predictions ---" << std::endl;
    Matrix debug_out = nn.feedforward(test_inputs);
    for (int i = 0; i < 5; ++i) {
        int predicted = get_argmax(debug_out, i);
        int actual = get_argmax(test_targets, i);
        std::cout << "Test Sample " << i << ": Predicted=" << predicted 
                  << " | Actual=" << actual << std::endl;
    }
    std::cout << "\n--- Calculating Final Accuracy ---" << std::endl;
    float accuracy = calculate_accuracy(nn, test_inputs, test_targets);
    std::cout << "Final Test Accuracy: " << accuracy << "%" << std::endl;
    if (accuracy == 100.0f) {
        std::cout << "(Warning: 100% accuracy usually means labels failed to load. Check the debug output above.)" << std::endl;
    }
    return 0;
}
