#include "./matrix.cuh"
#include <vector>

class NeuralNetwork {
public:
    NeuralNetwork(const std::vector<int>& layer_sizes);

    Matrix feedforward(const Matrix& input);

    void train(const Matrix& train_inputs, const Matrix& train_targets, int epochs, float learning_rates);

private:
    void backpropagate(const Matrix& input, const Matrix& target, float learning_rate);
    int m_num_layers;
    std::vector<int> m_layer_sizes;
    std::vector<Matrix> m_weights;
    std::vector<Matrix> m_biases;

    std::vector<Matrix> m_activations; 
    std::vector<Matrix> m_z_values;
};
