#include "../include/nn.cuh"
#include <iostream>
#include <algorithm> 

NeuralNetwork::NeuralNetwork(const std::vector<int>& layer_sizes)
    : m_layer_sizes(layer_sizes), m_num_layers(layer_sizes.size()) {
    
    m_weights.reserve(m_num_layers - 1);
    m_biases.reserve(m_num_layers - 1);

    m_activations.reserve(m_num_layers);
    m_z_values.reserve(m_num_layers - 1);

    for (int i = 0; i < m_num_layers - 1; ++i) {
        int rows = layer_sizes[i+1];
        int cols = layer_sizes[i];
        m_weights.emplace_back(rows, cols);
        m_weights.back().randomize();
        
        m_weights.back() = m_weights.back() * 0.05f; 

        m_biases.emplace_back(rows, 1);
        m_biases.back().randomize(); 
        m_biases.back() = m_biases.back() * 0.05f;
    }
}

Matrix NeuralNetwork::feedforward(const Matrix& input) {
    if (input.rows() != m_layer_sizes[0]) {
        throw std::invalid_argument("Input matrix rows do not match input layer size");
    }
    int batch_size = input.cols();
    Matrix ones(1, batch_size);
    ones.fill(1.0f);
    m_activations.clear();
    m_z_values.clear();
    
    // Store the input as the first "activation"
    m_activations.emplace_back(input.rows(), input.cols());
    CUDA_CHECK(cudaMemcpy(m_activations[0].data(), input.data(), input.rows() * input.cols() * sizeof(float), cudaMemcpyDeviceToDevice));
    
    for (int i = 0; i < m_num_layers - 1; ++i) {
        // z = W * a_prev
        Matrix z = m_weights[i] * m_activations.back();
        
        Matrix bias_matrix = m_biases[i] * ones;
        z = z + bias_matrix;
        
        // Store z value
        m_z_values.emplace_back(std::move(z));

        // a = sigmoid(z)
        m_activations.emplace_back(m_z_values.back().sigmoid());
    }

    Matrix& final_activation = m_activations.back();
    Matrix result(final_activation.rows(), final_activation.cols());
    CUDA_CHECK(cudaMemcpy(result.data(), final_activation.data(), 
                          final_activation.rows() * final_activation.cols() * sizeof(float), 
                          cudaMemcpyDeviceToDevice));
    return result; 
}

void NeuralNetwork::backpropagate(const Matrix& input, const Matrix& target, float learning_rate) {
    int batch_size = input.cols();
    if (batch_size == 0) return;

    Matrix ones(batch_size, 1);
    ones.fill(1.0f);

    Matrix output = feedforward(input);
    Matrix d_cost = output - target; 
    Matrix delta = d_cost.hadamard(m_activations.back().sigmoid_derivative()); 

    for (int l = m_num_layers - 2; l >= 0; --l) {
        Matrix d_weights = (delta * m_activations[l].transpose()) * (1.0f / batch_size); 
        Matrix d_bias = (delta * ones) * (1.0f / batch_size); 
        if (l > 0) {
            Matrix sp = m_activations[l].sigmoid_derivative(); 
            delta = (m_weights[l].transpose() * delta).hadamard(sp); 
        }
        m_weights[l] = m_weights[l] - (d_weights * learning_rate);
        m_biases[l] = m_biases[l] - (d_bias * learning_rate);
    }
}

void NeuralNetwork::train(const Matrix& train_inputs, const Matrix& train_targets, int epochs, float learning_rate) {
    int batch_size = 64; 
    int num_samples = train_inputs.cols();
    
    Matrix batch_in(train_inputs.rows(), batch_size);
    Matrix batch_out(train_targets.rows(), batch_size);

    for (int i = 0; i < epochs; ++i) {
        int batch_count = 0;
        
        for (int j = 0; j < num_samples; j += batch_size) {
            if (j + batch_size > num_samples) break;
            for (int c = 0; c < batch_size; ++c) {
                int global_col = j + c;
                for (int r = 0; r < train_inputs.rows(); ++r) {
                     batch_in.data()[r * batch_size + c] = train_inputs.get(r, global_col);
                }
                for (int r = 0; r < train_targets.rows(); ++r) {
                     batch_out.data()[r * batch_size + c] = train_targets.get(r, global_col);
                }
            }
            backpropagate(batch_in, batch_out, learning_rate);
            batch_count++;
        }
        if ((i % 10) == 0 || i == epochs - 1) {
            std::cout << "Epoch " << i << "/" << epochs << " complete." << std::endl;
        }
    }
    std::cout << "Training complete." << std::endl;
}
