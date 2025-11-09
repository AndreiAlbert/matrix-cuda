#pragma once

#include <iostream>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                     << " - " << cudaGetErrorString(error) << std::endl; \
            throw std::runtime_error("CUDA error"); \
        } \
    } while(0)

class Matrix {
public:
    Matrix(int rows, int cols);
    ~Matrix();

    // Delete copy constructor and assignment
    Matrix(const Matrix& other) = delete;
    Matrix& operator= (const Matrix& other) = delete;

    // Move semantics
    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;

    // fill all matrix with value
    void fill(float value);

    // Matrix operations
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(const float scalar) const;

    Matrix hadamard(const Matrix& other) const;
    Matrix transpose() const;
    void randomize();

    Matrix sigmoid() const;
    Matrix sigmoid_derivative() const;
    Matrix relu() const;
    Matrix relu_derivative() const;

    static Matrix identity(int size);

    int rows() const {return m_rows;};
    int cols() const {return m_cols;};
    float* data() const {return m_data;};

    float get(int row, int col) const;

    void print() const;
private:
    float *m_data;
    int m_rows;
    int m_cols;
    int m_size;

    inline int index(int row, int col) const {
        return row * m_cols + col;
    }
};

namespace kernels {
    __global__ void fill(float *data, float value, int size);
    __global__ void add(const float *a, const float *b, float *result, int size);
    __global__ void substract(const float *a, const float *b, float *result, int size);
    __global__ void multiply(const float *a, const float *b, float *result, int a_rows, int a_cols, int b_cols);
    __global__ void multiply_scalar(const float* a, const float scalar, float *result, int size);
    __global__ void transpose(const float *input, float *output, int rows, int cols);
    __global__ void hadamard(const float *a, const float *b, float *result, int size);
    __global__ void setup_curand(unsigned long long seed, curandState_t *states, int size);
    __global__ void randomize(float *data, curandState_t *states, int size);
    __global__ void sigmoid(const float *input, float *output, int size);
    __global__ void sigmoid_derivative(const float *input, float *output, int size);
    __global__ void relu(const float *input, float *output, int size);
    __global__ void relu_derivative(const float *input, float *output, int size);
}
