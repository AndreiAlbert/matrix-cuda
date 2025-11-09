#include "../include/matrix.cuh"
#include <cstring>
#include <stdio.h>

namespace kernels {
    __global__ void fill(float *data, float value, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            data[idx] = value;
        }
    }
    
    __global__ void add(const float *a, const float *b, float *result, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            result[idx] = a[idx] + b[idx];
        }
    }

    __global__ void substract(const float *a, const float *b, float *result, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            result[idx] = a[idx] - b[idx];
        }
    }

    __global__ void multiply(const float *a, const float *b, float *result, int a_rows, int a_cols, int b_cols) {
        // result is formed of a_rows and b_cols
        // a_cols is equal to b_rows
        int row = blockIdx.y * blockDim.y + threadIdx.y; 
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if(row < a_rows && col < b_cols) {
            float sum = 0.0f; 
            for(int i = 0; i < a_cols; ++i) {
                sum += a[row * a_cols + i] * b[i * b_cols + col];
            }
            result[row * b_cols + col] = sum;
        }
    }

    __global__ void multiply_scalar(const float* a, const float scalar, float *result, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; 
        if(idx < size) {
            result[idx] = a[idx] * scalar;
        }
    }

    __global__ void transpose(const float *input, float *output, int rows, int cols) {
        int row = blockIdx.y * blockDim.y + threadIdx.y; 
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if(row < rows && col < cols) {
            output[col * rows + row] = input[row * cols + col];
        }
    }
    __global__ void hadamard(const float *a, const float *b, float *result, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            result[idx] = a[idx] * b[idx];
        }
    }
    __global__ void setup_curand(unsigned long long seed, curandState_t *states, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            curand_init(seed + idx, 0, 0, &states[idx]);
        }
    }
    __global__ void randomize(float *data, curandState_t *states, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            curandState_t local_state = states[idx];
            data[idx] = curand_uniform(&local_state) * 2.0f - 1.0f;
            states[idx] = local_state;
        }
    }

    __device__ float d_sigmoid(float x) {
        return 1.0f / (1.0f + expf(-x));
    }
    
    __global__ void sigmoid(const float *input, float *output, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            output[idx] = d_sigmoid(input[idx]);
        }
    }

    __global__ void sigmoid_derivative(const float *input, float *output, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            output[idx] = input[idx] * (1 - input[idx]);
        }
    }

    __device__ float d_relu(float x) {
        return fmax(0.0f, x);
    }

    __global__ void relu(const float *input, float *output, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            output[idx]  = d_relu(input[idx]);
        }
    }

    __global__ void relu_derivative(const float *input, float *output, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx < size) {
            output[idx] = (input[idx] > 0.0f) ? 1.0f: 0.0f;
        }
    }
}

Matrix::Matrix(int rows, int cols): m_rows(rows), m_cols(cols), m_size(rows * cols) {
    CUDA_CHECK(cudaMallocManaged(&m_data, m_size * sizeof(float)));

    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::fill<<<num_blocks, block_size>>>(m_data, 0.0f, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
}

Matrix::Matrix(Matrix&& other) noexcept: m_data(other.m_data), m_rows(other.m_rows), m_cols(other.m_cols), m_size(other.m_size) {
    other.m_data = nullptr; 
    other.m_rows = 0;
    other.m_cols = 0;
    other.m_size = 0;
}

Matrix& Matrix::operator=(Matrix&& other) noexcept {
    if(this != &other) {
        if(m_data) cudaFree(m_data);
        m_data = other.m_data;
        m_rows = other.m_rows;
        m_cols = other.m_cols;
        m_size = other.m_size;
        other.m_data = nullptr;
        other.m_rows = 0;
        other.m_cols = 0;
        other.m_size = 0;
    }
    return *this;
}

void Matrix::fill(float value) {
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::fill<<<num_blocks, block_size>>>(m_data, value, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
}

Matrix Matrix::operator+(const Matrix& other) const {
    if (m_rows != other.m_rows || m_cols != other.m_cols) {
        throw std::invalid_argument("Matrix dimensions must match for addition");
    }
    Matrix result(m_rows, m_cols);
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::add<<<num_blocks, block_size>>>(m_data, other.m_data, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    if(m_rows != other.m_rows || m_cols != other.m_cols) {
        throw std::invalid_argument("Matrix dimensions must match for substraction");
    }
    Matrix result(m_rows, m_cols);
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::substract<<<num_blocks, block_size>>>(m_data, other.m_data, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::operator*(const Matrix& other) const {
    if(m_cols != other.m_rows) {
        throw std::invalid_argument("Invalid matrix dimensions for multiplication");
    }
    Matrix result(m_rows, other.m_cols);
    dim3 block_size(16, 16);
    dim3 grid_size((other.m_cols + block_size.x - 1) / block_size.x, 
        (m_rows + block_size.y - 1) / block_size.y);
    kernels::multiply<<<grid_size, block_size>>>(m_data, other.m_data, result.m_data, m_rows, m_cols, other.m_cols);
    return result;
}

Matrix Matrix::operator*(const float scalar) const {
    Matrix result(m_rows, m_cols);
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::multiply_scalar<<<num_blocks, block_size>>>(m_data, scalar, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::hadamard(const Matrix& other) const {
    if (m_rows != other.m_rows || m_cols != other.m_cols) {
        throw std::invalid_argument("Matrix dimensions must match");
    }
    Matrix result(m_rows, m_cols);
    int block_size = 256; 
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::hadamard<<<num_blocks, block_size>>>(m_data, other.m_data, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::transpose() const {
    Matrix result(m_cols, m_rows);
    dim3 block_size(16, 16);
    dim3 grid_size((m_cols + block_size.x - 1) / block_size.x, 
        (m_rows + block_size.y - 1) / block_size.y);
    kernels::transpose<<<grid_size, block_size>>>(m_data, result.m_data, m_rows, m_cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

void Matrix::randomize() {
    curandState_t *states; 
    CUDA_CHECK(cudaMallocManaged(&states, m_size * sizeof(curandState_t)));

    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::setup_curand<<<num_blocks, block_size>>>((unsigned long long)time(0), states, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    kernels::randomize<<<num_blocks, block_size>>>(m_data, states, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(states));
}

Matrix Matrix::sigmoid() const {
    Matrix result(m_rows, m_cols);
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::sigmoid<<<num_blocks, block_size>>>(m_data, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::sigmoid_derivative() const {
    Matrix result(m_rows, m_cols);
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::sigmoid_derivative<<<num_blocks, block_size>>>(m_data, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::relu() const {
    Matrix result(m_rows, m_cols);
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::relu<<<num_blocks, block_size>>>(m_data, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::relu_derivative() const {
    Matrix result(m_rows, m_cols);
    int block_size = 256;
    int num_blocks = (m_size + block_size - 1) / block_size;
    kernels::relu_derivative<<<num_blocks, block_size>>>(m_data, result.m_data, m_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

Matrix Matrix::identity(int size) {
    Matrix result(size, size);
    result.fill(0.0f);
    for(int i = 0; i < size; ++i) {
        result.m_data[result.index(i, i)] = 1.0f;
    }
    return result;
}

float Matrix::get(int row, int col) const {
    return m_data[index(row, col)];
}

void Matrix::print() const {
    for(int i = 0; i < m_rows; ++i) {
        for(int j = 0; j < m_cols; ++j) {
            std::cout << m_data[index(i, j)] << ' ';
        }
        std::cout << '\n';
    }
}

Matrix::~Matrix() {
    cudaFree(m_data);
}
