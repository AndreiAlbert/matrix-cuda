#include <cassert>
#include <iostream>
#include "./include/matrix.cuh"

int main() {
    Matrix::identity(2).print();
    return 0;
}
