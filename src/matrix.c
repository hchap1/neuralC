#include "matrix.h"

Matrix matrix_zero(size_t rows, size_t cols) {
	float *data = calloc(rows * cols, sizeof(float));
	return (Matrix){rows, cols, data};
}

Matrix matrix_from_array(size_t rows, size_t cols, float array[]) {
	return (Matrix){rows, cols, array};
}

void matrix_free(Matrix matrix) {
	free(matrix.data);
}
