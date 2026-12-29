#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "matrix.h"
#include <time.h>

float random_float(float min, float max) {
    return min + (float)rand() / RAND_MAX * (max - min);
}

Matrix matrix_zero(size_t rows, size_t cols) {
	float *data = calloc(rows * cols, sizeof(float));
	return (Matrix){rows, cols, data};
}

Matrix matrix_from_array(size_t rows, size_t cols, float array[]) {
	float *data = malloc(rows * cols * sizeof(float));
	memcpy(data, array, rows * cols * sizeof(float));
	return (Matrix){rows, cols, data};
}

MatrixResult matrix_multiply(const Matrix *a, const Matrix *b, Matrix *result) {
	if (a -> rows != result -> rows || b -> cols != result -> cols || a -> cols != b -> rows) {
		return DIM_MISMATCH;
	}
	for (size_t row_out = 0; row_out < result -> rows; row_out++) {
		for (size_t col_out = 0; col_out < result -> cols; col_out++) {
			size_t target = row_out * result -> cols + col_out;
			result -> data[target] = 0.0f;
			for (size_t channel = 0; channel < a -> cols; channel++) {
				result -> data[target] += a -> data[row_out * a -> cols + channel] * b -> data[channel * b -> cols + col_out];
			}
		}
	}
	return OP_SUCCESS;
}

MatrixResult matrix_add(const Matrix *a, const Matrix *b, Matrix *result) {
	if (a -> rows != b -> rows || b -> rows != result -> rows) {
		return DIM_MISMATCH;
	}
	if (a -> cols != b -> cols || b -> cols != result -> cols) {
		return DIM_MISMATCH;
	}
	for (size_t item = 0; item < result -> rows * result -> cols; item++) {
		result -> data[item] = a -> data[item] + b -> data[item];
	}
	return OP_SUCCESS;
}

void matrix_free(Matrix *matrix) {
	free(matrix -> data);
}

void matrix_printf(const Matrix *matrix) {
	for (size_t i = 0; i < matrix -> rows * matrix -> cols; i += matrix -> cols) {
		for (size_t j = 0; j < matrix -> cols; j++) {
			printf("%.2f ", matrix -> data[i + j]);
		}
		printf("\n");
	}
}

void matrix_map(Matrix *matrix, float (*f)(float)) {
	for (size_t i = 0; i < matrix -> rows * matrix -> cols; i++) {
		matrix -> data[i] = f(matrix -> data[i]);
	}
}

float random_unit_float(float _) {
	return random_float(-1.0f, 1.0f);
}

void matrix_rand(Matrix *matrix) {
	matrix_map(matrix, random_unit_float);
}

Matrix matrix_transpose(const Matrix *matrix) {
	Matrix result = matrix_zero(matrix -> cols, matrix -> rows);
	for (size_t index = 0; index < matrix -> rows * matrix -> cols; index++) {
		size_t row = index / matrix -> cols;
		size_t col = index % matrix -> cols;
		result.data[col * matrix -> rows + row] = matrix -> data[index];
	}
	return result;
}

MatrixResult matrix_hadamard(const Matrix *a, const Matrix *b, Matrix *result) {
	if (a -> rows != b -> rows || b -> rows != result -> rows) {
		return DIM_MISMATCH;
	}
	if (a -> cols != b -> cols || b -> cols != result -> cols) {
		return DIM_MISMATCH;
	}
	for (size_t item = 0; item < result -> rows * result -> cols; item++) {
		result -> data[item] = a -> data[item] * b -> data[item];
	}
	return OP_SUCCESS;
}

void matrix_scale(const Matrix *matrix, Matrix *result, float scalar) {
	for (size_t index = 0; index < matrix -> rows * matrix -> cols; index++) {
		result -> data[index] = matrix -> data[index] * scalar;
	}
}

void matrix_replace(Matrix *dest, const Matrix *src) {
	for (size_t index = 0; index < dest -> rows * dest -> cols; index++) {
		dest -> data[index] = src -> data[index];
	}
}
