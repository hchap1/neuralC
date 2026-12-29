#ifndef MATRIX_H
#define MATRIX_H

#include <stdlib.h>

typedef enum {
	OP_SUCCESS,
	DIM_MISMATCH,
} MatrixResult;

typedef struct {
	size_t rows;
	size_t cols;
	float *data;
} Matrix;

Matrix matrix_zero(size_t rows, size_t cols);
Matrix matrix_from_array(size_t rows, size_t cols, float array[]);
void matrix_map(Matrix *matrix, float (*f)(float));
MatrixResult matrix_multiply(const Matrix *a, const Matrix *b, Matrix *result);
void matrix_free(Matrix *matrix);
void matrix_printf(const Matrix *matrix);
void matrix_rand(Matrix *matrix);
MatrixResult matrix_add(const Matrix *a, const Matrix *b, Matrix *result);
Matrix matrix_transpose(const Matrix *matrix);
MatrixResult matrix_hadamard(const Matrix *a, const Matrix *b, Matrix *result);
void matrix_scale(const Matrix *matrix, Matrix *result, float scalar);
void matrix_replace(Matrix *dest, const Matrix *src);

#endif
