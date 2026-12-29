#include "ml.h"
#include "matrix.h"
#include <stddef.h>

size_t layer_in(const Layer *layer) {
	return layer -> weights.cols;
}

size_t layer_out(const Layer *layer) {
	return layer -> biases.rows;
}

Layer layer_rand_init(size_t in, size_t out) {
	Matrix weights = matrix_zero(out, in);
	Matrix biases = matrix_zero(out, 1);
	matrix_rand(&weights);
	matrix_rand(&biases);
	return (Layer){weights, biases};
}

void layer_feedforward(Layer *layer, Matrix *input, Matrix *result) {
	matrix_multiply(&layer -> weights, input, result);
	matrix_add(&layer -> biases, result, result);
}

Matrix layer_alloc_feedforward(Layer *layer, Matrix *input) {
	Matrix result = matrix_zero(layer_out(layer), 1);
	layer_feedforward(layer, input, &result);
	return result;
}

void layer_free(Layer *layer) {
	matrix_free(&layer -> weights);
	matrix_free(&layer -> biases);
}
