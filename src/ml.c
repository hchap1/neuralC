#include "ml.h"
#include "matrix.h"
#include <stddef.h>

size_t layer_in(const Layer *layer) {
	return layer -> weights.cols;
}

size_t layer_out(const Layer *layer) {
	return layer -> biases.rows;
}

Layer layer_rand_init(size_t in, size_t out, float (*act)(float), float (*act_der)(float)) {
	Matrix weights = matrix_zero(out, in);
	Matrix biases = matrix_zero(out, 1);
	matrix_rand(&weights);
	matrix_rand(&biases);
	return (Layer){weights, biases, act, act_der};
}

void layer_feedforward(Layer *layer, Matrix *input, Matrix *result) {
	matrix_multiply(&layer -> weights, input, result);
	matrix_add(&layer -> biases, result, result);
	matrix_map(result, layer -> activation);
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

void backprop(Layer layers[], size_t layer_count, Matrix *input, Matrix *output, float (*loss)(Matrix *pred, Matrix *true), float(*loss_deriv)(Matrix *pred, Matrix *true), float lr) {

	// feedforward and record the output of each layer
	Matrix outputs[layer_count];
	
	for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
		Matrix *layer_in;
		if (layer_idx == 0) {
			layer_in = input;
		} else {
			layer_in = &outputs[layer_idx - 1];
		}
		outputs[layer_idx] = layer_alloc_feedforward(&layers[layer_idx], layer_in);
	}
}
