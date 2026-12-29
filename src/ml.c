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

void feedforward(Layer layers[], size_t layer_count, Matrix *input, Matrix *result) {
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

	matrix_replace(result, &outputs[layer_count - 1]);

	for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
		matrix_free(&outputs[layer_idx]);
	}
}

void backprop(Layer layers[], size_t layer_count, Matrix *input, Matrix *output, Matrix(*loss_deriv)(Matrix *pred, Matrix *true), float lr) {

	// feedforward and record the output of each layer
	Matrix outputs[layer_count];
	Matrix deltas[layer_count];
	Matrix weight_derivatives[layer_count];
	
	for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
		Matrix *layer_in;
		if (layer_idx == 0) {
			layer_in = input;
		} else {
			layer_in = &outputs[layer_idx - 1];
		}
		outputs[layer_idx] = layer_alloc_feedforward(&layers[layer_idx], layer_in);
	}

	// first layer
	deltas[layer_count - 1] = loss_deriv(&outputs[layer_count - 1], output);
	matrix_map(&outputs[layer_count - 1], layers[layer_count - 1].activation_derivative);
	matrix_hadamard(&deltas[layer_count - 1], &outputs[layer_count - 1], &deltas[layer_count - 1]);

	weight_derivatives[layer_count - 1] = matrix_zero(layers[layer_count - 1].weights.rows, layers[layer_count - 1].weights.cols);
	// TODO this breaks for 1 layer networks
	Matrix tr = matrix_transpose(&outputs[layer_count - 2]);
	matrix_multiply(&deltas[layer_count - 1], &tr, &weight_derivatives[layer_count - 1]);
	matrix_free(&tr);
	
	for (size_t layer_idx = 1; layer_idx < layer_count; layer_idx++) {
		size_t t_idx = layer_count - layer_idx - 1;
		Matrix *prev_delta = &deltas[t_idx + 1];

		// previous steps weights, transposed
		Matrix ptw = matrix_transpose(&layers[t_idx + 1].weights);
		Matrix res = matrix_zero(ptw.rows, prev_delta -> cols);
		matrix_multiply(&ptw, prev_delta, &res);
		matrix_free(&ptw);
		// TODO if the activation function doesn't support recomputation
		matrix_map(&outputs[t_idx], layers[t_idx].activation_derivative);
		matrix_hadamard(&res, &outputs[t_idx], &res);
		// bias grad
		deltas[t_idx] = res;
		// weights grad
		Matrix *layer_in;
		if (t_idx == 0) {
			layer_in = input;
		} else {
			layer_in = &outputs[t_idx - 1];
		}
		weight_derivatives[t_idx] = matrix_zero(layers[t_idx].weights.rows, layers[t_idx].weights.cols);
		Matrix tr = matrix_transpose(layer_in);
		matrix_multiply(&deltas[t_idx], &tr, &weight_derivatives[t_idx]);
		matrix_free(&tr);
	}
	
	for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
		matrix_scale(&weight_derivatives[layer_idx], &weight_derivatives[layer_idx], -lr);
		matrix_scale(&deltas[layer_idx], &deltas[layer_idx], -lr);
		matrix_add(&layers[layer_idx].weights, &weight_derivatives[layer_idx], &layers[layer_idx].weights);
		matrix_add(&layers[layer_idx].biases, &deltas[layer_idx], &layers[layer_idx].biases);
		matrix_free(&outputs[layer_idx]);
		matrix_free(&deltas[layer_idx]);
		matrix_free(&weight_derivatives[layer_idx]);
	}
}
