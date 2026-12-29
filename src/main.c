#include "activation.h"
#include "matrix.h"
#include "ml.h"
#include <stddef.h>
#include <stdio.h>
#include <time.h>

float binary_loss(Matrix *pred, Matrix *true) {
	float total = 0.0f;
	for (size_t index = 0; index < pred -> rows; index++) {
		total += powf(true -> data[index] - pred -> data[index], 2.0f);
	}
	return total / (float)(true -> rows);
}

Matrix binary_loss_derivative(Matrix *pred, Matrix *true) {
	Matrix derivative = matrix_zero(true -> rows, 1);
	matrix_replace(&derivative, true);
	matrix_scale(&derivative, &derivative, -1.0f);
	matrix_add(&derivative, pred, &derivative);
	matrix_scale(&derivative, &derivative, 2.0f);
	return derivative;
}

int main() {
	srand((unsigned)time(NULL));
	Layer layers[2] = {
		layer_rand_init(2, 2, sigmoid, sigmoid_derivative_sig),
		layer_rand_init(2, 1, sigmoid, sigmoid_derivative_sig)
	};

	Matrix inputs[4] = {
		matrix_from_array(2, 1, (float[]){0, 0}),
		matrix_from_array(2, 1, (float[]){0, 1}),
		matrix_from_array(2, 1, (float[]){1, 0}),
		matrix_from_array(2, 1, (float[]){1, 1}),
	};

	Matrix outputs[4] = {
		matrix_from_array(1, 1, (float[]){0}),
		matrix_from_array(1, 1, (float[]){1}),
		matrix_from_array(1, 1, (float[]){1}),
		matrix_from_array(1, 1, (float[]){0}),
	};

	float lr = 0.01f;

	for (size_t epoch = 0; epoch <= 1000000; epoch++) {
		
		// backprop for each input/output
		for (size_t idx = 0; idx < 4; idx++) {
			backprop(layers, 2, &inputs[idx], &outputs[idx], binary_loss_derivative, lr);
		}

		float loss = 0;
		for (size_t idx = 0; idx < 4; idx++) {
			Matrix result = matrix_zero(1, 1);
			feedforward(layers, 2, &inputs[idx], &result);
			loss += binary_loss(&result, &outputs[idx]);
			matrix_free(&result);
		}

		if (epoch % 1000 == 0) {
			printf("EPOCH %zu. LOSS => %f\n", epoch, loss);
		}
	}

	for (size_t idx = 0; idx < 4; idx++) {
		matrix_free(&inputs[idx]);
		matrix_free(&outputs[idx]);
	}

	for (size_t idx = 0; idx < 2; idx++) {
		layer_free(&layers[idx]);
	}
	
	return 0;
}
