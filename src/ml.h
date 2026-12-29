#ifndef ML_H
#define ML_H

#include "matrix.h"
#include <stddef.h>

typedef struct {
	Matrix weights;
	Matrix biases;
	float (*activation)(float x);
	float (*activation_derivative)(float x);
} Layer;

size_t layer_in(const Layer *layer);
size_t layer_out(const Layer *layer);
Layer layer_rand_init(size_t in, size_t out, float (*act)(float), float (*act_der)(float));
void layer_feedforward(Layer *layer, Matrix *input, Matrix *result);
Matrix layer_alloc_feedforward(Layer *layer, Matrix *input);
void layer_free(Layer *layer);
void feedforward(Layer layers[], size_t layer_count, Matrix *input, Matrix *result);
void backprop(Layer layers[], size_t layer_count, Matrix *input, Matrix *output, Matrix(*loss_deriv)(Matrix *pred, Matrix *true), float lr);

#endif
