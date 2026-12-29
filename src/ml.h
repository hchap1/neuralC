#ifndef ML_H
#define ML_H

#include "matrix.h"
#include <stddef.h>

typedef struct {
	Matrix weights;
	Matrix biases;
} Layer;

size_t layer_in(const Layer *layer);
size_t layer_out(const Layer *layer);
Layer layer_rand_init(size_t in, size_t out);
void layer_feedforward(Layer *layer, Matrix *input, Matrix *result);
Matrix layer_alloc_feedforward(Layer *layer, Matrix *input);
void layer_free(Layer *layer);

#endif
