#include "activation.h"

float sigmoid(float x) {
	return 1.0f / (1.0f + exp(-x));
}

float sigmoid_derivative_raw(float raw_x) {
	float sig_x = sigmoid(raw_x);
	return sigmoid_derivative_sig(sig_x);
}

float sigmoid_derivative_sig(float sig_x) {
	return sig_x * (1.0f - sig_x);
}
