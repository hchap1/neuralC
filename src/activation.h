#ifndef ACTIVATION_H
#define ACTIVATION_H

#include <math.h>

float sigmoid(float x);
float sigmoid_derivative_raw(float raw_x);
float sigmoid_derivative_sig(float sig_x);

#endif
