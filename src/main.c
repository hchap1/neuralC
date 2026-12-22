#include "matrix.h"

int main() {
	Matrix a = matrix_from_array(2, 2, (float[]){1.0f, 2.0f, 3.0f, 4.0f});
	Matrix b = matrix_from_array(2, 2, (float[]){1.0f, 2.0f, 3.0f, 4.0f});
	Matrix result = matrix_zero(a.rows, b.cols);

	matrix_multiply(&a, &b, &result);

	matrix_printf(&a);
	matrix_printf(&b);
	matrix_printf(&result);

	matrix_free(&a);
	matrix_free(&b);
	matrix_free(&result);
	return 0;
}
