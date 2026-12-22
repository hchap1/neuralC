#include "matrix.h"

int main() {
	Matrix matrix = matrix_zero(5, 5);
	matrix_free(matrix);
	return 0;
}
