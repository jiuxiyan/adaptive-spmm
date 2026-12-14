// Thin wrapper for Apple's CPU SparseMultiply (macOS 10.13+).
#include <Accelerate/Accelerate.h>

extern "C" void apple_spmm(int m, int n, int width, long *offsets, int *columns,
                           float *values, float *b, float *c) {
    static_assert(sizeof(long) == 8 && sizeof(int) == 4, "unexpected index ABI");
    // CSC(A^T) has the same storage as CSR(A); similarly for B and C.
    SparseAttributes_t attr{};
    attr.kind = SparseOrdinary;
    attr.transpose = true;
    SparseMatrix_Float A{{n, m, offsets, columns, attr, 1}, values};
    DenseMatrix_Float B{width, n, width, attr, b};
    DenseMatrix_Float C{width, m, width, attr, c};
    SparseMultiply(A, B, C);
}
