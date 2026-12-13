#include "c_ai.h"
#include <stdio.h>
#include <assert.h>

int main(void) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(2, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(2, 6, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(6, 1, act_linear, false, &st)) == CAI_OK);

    DenseLayer *l0 = mlp->layers[0];
    DenseLayer *l1 = mlp->layers[1];
    for (size_t i = 0; i < l0->weights->rows * l0->weights->cols; ++i)
        l0->weights->data[i] = 0.12f * (float)(((int)(i % 5)) - 2) + 0.04f;
    for (size_t i = 0; i < l1->weights->rows * l1->weights->cols; ++i)
        l1->weights->data[i] = 0.15f * (float)(((int)(i % 3)) - 1) + 0.05f;

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 1.0f}, d2[2] = {1.0f, 0.0f}, d3[2] = {1.0f, 1.0f};
    float t0[1] = {0.0f}, t1[1] = {1.0f}, t2[1] = {1.0f}, t3[1] = {0.0f};
    Vector x0 = {2, d0}, x1 = {2, d1}, x2 = {2, d2}, x3 = {2, d3};
    Vector y0 = {1, t0}, y1 = {1, t1}, y2 = {1, t2}, y3 = {1, t3};
    const Vector *xs[4] = {&x0, &x1, &x2, &x3};
    const Vector *ys[4] = {&y0, &y1, &y2, &y3};

    float start_loss = 0.0f, end_loss = 0.0f;
    assert(mlp_fit(mlp, xs, ys, 4, 1, 0.1f, &start_loss) == CAI_OK);
    assert(mlp_fit(mlp, xs, ys, 4, 1499, 0.1f, &end_loss) == CAI_OK);
    assert(end_loss < start_loss);

    printf("[PASS] Dataset epoch training (loss: %.6f -> %.6f)\n", (double)start_loss, (double)end_loss);
    mlp_free(mlp);
    return 0;
}
