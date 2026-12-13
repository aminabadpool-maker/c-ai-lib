#include "c_ai.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <time.h>

static void test_heavy_deep_mlp(void) {
    CaiStatus st = CAI_OK;
    const size_t num_layers = 12;
    const size_t dim = 64;

    MLP *mlp = mlp_create(num_layers, &st);
    assert(mlp != NULL && st == CAI_OK);

    for (size_t i = 0; i < num_layers; ++i) {
        bool is_last = (i == num_layers - 1);
        float (*act)(float) = act_tanh;

        if (i % 4 == 0) act = act_leaky_relu;
        else if (i % 4 == 1) act = act_relu;
        else if (i % 4 == 2) act = act_sigmoid;
        else act = is_last ? act_linear : act_tanh;

        DenseLayer *layer = dense_create(dim, dim, act, is_last, &st);
        assert(layer != NULL && st == CAI_OK);

        /* وزن‌های متنوع و کنترل‌شده تا خروجی منفجر نشود ولی غیرهمگن باشد */
        for (size_t r = 0; r < layer->weights->rows; ++r) {
            for (size_t c = 0; c < layer->weights->cols; ++c) {
                float sign = ((r + c + i) % 2 == 0) ? 1.0f : -1.0f;
                float mag = 0.02f * (float)(((r * 7 + c * 3 + i) % 9) + 1);
                layer->weights->data[r * layer->weights->cols + c] = sign * mag;
            }
        }
        for (size_t b = 0; b < layer->bias->size; ++b) {
            layer->bias->data[b] = 0.01f * (float)((int)(b % 5) - 2);
        }

        assert(mlp_set_layer(mlp, i, layer) == CAI_OK);
    }

    Vector *input = vec_create(dim);
    assert(input != NULL);
    for (size_t i = 0; i < dim; ++i) {
        input->data[i] = (i % 2 == 0) ? (0.5f * (float)(i + 1)) : (-0.5f * (float)(i + 1));
    }

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    const int iterations = 250;
    for (int iter = 0; iter < iterations; ++iter) {
        Vector *out = mlp_forward(mlp, input, &st);
        assert(out != NULL && st == CAI_OK && out->size == dim);
        assert(vec_is_finite(out));

        double prob_sum = 0.0;
        for (size_t i = 0; i < out->size; ++i) {
            assert(out->data[i] >= 0.0f && out->data[i] <= 1.0f);
            prob_sum += (double)out->data[i];
        }
        assert(fabs(prob_sum - 1.0) < 1e-3);
        vec_free(out);
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double elapsed_ms = (double)(t_end.tv_sec - t_start.tv_sec) * 1000.0 +
                        (double)(t_end.tv_nsec - t_start.tv_nsec) / 1e6;

    vec_free(input);
    mlp_free(mlp);
    printf("[PASS] Heavy 12-layer (64x64) MLP x %d runs in %.2f ms\n", iterations, elapsed_ms);
}

static void test_large_matrix_multiplication(void) {
    CaiStatus st = CAI_OK;
    const size_t m_dim = 128;
    const size_t k_dim = 128;
    const size_t n_dim = 128;

    Matrix *a = mat_create(m_dim, k_dim);
    Matrix *b = mat_create(k_dim, n_dim);
    assert(a != NULL && b != NULL);

    assert(mat_fill(a, 0.05f) == CAI_OK);
    assert(mat_fill(b, -0.02f) == CAI_OK);

    Matrix *c = mat_mul(a, b, &st);
    assert(c != NULL && st == CAI_OK);
    assert(c->rows == m_dim && c->cols == n_dim);
    assert(mat_is_finite(c));

    /* مقدار مورد انتظار هر درایه: 128 * (0.05 * -0.02) = 128 * -0.001 = -0.128 */
    assert(fabs((double)c->data[0] - (-0.128)) < 1e-4);
    assert(fabs((double)c->data[m_dim * n_dim - 1] - (-0.128)) < 1e-4);

    mat_free(c);
    mat_free(b);
    mat_free(a);
    printf("[PASS] Large 128x128 matrix multiplication\n");
}

static void test_extreme_values_and_corrupted_inputs(void) {
    CaiStatus st = CAI_OK;

    /* مقادیر بسیار بزرگ و بسیار کوچک در Softmax */
    Vector *extreme = vec_create(4);
    assert(extreme != NULL);
    extreme->data[0] = 1e20f;
    extreme->data[1] = 1e20f + 1.0f;
    extreme->data[2] = -1e20f;
    extreme->data[3] = 0.0f;

    assert(vec_softmax(extreme) == CAI_OK);
    assert(vec_is_finite(extreme));
    double sum = 0.0;
    for (size_t i = 0; i < extreme->size; ++i) {
        sum += (double)extreme->data[i];
    }
    assert(fabs(sum - 1.0) < 1e-4);
    vec_free(extreme);

    /* ورودی خراب بعد از ساخت معتبر */
    DenseLayer *layer = dense_create(3, 2, act_sigmoid, false, &st);
    assert(layer != NULL && st == CAI_OK);

    Vector *corrupt = vec_create(3);
    assert(corrupt != NULL);
    corrupt->data[0] = 1.0f;
    corrupt->data[1] = 2.0f;
    corrupt->data[2] = 3.0f;

    Vector *ok_out = dense_forward(layer, corrupt, &st);
    assert(ok_out != NULL && st == CAI_OK);
    vec_free(ok_out);

    /* تزریق NaN به وزن لایه در میانه کار */
    layer->weights->data[0] = NAN;
    assert(dense_forward(layer, corrupt, &st) == NULL && st == CAI_ERR_NONFINITE);

    vec_free(corrupt);
    dense_free(layer);
    printf("[PASS] Extreme values and mid-run corruption guards\n");
}

int main(void) {
    test_heavy_deep_mlp();
    test_large_matrix_multiplication();
    test_extreme_values_and_corrupted_inputs();
    printf("ALL HEAVY TESTS PASSED.\n");
    return 0;
}
