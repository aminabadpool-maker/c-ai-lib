#include "c_ai.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

static void test_null_and_dimension_guards(void) {
    CaiStatus st = CAI_OK;

    assert(vec_create(0) == NULL);
    assert(mat_create(0, 3) == NULL);
    assert(mat_create(3, 0) == NULL);
    assert(mat_create(SIZE_MAX / 2 + 1, 4) == NULL);

    assert(mat_vec_mul(NULL, NULL, &st) == NULL && st == CAI_ERR_NULL);

    Matrix *m = mat_create(2, 3);
    Vector *bad_v = vec_create(4);
    assert(mat_vec_mul(m, bad_v, &st) == NULL && st == CAI_ERR_DIM);

    assert(dense_create(0, 2, act_relu, false, &st) == NULL && st == CAI_ERR_DIM);
    assert(dense_create(2, 0, act_relu, false, &st) == NULL && st == CAI_ERR_DIM);

    vec_free(bad_v);
    mat_free(m);
    printf("[PASS] Null and dimension guards\n");
}

static void test_non_finite_rejection(void) {
    CaiStatus st = CAI_OK;
    Vector *x = vec_create(2);
    x->data[0] = NAN;
    x->data[1] = 1.0f;

    DenseLayer *layer = dense_create(2, 2, act_relu, false, &st);
    assert(layer != NULL && st == CAI_OK);

    assert(dense_forward(layer, x, &st) == NULL && st == CAI_ERR_NONFINITE);

    x->data[0] = INFINITY;
    assert(dense_forward(layer, x, &st) == NULL && st == CAI_ERR_NONFINITE);

    dense_free(layer);
    vec_free(x);
    printf("[PASS] NaN and Inf rejection\n");
}

static void test_softmax_numerical_stability(void) {
    Vector *logits = vec_create(3);
    logits->data[0] = 1000.0f;
    logits->data[1] = 1001.0f;
    logits->data[2] = 999.0f;

    CaiStatus st = vec_softmax(logits);
    assert(st == CAI_OK);
    assert(vec_is_finite(logits));

    double sum = 0.0;
    for (size_t i = 0; i < logits->size; ++i) {
        assert(logits->data[i] >= 0.0f && logits->data[i] <= 1.0f);
        sum += (double)logits->data[i];
    }
    assert(fabs(sum - 1.0) < 1e-5);
    assert(logits->data[1] > logits->data[0] && logits->data[0] > logits->data[2]);

    vec_free(logits);
    printf("[PASS] Softmax stability with large logits\n");
}

static void test_mlp_pipeline_and_stress_loop(void) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(3, &st);
    assert(mlp != NULL && st == CAI_OK);

    DenseLayer *l1 = dense_create(4, 8, act_leaky_relu, false, &st);
    DenseLayer *l2 = dense_create(8, 5, act_tanh, false, &st);
    DenseLayer *l3 = dense_create(5, 3, act_linear, true, &st);
    assert(l1 && l2 && l3);

    assert(mlp_set_layer(mlp, 0, l1) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, l2) == CAI_OK);
    assert(mlp_set_layer(mlp, 2, l3) == CAI_OK);

    Vector *in = vec_create(4);
    in->data[0] = -10.0f;
    in->data[1] = 3.5f;
    in->data[2] = 0.0f;
    in->data[3] = 7.25f;

    /* تست تکرارشونده برای اطمینان از عدم نشت یا خرابی حافظه */
    for (int iter = 0; iter < 500; ++iter) {
        Vector *out = mlp_forward(mlp, in, &st);
        assert(out != NULL && st == CAI_OK && out->size == 3);
        double prob_sum = 0.0;
        for (size_t i = 0; i < out->size; ++i) {
            assert(isfinite(out->data[i]));
            prob_sum += (double)out->data[i];
        }
        assert(fabs(prob_sum - 1.0) < 1e-4);
        vec_free(out);
    }

    vec_free(in);
    mlp_free(mlp);
    printf("[PASS] MLP 3-layer forward and 500-iteration stress test\n");
}

int main(void) {
    test_null_and_dimension_guards();
    test_non_finite_rejection();
    test_softmax_numerical_stability();
    test_mlp_pipeline_and_stress_loop();
    printf("ALL BRUTAL TESTS PASSED.\n");
    return 0;
}
