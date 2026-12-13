#include "c_ai.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

static void test_backprop_convergence(void) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(2, &st);
    assert(mlp != NULL && st == CAI_OK);

    DenseLayer *h1 = dense_create(2, 4, act_tanh, false, &st);
    DenseLayer *out_l = dense_create(4, 1, act_linear, false, &st);
    assert(h1 != NULL && out_l != NULL);

    /* مقداردهی اولیه غیرمتقارن و کوچک برای جلوگیری از تقارن کامل نورون‌ها */
    for (size_t i = 0; i < h1->weights->rows * h1->weights->cols; ++i) {
        h1->weights->data[i] = 0.05f * (float)(((int)(i % 5)) - 2) + 0.03f;
    }
    for (size_t i = 0; i < out_l->weights->rows * out_l->weights->cols; ++i) {
        out_l->weights->data[i] = 0.08f * (float)(((int)(i % 3)) - 1) + 0.05f;
    }

    assert(mlp_set_layer(mlp, 0, h1) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, out_l) == CAI_OK);

    Vector *x = vec_create(2);
    Vector *y = vec_create(1);
    assert(x != NULL && y != NULL);
    x->data[0] = 1.0f;
    x->data[1] = -0.5f;
    y->data[0] = 0.75f;

    float initial_loss = 0.0f;
    float final_loss = 0.0f;

    for (int step = 0; step < 300; ++step) {
        float loss = 0.0f;
        CaiStatus tr_st = mlp_train_step(mlp, x, y, 0.05f, &loss);
        assert(tr_st == CAI_OK && isfinite(loss));
        if (step == 0) initial_loss = loss;
        if (step == 299) final_loss = loss;
    }

    assert(final_loss < initial_loss);

    Vector *pred = mlp_forward(mlp, x, &st);
    assert(pred != NULL && st == CAI_OK && vec_is_finite(pred));
    assert(fabs((double)pred->data[0] - 0.75) < 0.05);

    vec_free(pred);
    vec_free(y);
    vec_free(x);
    mlp_free(mlp);

    printf("[PASS] Backpropagation SGD training (loss: %.6f -> %.6f)\n", initial_loss, final_loss);
}

static void test_train_step_guards(void) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(1, &st);
    DenseLayer *l = dense_create(2, 1, act_relu, false, &st);
    assert(mlp && l);
    assert(mlp_set_layer(mlp, 0, l) == CAI_OK);

    Vector *x = vec_create(2);
    Vector *y = vec_create(1);
    assert(x && y);
    x->data[0] = 1.0f; x->data[1] = 2.0f;
    y->data[0] = 1.0f;

    assert(mlp_train_step(NULL, x, y, 0.01f, NULL) == CAI_ERR_NULL);
    assert(mlp_train_step(mlp, x, y, -0.01f, NULL) == CAI_ERR_INVALID_ARG);
    assert(mlp_train_step(mlp, x, y, NAN, NULL) == CAI_ERR_INVALID_ARG);

    x->data[0] = INFINITY;
    assert(mlp_train_step(mlp, x, y, 0.01f, NULL) == CAI_ERR_NONFINITE);

    vec_free(y);
    vec_free(x);
    mlp_free(mlp);
    printf("[PASS] Backpropagation input and learning-rate guards\n");
}

int main(void) {
    test_train_step_guards();
    test_backprop_convergence();
    printf("ALL BACKPROP & CORE TESTS PASSED.\n");
    return 0;
}
