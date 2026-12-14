#include "c_ai.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

static bool run_xor_for_seed(unsigned int seed, float *out_start, float *out_end, float *out_max_err) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(2, &st);
    if (!mlp || st != CAI_OK) {
        mlp_free(mlp);
        return false;
    }

    DenseLayer *h = dense_create(2, 8, act_tanh, false, &st);
    DenseLayer *o = dense_create(8, 1, act_sigmoid, false, &st);
    if (!h || !o || mlp_set_layer(mlp, 0, h) != CAI_OK || mlp_set_layer(mlp, 1, o) != CAI_OK) {
        dense_free(h);
        dense_free(o);
        mlp_free(mlp);
        return false;
    }

    float raw_x[4][2] = {
        {0.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 0.0f},
        {1.0f, 1.0f}
    };
    float raw_y[4][1] = {
        {0.0f},
        {1.0f},
        {1.0f},
        {0.0f}
    };

    Vector *x_vec[4] = {NULL, NULL, NULL, NULL};
    Vector *y_vec[4] = {NULL, NULL, NULL, NULL};
    for (int i = 0; i < 4; ++i) {
        x_vec[i] = vec_create(2);
        y_vec[i] = vec_create(1);
        if (!x_vec[i] || !y_vec[i]) {
            for (int k = 0; k < 4; ++k) {
                vec_free(x_vec[k]);
                vec_free(y_vec[k]);
            }
            mlp_free(mlp);
            return false;
        }
        x_vec[i]->data[0] = raw_x[i][0];
        x_vec[i]->data[1] = raw_x[i][1];
        y_vec[i]->data[0] = raw_y[i][0];
    }

    const Vector *xs[4] = { x_vec[0], x_vec[1], x_vec[2], x_vec[3] };
    const Vector *ys[4] = { y_vec[0], y_vec[1], y_vec[2], y_vec[3] };

    unsigned int shuf_seed = seed;
    float l_start = 0.0f, l_end = 0.0f;
    float lr = 0.25f;

    bool ok_fit = (mlp_fit(mlp, xs, ys, 4, 1, lr, true, &shuf_seed, &l_start) == CAI_OK) &&
                  (mlp_fit(mlp, xs, ys, 4, 7999, lr, true, &shuf_seed, &l_end) == CAI_OK);

    bool ok = false;
    float max_err = 0.0f;

    if (ok_fit && isfinite(l_start) && isfinite(l_end) && (l_end < l_start)) {
        ok = true;
        for (int i = 0; i < 4; ++i) {
            Vector *pred = mlp_forward(mlp, xs[i], &st);
            if (!pred || st != CAI_OK || !isfinite(pred->data[0])) {
                vec_free(pred);
                ok = false;
                break;
            }
            float err = fabsf(pred->data[0] - ys[i]->data[0]);
            if (err > max_err) {
                max_err = err;
            }
            vec_free(pred);
        }
        if (ok && max_err >= 0.10f) {
            ok = false;
        }
    }

    for (int i = 0; i < 4; ++i) {
        vec_free(x_vec[i]);
        vec_free(y_vec[i]);
    }
    mlp_free(mlp);

    if (out_start) *out_start = l_start;
    if (out_end) *out_end = l_end;
    if (out_max_err) *out_max_err = max_err;
    return ok;
}

int main(void) {
    const unsigned int seeds[] = { 1u, 7u, 42u, 1337u, 2026u };
    const size_t n_seeds = sizeof(seeds) / sizeof(seeds[0]);
    size_t passed = 0;

    printf("=== XOR Multi-Seed Accuracy Check ===\n");
    for (size_t i = 0; i < n_seeds; ++i) {
        float l0 = 0.0f, l1 = 0.0f, max_err = 0.0f;
        bool ok = run_xor_for_seed(seeds[i], &l0, &l1, &max_err);
        if (ok) {
            passed++;
        }
        printf("seed=%-5u | loss: %.6f -> %.6f | max_err=%.4f | %s\n",
               seeds[i], (double)l0, (double)l1, (double)max_err,
               ok ? "PASS (<0.10)" : "WEAK/STUCK");
    }

    printf("Summary: %zu/%zu seeds passed with max_err < 0.10\n", passed, n_seeds);
    return (passed == n_seeds) ? 0 : 1;
}
