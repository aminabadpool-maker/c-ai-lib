#include "c_ai.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static unsigned int rng_next(unsigned int *state) {
    unsigned int x = (state && *state != 0u) ? *state : 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    if (state) *state = x;
    return x;
}

static float rng_float(unsigned int *state, float lo, float hi) {
    double u = (double)rng_next(state) / 4294967295.0;
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static double elapsed_sec(struct timespec start, struct timespec end) {
    return (double)(end.tv_sec - start.tv_sec) +
           (double)(end.tv_nsec - start.tv_nsec) * 1e-9;
}

static void test_saturation_and_high_momentum(void) {
    CaiStatus st = CAI_OK;
    unsigned int seed = 0x517CC1B7u;
    unsigned int shuf = 0x243F6A88u;

    const size_t n_samples = 128;
    const size_t epochs = 250;
    const size_t in_dim = 12;
    const size_t out_dim = 3;

    Vector **xs = (Vector**)calloc(n_samples, sizeof(Vector*));
    Vector **ys = (Vector**)calloc(n_samples, sizeof(Vector*));
    assert(xs && ys);

    for (size_t i = 0; i < n_samples; ++i) {
        xs[i] = vec_create(in_dim);
        ys[i] = vec_create(out_dim);
        assert(xs[i] && ys[i]);

        for (size_t j = 0; j < in_dim; ++j) {
            xs[i]->data[j] = rng_float(&seed, -2.5f, 2.5f);
        }
        ys[i]->data[0] = 0.5f * tanhf(0.8f * xs[i]->data[0]) - 0.3f * xs[i]->data[1];
        ys[i]->data[1] = -0.4f * xs[i]->data[2] + 0.6f * tanhf(xs[i]->data[3]);
        ys[i]->data[2] = 0.25f * xs[i]->data[4] - 0.25f * xs[i]->data[5] + 0.1f;
    }

    MLP *mlp = mlp_create(3, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(in_dim, 48, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(48, 24, act_leaky_relu, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 2, dense_create(24, out_dim, act_linear, false, &st)) == CAI_OK);

    for (size_t l = 0; l < mlp->num_layers; ++l) {
        DenseLayer *layer = mlp->layers[l];
        size_t nw = layer->weights->rows * layer->weights->cols;
        for (size_t k = 0; k < nw; ++k) {
            layer->weights->data[k] = rng_float(&seed, -0.08f, 0.08f);
        }
        for (size_t b = 0; b < layer->bias->size; ++b) {
            layer->bias->data[b] = 0.0f;
        }
    }

    float loss_init = 0.0f;
    float loss_final = 0.0f;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    assert(mlp_fit_momentum(mlp, (const Vector * const *)xs, (const Vector * const *)ys,
                            n_samples, 1, 0.015f, 0.85f, true, &shuf, &loss_init) == CAI_OK);
    assert(mlp_fit_momentum(mlp, (const Vector * const *)xs, (const Vector * const *)ys,
                            n_samples, epochs - 1, 0.015f, 0.85f, true, &shuf, &loss_final) == CAI_OK);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = elapsed_sec(t0, t1);
    double steps = (double)n_samples * (double)epochs;
    double rate = (dt > 0.0) ? (steps / dt) : 0.0;

    assert(isfinite(loss_init) && isfinite(loss_final));
    assert(loss_final < loss_init);

    printf("[STRESS 1/2] Tanh saturation + momentum=0.85: loss %.6f -> %.6f | %.0f steps/s (%.3f s)\n",
           (double)loss_init, (double)loss_final, rate, dt);

    for (size_t i = 0; i < n_samples; ++i) {
        vec_free(xs[i]);
        vec_free(ys[i]);
    }
    free(xs);
    free(ys);
    mlp_free(mlp);
}

static void test_repeated_save_load_stress(void) {
    CaiStatus st = CAI_OK;
    const char *path = "stress_model.cai";
    const int rounds = 50;

    MLP *mlp = mlp_create(2, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(16, 32, act_leaky_relu, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(32, 8, act_linear, false, &st)) == CAI_OK);

    for (size_t l = 0; l < mlp->num_layers; ++l) {
        DenseLayer *layer = mlp->layers[l];
        for (size_t k = 0; k < layer->weights->rows * layer->weights->cols; ++k) {
            layer->weights->data[k] = 0.01f * (float)((int)(k % 7) - 3);
        }
        for (size_t b = 0; b < layer->bias->size; ++b) {
            layer->bias->data[b] = 0.02f * (float)(b % 4);
        }
    }

    float xd[16];
    for (size_t j = 0; j < 16; ++j) xd[j] = 0.1f * (float)((int)(j % 5) - 2);
    Vector vx = {16, xd};

    for (int r = 0; r < rounds; ++r) {
        assert(mlp_save(mlp, path) == CAI_OK);
        CaiStatus lst = CAI_OK;
        MLP *reloaded = mlp_load(path, &lst);
        assert(reloaded && lst == CAI_OK);

        CaiStatus fst = CAI_OK;
        Vector *out_a = mlp_forward(mlp, &vx, &fst);
        assert(out_a && fst == CAI_OK && out_a->size == 8);
        Vector *out_b = mlp_forward(reloaded, &vx, &fst);
        assert(out_b && fst == CAI_OK && out_b->size == 8);

        for (size_t o = 0; o < 8; ++o) {
            assert(fabsf(out_a->data[o] - out_b->data[o]) < 1e-6f);
        }

        vec_free(out_b);
        vec_free(out_a);
        mlp_free(reloaded);
    }

    remove(path);
    mlp_free(mlp);
    printf("[STRESS 2/2] %d repeated save/load/forward cycles: OK\n", rounds);
}

int main(void) {
    test_saturation_and_high_momentum();
    test_repeated_save_load_stress();
    printf("[ALL STRESS TESTS PASSED]\n");
    return 0;
}
