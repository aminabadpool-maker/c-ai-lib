#include "c_ai.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static unsigned int xorshift32(unsigned int *state) {
    unsigned int x = (state && *state != 0u) ? *state : 0xA5A5A5A5u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    if (state) *state = x;
    return x;
}

static float rand_range(unsigned int *state, float lo, float hi) {
    double u = (double)xorshift32(state) / 4294967295.0;
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static double elapsed_seconds(struct timespec a, struct timespec b) {
    return (double)(b.tv_sec - a.tv_sec) +
           (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

static void challenge_1_heavy_mlp_training(void) {
    CaiStatus st = CAI_OK;
    unsigned int seed = 0x13572468u;
    unsigned int shuf = 0x87654321u;

    const size_t num_samples = 256;
    const size_t epochs = 300;
    const size_t in_dim = 24;
    const size_t h1_dim = 96;
    const size_t h2_dim = 48;
    const size_t out_dim = 4;

    Vector **xs = (Vector**)calloc(num_samples, sizeof(Vector*));
    Vector **ys = (Vector**)calloc(num_samples, sizeof(Vector*));
    assert(xs && ys);

    for (size_t i = 0; i < num_samples; ++i) {
        xs[i] = vec_create(in_dim);
        ys[i] = vec_create(out_dim);
        assert(xs[i] && ys[i]);

        for (size_t j = 0; j < in_dim; ++j) {
            xs[i]->data[j] = rand_range(&seed, -2.0f, 2.0f);
        }
        ys[i]->data[0] = 0.4f * tanhf(xs[i]->data[0] + 0.5f * xs[i]->data[1]) - 0.2f * xs[i]->data[2];
        ys[i]->data[1] = 0.3f * act_leaky_relu(xs[i]->data[3] - 0.4f * xs[i]->data[4]);
        ys[i]->data[2] = -0.35f * tanhf(0.7f * xs[i]->data[5]) + 0.2f * xs[i]->data[6];
        ys[i]->data[3] = 0.15f * (xs[i]->data[7] + xs[i]->data[8]) - 0.1f;
    }

    MLP *mlp = mlp_create(3, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(in_dim, h1_dim, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(h1_dim, h2_dim, act_leaky_relu, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 2, dense_create(h2_dim, out_dim, act_linear, false, &st)) == CAI_OK);

    for (size_t l = 0; l < mlp->num_layers; ++l) {
        DenseLayer *layer = mlp->layers[l];
        size_t w_total = layer->weights->rows * layer->weights->cols;
        for (size_t k = 0; k < w_total; ++k) {
            layer->weights->data[k] = rand_range(&seed, -0.06f, 0.06f);
        }
        assert(vec_fill(layer->bias, 0.0f) == CAI_OK);
    }

    float loss_start = 0.0f;
    float loss_end = 0.0f;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    assert(mlp_fit_momentum(mlp,
                            (const Vector * const *)xs,
                            (const Vector * const *)ys,
                            num_samples,
                            1,
                            0.01f,
                            0.90f,
                            true,
                            &shuf,
                            &loss_start) == CAI_OK);

    assert(mlp_fit_momentum(mlp,
                            (const Vector * const *)xs,
                            (const Vector * const *)ys,
                            num_samples,
                            epochs - 1,
                            0.01f,
                            0.90f,
                            true,
                            &shuf,
                            &loss_end) == CAI_OK);

    clock_gettime(CLOCK_MONOTONIC, &t1);

    double dt = elapsed_seconds(t0, t1);
    double total_steps = (double)num_samples * (double)epochs;
    double throughput = (dt > 0.0) ? (total_steps / dt) : 0.0;

    assert(isfinite(loss_start) && isfinite(loss_end));
    if (!(loss_end < loss_start)) {
        fprintf(stderr, "CHALLENGE WARNING: loss did not decrease (start=%.6f, end=%.6f)\n",
                (double)loss_start, (double)loss_end);
        assert(0);
    }

    printf("[CHALLENGE 1/4] Heavy 3-layer MLP (%zu samples x %zu epochs, mom=0.90): "
           "loss %.6f -> %.6f | %.0f steps/s in %.3f s\n",
           num_samples, epochs, (double)loss_start, (double)loss_end, throughput, dt);

    for (size_t i = 0; i < num_samples; ++i) {
        vec_free(xs[i]);
        vec_free(ys[i]);
    }
    free(xs);
    free(ys);
    mlp_free(mlp);
}

static void challenge_2_numerical_extremes(void) {
    /* ۱. Softmax با مقادیر یکسان */
    float eq_data[6] = {42.0f, 42.0f, 42.0f, 42.0f, 42.0f, 42.0f};
    Vector v_eq = {6, eq_data};
    assert(vec_softmax(&v_eq) == CAI_OK);
    assert(vec_is_finite(&v_eq));
    float sum_eq = 0.0f;
    for (size_t i = 0; i < v_eq.size; ++i) {
        sum_eq += v_eq.data[i];
        assert(fabsf(v_eq.data[i] - (1.0f / 6.0f)) < 1e-5f);
    }
    assert(fabsf(sum_eq - 1.0f) < 1e-5f);

    /* ۲. Softmax با مقادیر بزرگ برای بررسی پایداری عددی (جلوگیری از سرریز exp) */
    float big_data[4] = {1e4f, 1e4f + 1.0f, 1e4f - 2.0f, 1e4f - 5.0f};
    Vector v_big = {4, big_data};
    CaiStatus sm_st = vec_softmax(&v_big);
    if (sm_st == CAI_OK) {
        assert(vec_is_finite(&v_big));
        float s = 0.0f;
        for (size_t i = 0; i < v_big.size; ++i) s += v_big.data[i];
        assert(fabsf(s - 1.0f) < 1e-4f);
    }

    /* ۳. مقادیر بسیار کوچک (نزدیک به زیرریز float) */
    float tiny_data[4] = {1e-35f, -1e-35f, 2e-35f, 0.0f};
    Vector v_tiny = {4, tiny_data};
    assert(vec_is_finite(&v_tiny));
    assert(vec_apply_activation(&v_tiny, act_tanh) == CAI_OK);
    assert(vec_is_finite(&v_tiny));

    /* ۴. عدم تطابق ابعاد در ضرب ماتریس × بردار */
    CaiStatus mul_st = CAI_OK;
    Matrix *m = mat_create(5, 3);
    Vector *bad_v = vec_create(4);
    assert(m && bad_v);
    assert(mat_fill(m, 1.0f) == CAI_OK);
    assert(vec_fill(bad_v, 1.0f) == CAI_OK);
    Vector *res = mat_vec_mul(m, bad_v, &mul_st);
    assert(res == NULL && mul_st != CAI_OK);

    vec_free(bad_v);
    mat_free(m);
    printf("[CHALLENGE 2/4] Numerical extremes & dimension guard: OK\n");
}

static void challenge_3_alloc_free_churn(void) {
    const int iterations = 2000;
    for (int it = 0; it < iterations; ++it) {
        size_t r = (size_t)(it % 32) + 1;
        size_t c = (size_t)((it * 3) % 40) + 1;

        Matrix *a = mat_create(r, c);
        Matrix *b = mat_create(c, r);
        Vector *v = vec_create(c);
        assert(a && b && v);

        float fill_val = 0.01f * (float)((it % 11) - 5);
        assert(mat_fill(a, fill_val) == CAI_OK);
        assert(mat_fill(b, -fill_val) == CAI_OK);
        assert(vec_fill(v, 0.5f) == CAI_OK);

        CaiStatus st = CAI_OK;
        Matrix *ab = mat_mul(a, b, &st);
        assert(ab && st == CAI_OK && mat_is_finite(ab));

        Vector *mv = mat_vec_mul(a, v, &st);
        assert(mv && st == CAI_OK && vec_is_finite(mv));

        vec_free(mv);
        mat_free(ab);
        vec_free(v);
        mat_free(b);
        mat_free(a);
    }
    printf("[CHALLENGE 3/4] %d allocation/multiplication/free cycles: OK\n", iterations);
}

static void challenge_4_large_model_io_roundtrip(void) {
    CaiStatus st = CAI_OK;
    const char *path = "heavy_challenge_model.cai";
    const int cycles = 30;

    MLP *mlp = mlp_create(3, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(64, 128, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(128, 64, act_leaky_relu, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 2, dense_create(64, 10, act_linear, false, &st)) == CAI_OK);

    unsigned int seed = 0xCAFEBABEu;
    for (size_t l = 0; l < mlp->num_layers; ++l) {
        DenseLayer *layer = mlp->layers[l];
        size_t n = layer->weights->rows * layer->weights->cols;
        for (size_t k = 0; k < n; ++k) {
            layer->weights->data[k] = rand_range(&seed, -0.25f, 0.25f);
        }
        for (size_t b = 0; b < layer->bias->size; ++b) {
            layer->bias->data[b] = rand_range(&seed, -0.1f, 0.1f);
        }
    }

    Vector *x = vec_create(64);
    assert(x);
    for (size_t j = 0; j < 64; ++j) {
        x->data[j] = rand_range(&seed, -1.5f, 1.5f);
    }

    CaiStatus fst = CAI_OK;
    Vector *ref_out = mlp_forward(mlp, x, &fst);
    assert(ref_out && fst == CAI_OK && ref_out->size == 10);

    for (int c = 0; c < cycles; ++c) {
        assert(mlp_save(mlp, path) == CAI_OK);
        CaiStatus lst = CAI_OK;
        MLP *loaded = mlp_load(path, &lst);
        assert(loaded && lst == CAI_OK);

        for (size_t l = 0; l < loaded->num_layers; ++l) {
            assert(mat_is_finite(loaded->layers[l]->weights));
            assert(vec_is_finite(loaded->layers[l]->bias));
        }

        Vector *cur_out = mlp_forward(loaded, x, &fst);
        assert(cur_out && fst == CAI_OK && cur_out->size == 10);
        for (size_t o = 0; o < 10; ++o) {
            assert(fabsf(cur_out->data[o] - ref_out->data[o]) < 1e-5f);
        }

        vec_free(cur_out);
        mlp_free(loaded);
    }

    remove(path);
    vec_free(ref_out);
    vec_free(x);
    mlp_free(mlp);
    printf("[CHALLENGE 4/4] Large 3-layer model save/load x %d cycles: OK\n", cycles);
}

int main(void) {
    printf("=== STARTING HEAVY CHALLENGE SUITE ===\n");
    challenge_1_heavy_mlp_training();
    challenge_2_numerical_extremes();
    challenge_3_alloc_free_churn();
    challenge_4_large_model_io_roundtrip();
    printf("=== ALL HEAVY CHALLENGES PASSED ===\n");
    return 0;
}
