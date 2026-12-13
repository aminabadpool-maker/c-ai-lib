#include "c_ai.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

static unsigned int lcg_u32(unsigned int *state) {
    unsigned int x = (state && *state != 0u) ? *state : 2166136261u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    if (state) *state = x;
    return x;
}

static float rand_range(unsigned int *state, float lo, float hi) {
    double u = (double)lcg_u32(state) / 4294967295.0;
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static void init_mlp_uniform(MLP *mlp, unsigned int *state, float w_bound, float b_bound) {
    for (size_t l = 0; l < mlp->num_layers; ++l) {
        DenseLayer *layer = mlp->layers[l];
        size_t w_count = layer->weights->rows * layer->weights->cols;
        for (size_t i = 0; i < w_count; ++i) {
            layer->weights->data[i] = rand_range(state, -w_bound, w_bound);
        }
        if (layer->bias && layer->bias->data) {
            for (size_t b = 0; b < layer->bias->size; ++b) {
                layer->bias->data[b] = rand_range(state, -b_bound, b_bound);
            }
        }
    }
}

static void test_xor_convergence(void) {
    CaiStatus st = CAI_OK;
    unsigned int w_seed = 404u;
    unsigned int shuf_seed = 808u;

    MLP *mlp = mlp_create(2, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(2, 8, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(8, 1, act_sigmoid, false, &st)) == CAI_OK);
    init_mlp_uniform(mlp, &w_seed, 0.8f, 0.2f);

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 1.0f}, d2[2] = {1.0f, 0.0f}, d3[2] = {1.0f, 1.0f};
    float t0[1] = {0.0f}, t1[1] = {1.0f}, t2[1] = {1.0f}, t3[1] = {0.0f};
    Vector x0 = {2, d0}, x1 = {2, d1}, x2 = {2, d2}, x3 = {2, d3};
    Vector y0 = {1, t0}, y1 = {1, t1}, y2 = {1, t2}, y3 = {1, t3};
    const Vector *xs[4] = {&x0, &x1, &x2, &x3};
    const Vector *ys[4] = {&y0, &y1, &y2, &y3};

    float l_start = 0.0f, l_end = 0.0f;
    assert(mlp_fit(mlp, xs, ys, 4, 1, 0.25f, true, &shuf_seed, &l_start) == CAI_OK);
    assert(mlp_fit(mlp, xs, ys, 4, 7999, 0.25f, true, &shuf_seed, &l_end) == CAI_OK);
    assert(isfinite(l_start) && isfinite(l_end));
    assert(l_end < l_start);

    printf("[1] XOR convergence (8000 epochs, shuffled): %.6f -> %.6f\n",
           (double)l_start, (double)l_end);
    for (int i = 0; i < 4; ++i) {
        Vector *pred = mlp_forward(mlp, xs[i], &st);
        assert(pred && st == CAI_OK && isfinite(pred->data[0]));
        printf("    in=(%.0f, %.0f) target=%.0f pred=%.4f\n",
               (double)xs[i]->data[0], (double)xs[i]->data[1],
               (double)ys[i]->data[0], (double)pred->data[0]);
        vec_free(pred);
    }

    mlp_free(mlp);
}

static void test_deep_multi_sample_stress_and_io(void) {
    CaiStatus st = CAI_OK;
    unsigned int seed = 9991u;
    unsigned int shuf_seed = 7773u;

    MLP *mlp = mlp_create(3, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(8, 32, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(32, 16, act_leaky_relu, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 2, dense_create(16, 4, act_linear, false, &st)) == CAI_OK);
    init_mlp_uniform(mlp, &seed, 0.15f, 0.02f);

    const size_t n_samples = 64;
    Vector **xs = (Vector**)calloc(n_samples, sizeof(Vector*));
    Vector **ys = (Vector**)calloc(n_samples, sizeof(Vector*));
    assert(xs && ys);

    for (size_t n = 0; n < n_samples; ++n) {
        xs[n] = vec_create(8);
        ys[n] = vec_create(4);
        assert(xs[n] && ys[n]);
        for (size_t j = 0; j < 8; ++j) xs[n]->data[j] = rand_range(&seed, -1.0f, 1.0f);
        ys[n]->data[0] = 0.5f * xs[n]->data[0] - 0.3f * xs[n]->data[1];
        ys[n]->data[1] = 0.4f * xs[n]->data[2] + 0.2f * xs[n]->data[3];
        ys[n]->data[2] = -0.25f * xs[n]->data[4] + 0.6f * xs[n]->data[5];
        ys[n]->data[3] = 0.35f * xs[n]->data[6] - 0.45f * xs[n]->data[7];
    }

    float l1 = 0.0f, l2 = 0.0f;
    assert(mlp_fit(mlp, (const Vector * const *)xs, (const Vector * const *)ys,
                   n_samples, 1, 0.01f, true, &shuf_seed, &l1) == CAI_OK);
    assert(mlp_fit(mlp, (const Vector * const *)xs, (const Vector * const *)ys,
                   n_samples, 199, 0.01f, true, &shuf_seed, &l2) == CAI_OK);
    assert(isfinite(l1) && isfinite(l2));
    assert(l2 < l1);
    printf("[2] 64-sample 3-layer stress (200 epochs): %.6f -> %.6f\n", (double)l1, (double)l2);

    const char *path = "./heavy_suite_model.bin";
    assert(mlp_save(mlp, path) == CAI_OK);
    MLP *loaded = mlp_load(path, &st);
    assert(loaded && st == CAI_OK);

    double max_err = 0.0;
    for (size_t n = 0; n < n_samples; ++n) {
        Vector *o1 = mlp_forward(mlp, xs[n], &st);
        Vector *o2 = mlp_forward(loaded, xs[n], &st);
        assert(o1 && o2 && st == CAI_OK);
        for (size_t k = 0; k < 4; ++k) {
            assert(isfinite(o1->data[k]) && isfinite(o2->data[k]));
            double d = fabs((double)o1->data[k] - (double)o2->data[k]);
            if (d > max_err) max_err = d;
        }
        vec_free(o1);
        vec_free(o2);
    }
    printf("[3] Save/Load round-trip max diff across 64x4 outputs: %.2e\n", max_err);
    assert(max_err < 1e-6);

    remove(path);
    assert(mlp_load("./nonexistent_model_xyz.bin", &st) == NULL && st == CAI_ERR_IO);

    for (size_t n = 0; n < n_samples; ++n) {
        vec_free(xs[n]);
        vec_free(ys[n]);
    }
    free(xs);
    free(ys);
    mlp_free(loaded);
    mlp_free(mlp);
}

static void test_error_guards(void) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(1, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(2, 1, act_linear, false, &st)) == CAI_OK);

    float d_in[2] = {0.2f, -0.4f}, d_t[1] = {0.5f};
    Vector x = {2, d_in}, y = {1, d_t};
    const Vector *xs[1] = {&x};
    const Vector *ys[1] = {&y};
    unsigned int seed = 12u;
    float loss = 0.0f;

    assert(mlp_fit(NULL, xs, ys, 1, 5, 0.01f, false, &seed, &loss) == CAI_ERR_NULL);
    assert(mlp_fit(mlp, NULL, ys, 1, 5, 0.01f, false, &seed, &loss) == CAI_ERR_NULL);
    assert(mlp_fit(mlp, xs, ys, 0, 5, 0.01f, false, &seed, &loss) == CAI_ERR_DIM);
    assert(mlp_fit(mlp, xs, ys, 1, 0, 0.01f, false, &seed, &loss) == CAI_ERR_DIM);
    assert(mlp_fit(mlp, xs, ys, 1, 5, 0.0f, false, &seed, &loss) == CAI_ERR_INVALID_ARG);
    assert(mlp_fit(mlp, xs, ys, 1, 5, NAN, false, &seed, &loss) == CAI_ERR_INVALID_ARG);

    assert(mlp_save(NULL, "./bad.bin") == CAI_ERR_NULL);
    assert(mlp_save(mlp, NULL) == CAI_ERR_NULL);
    assert(mlp_load(NULL, &st) == NULL && st == CAI_ERR_NULL);

    mlp_free(mlp);
    printf("[4] Error guards & status codes: PASS\n");
}

int main(void) {
    test_xor_convergence();
    test_deep_multi_sample_stress_and_io();
    test_error_guards();
    printf("[ALL HEAVY TESTS PASSED]\n");
    return 0;
}
