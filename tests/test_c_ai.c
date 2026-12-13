#include "c_ai.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void test_edge_cases(void) {
    CaiStatus st = CAI_OK;
    float loss = 0.0f;

    assert(vec_create(0) == NULL);
    assert(mat_create(0, 2) == NULL);
    assert(mat_create(2, 0) == NULL);
    assert(mlp_create(0, &st) == NULL);

    float xd[2] = {1.0f, -1.0f};
    float td[1] = {0.5f};
    Vector vx = {2, xd};
    Vector vy = {1, td};

    MLP *mlp = mlp_create(1, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(2, 1, act_linear, false, &st)) == CAI_OK);

    assert(mlp_train_step_momentum(NULL, &vx, &vy, 0.01f, 0.5f, &loss) == CAI_ERR_NULL);
    assert(mlp_train_step_momentum(mlp, &vx, &vy, 0.0f, 0.5f, &loss) == CAI_ERR_INVALID_ARG);
    assert(mlp_train_step_momentum(mlp, &vx, &vy, -0.01f, 0.5f, &loss) == CAI_ERR_INVALID_ARG);
    assert(mlp_train_step_momentum(mlp, &vx, &vy, 0.01f, -0.1f, &loss) == CAI_ERR_INVALID_ARG);
    assert(mlp_train_step_momentum(mlp, &vx, &vy, 0.01f, 1.0f, &loss) == CAI_ERR_INVALID_ARG);

    assert(mlp_save(NULL, "bad.cai") == CAI_ERR_NULL);
    assert(mlp_save(mlp, "") == CAI_ERR_NULL);
    assert(mlp_load("", &st) == NULL && st == CAI_ERR_NULL);
    assert(mlp_load("nonexistent_model_file.cai", &st) == NULL && st == CAI_ERR_IO);

    FILE *fp = fopen("corrupt_test.cai", "wb");
    assert(fp != NULL);
    uint8_t bad_hdr[64];
    for (size_t i = 0; i < sizeof(bad_hdr); ++i) bad_hdr[i] = 0x5Au;
    assert(fwrite(bad_hdr, 1, sizeof(bad_hdr), fp) == sizeof(bad_hdr));
    assert(fclose(fp) == 0);

    assert(mlp_load("corrupt_test.cai", &st) == NULL && st == CAI_ERR_FORMAT);
    remove("corrupt_test.cai");

    mlp_free(mlp);
    printf("[TEST 1/3] Edge cases & malformed I/O guards: OK\n");
}

static void test_momentum_convergence(void) {
    CaiStatus st = CAI_OK;
    const size_t n = 16;
    Vector **xs = (Vector**)calloc(n, sizeof(Vector*));
    Vector **ys = (Vector**)calloc(n, sizeof(Vector*));
    assert(xs && ys);

    for (size_t i = 0; i < n; ++i) {
        xs[i] = vec_create(2);
        ys[i] = vec_create(1);
        assert(xs[i] && ys[i]);
        float x0 = ((float)i / (float)(n - 1)) * 2.0f - 1.0f;
        float x1 = 0.5f * x0 - 0.25f;
        xs[i]->data[0] = x0;
        xs[i]->data[1] = x1;
        ys[i]->data[0] = 0.7f * x0 - 0.3f * x1 + 0.1f;
    }

    MLP *mlp = mlp_create(2, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(2, 8, act_leaky_relu, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(8, 1, act_linear, false, &st)) == CAI_OK);

    for (size_t l = 0; l < mlp->num_layers; ++l) {
        DenseLayer *layer = mlp->layers[l];
        for (size_t r = 0; r < layer->weights->rows; ++r) {
            for (size_t c = 0; c < layer->weights->cols; ++c) {
                layer->weights->data[r * layer->weights->cols + c] = 0.05f * (float)((int)((r + c) % 3) - 1);
            }
        }
        for (size_t b = 0; b < layer->bias->size; ++b) layer->bias->data[b] = 0.0f;
    }

    unsigned int seed = 99u;
    float loss_start = 0.0f;
    float loss_end = 0.0f;
    assert(mlp_fit_momentum(mlp, (const Vector * const *)xs, (const Vector * const *)ys,
                            n, 1, 0.02f, 0.7f, true, &seed, &loss_start) == CAI_OK);
    assert(mlp_fit_momentum(mlp, (const Vector * const *)xs, (const Vector * const *)ys,
                            n, 149, 0.02f, 0.7f, true, &seed, &loss_end) == CAI_OK);
    assert(isfinite(loss_start) && isfinite(loss_end) && loss_end < loss_start);

    for (size_t i = 0; i < n; ++i) { vec_free(xs[i]); vec_free(ys[i]); }
    free(xs); free(ys);
    mlp_free(mlp);
    printf("[TEST 2/3] Momentum convergence: loss %.6f -> %.6f OK\n",
           (double)loss_start, (double)loss_end);
}

static void test_save_and_load_roundtrip(void) {
    CaiStatus st = CAI_OK;
    MLP *orig = mlp_create(2, &st);
    assert(orig && st == CAI_OK);
    assert(mlp_set_layer(orig, 0, dense_create(3, 5, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(orig, 1, dense_create(5, 2, act_linear, false, &st)) == CAI_OK);

    for (size_t l = 0; l < orig->num_layers; ++l) {
        DenseLayer *layer = orig->layers[l];
        for (size_t k = 0; k < layer->weights->rows * layer->weights->cols; ++k) {
            layer->weights->data[k] = 0.125f * (float)((int)(k % 5) - 2);
        }
        for (size_t b = 0; b < layer->bias->size; ++b) {
            layer->bias->data[b] = 0.05f * (float)b;
        }
    }

    const char *path = "roundtrip_model.cai";
    assert(mlp_save(orig, path) == CAI_OK);

    CaiStatus load_st = CAI_OK;
    MLP *loaded = mlp_load(path, &load_st);
    assert(loaded && load_st == CAI_OK);
    assert(loaded->num_layers == orig->num_layers);

    float xd[3] = {0.4f, -0.8f, 0.2f};
    Vector vx = {3, xd};

    CaiStatus f_st = CAI_OK;
    Vector *vo = mlp_forward(orig, &vx, &f_st);
    assert(vo && f_st == CAI_OK && vo->size == 2);
    Vector *vl = mlp_forward(loaded, &vx, &f_st);
    assert(vl && f_st == CAI_OK && vl->size == 2);

    assert(fabsf(vo->data[0] - vl->data[0]) < 1e-6f);
    assert(fabsf(vo->data[1] - vl->data[1]) < 1e-6f);

    vec_free(vl);
    vec_free(vo);
    remove(path);
    mlp_free(loaded);
    mlp_free(orig);
    printf("[TEST 3/3] Binary save/load roundtrip: OK\n");
}

int main(void) {
    test_edge_cases();
    test_momentum_convergence();
    test_save_and_load_roundtrip();
    printf("[ALL TESTS PASSED]\n");
    return 0;
}
