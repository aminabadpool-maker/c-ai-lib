#include "c_ai.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_truncated_and_corrupt_files(void) {
    CaiStatus st = CAI_OK;
    const char *good_path = "weak_good.cai";
    const char *trunc_path = "weak_trunc.cai";

    MLP *mlp = mlp_create(2, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(4, 6, act_tanh, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(6, 2, act_linear, false, &st)) == CAI_OK);
    assert(mlp_save(mlp, good_path) == CAI_OK);

    /* خواندن فایل سالم و ساخت نسخه ناقص (برش خورده از انتها) */
    FILE *src = fopen(good_path, "rb");
    assert(src != NULL);
    fseek(src, 0, SEEK_END);
    long sz = ftell(src);
    assert(sz > 8);
    rewind(src);

    unsigned char *buf = (unsigned char*)malloc((size_t)sz);
    assert(buf != NULL);
    assert(fread(buf, 1, (size_t)sz, src) == (size_t)sz);
    fclose(src);

    /* تست قطع شدن فایل در نیمه راه */
    FILE *dst = fopen(trunc_path, "wb");
    assert(dst != NULL);
    fwrite(buf, 1, (size_t)(sz / 2), dst);
    fclose(dst);

    CaiStatus load_st = CAI_OK;
    MLP *loaded_trunc = mlp_load(trunc_path, &load_st);
    if (loaded_trunc != NULL) {
        fprintf(stderr, "WEAKNESS: mlp_load accepted truncated file!\n");
        mlp_free(loaded_trunc);
        assert(0);
    }
    assert(load_st != CAI_OK);

    /* تست خراب کردن هدر (magic) */
    buf[0] ^= 0xFFu;
    dst = fopen(trunc_path, "wb");
    assert(dst != NULL);
    fwrite(buf, 1, (size_t)sz, dst);
    fclose(dst);

    load_st = CAI_OK;
    MLP *loaded_bad = mlp_load(trunc_path, &load_st);
    if (loaded_bad != NULL) {
        fprintf(stderr, "WEAKNESS: mlp_load accepted corrupted header!\n");
        mlp_free(loaded_bad);
        assert(0);
    }
    assert(load_st == CAI_ERR_FORMAT);

    free(buf);
    mlp_free(mlp);
    remove(good_path);
    remove(trunc_path);
    printf("[WEAKNESS 1/4] Truncated & corrupted file handling: OK\n");
}

static void test_dimension_mismatches(void) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(2, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(4, 5, act_relu, false, &st)) == CAI_OK);
    /* عمداً خروجی لایه ۰ (۵) با ورودی لایه ۱ (۳) هم‌خوان نیست */
    assert(mlp_set_layer(mlp, 1, dense_create(3, 2, act_linear, false, &st)) == CAI_OK);

    float x_data[4] = {1.0f, -1.0f, 0.5f, 0.25f};
    float t_data[2] = {0.0f, 1.0f};
    Vector vx = {4, x_data};
    Vector vt = {2, t_data};

    CaiStatus fwd_st = CAI_OK;
    Vector *out = mlp_forward(mlp, &vx, &fwd_st);
    if (out != NULL || fwd_st == CAI_OK) {
        fprintf(stderr, "WEAKNESS: mlp_forward did not catch layer dim mismatch (fwd_st=%d)\n", (int)fwd_st);
        if (out) vec_free(out);
        mlp_free(mlp);
        assert(0);
    }

    float loss = 0.0f;
    CaiStatus tr_st = mlp_train_step(mlp, &vx, &vt, 0.01f, &loss);
    if (tr_st == CAI_OK) {
        fprintf(stderr, "WEAKNESS: mlp_train_step did not catch layer dim mismatch!\n");
        mlp_free(mlp);
        assert(0);
    }

    mlp_free(mlp);
    printf("[WEAKNESS 2/4] Layer dimension mismatch detection: OK\n");
}

static void test_nonfinite_and_exploding_lr(void) {
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(2, &st);
    assert(mlp && st == CAI_OK);
    assert(mlp_set_layer(mlp, 0, dense_create(3, 8, act_relu, false, &st)) == CAI_OK);
    assert(mlp_set_layer(mlp, 1, dense_create(8, 2, act_linear, false, &st)) == CAI_OK);

    /* مقدار NaN در ورودی */
    float nan_x[3] = {1.0f, NAN, 0.5f};
    float y_ok[2] = {0.1f, -0.1f};
    Vector vx_nan = {3, nan_x};
    Vector vy_ok = {2, y_ok};

    float loss = 0.0f;
    CaiStatus s1 = mlp_train_step(mlp, &vx_nan, &vy_ok, 0.01f, &loss);
    if (s1 == CAI_OK) {
        fprintf(stderr, "WEAKNESS: mlp_train_step accepted NaN input!\n");
        mlp_free(mlp);
        assert(0);
    }

    /* نرخ یادگیری بسیار بزرگ برای تست واگرایی / سرریز */
    float x_ok[3] = {100.0f, -100.0f, 50.0f};
    Vector vx_ok = {3, x_ok};
    const Vector *xs[1] = { &vx_ok };
    const Vector *ys[1] = { &vy_ok };
    float final_loss = 0.0f;
    CaiStatus s2 = mlp_fit_momentum(mlp, xs, ys, 1, 20, 1e12f, 0.9f, false, NULL, &final_loss);
    /* انتظار داریم یا خطای NONFINITE برگرداند یا اگر OK داد، loss حتماً متناهی باشد */
    if (s2 == CAI_OK && !isfinite(final_loss)) {
        fprintf(stderr, "WEAKNESS: mlp_fit_momentum returned CAI_OK with non-finite loss!\n");
        mlp_free(mlp);
        assert(0);
    }

    mlp_free(mlp);
    printf("[WEAKNESS 3/4] NaN & exploding learning rate safety: OK\n");
}

static void test_invalid_arguments(void) {
    float loss = 0.0f;
    assert(mlp_save(NULL, "x.cai") != CAI_OK);
    assert(mlp_save(NULL, "") != CAI_OK);

    CaiStatus st = CAI_OK;
    assert(mlp_load(NULL, &st) == NULL && st != CAI_OK);
    assert(mlp_load("", &st) == NULL && st != CAI_OK);

    assert(mlp_fit(NULL, NULL, NULL, 0, 0, -0.01f, false, NULL, &loss) != CAI_OK);
    printf("[WEAKNESS 4/4] Invalid/NULL arguments handling: OK\n");
}

int main(void) {
    test_truncated_and_corrupt_files();
    test_dimension_mismatches();
    test_nonfinite_and_exploding_lr();
    test_invalid_arguments();
    printf("[ALL WEAKNESS PROBES FINISHED]\n");
    return 0;
}
