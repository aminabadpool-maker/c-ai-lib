#ifndef C_AI_H
#define C_AI_H

#include <stddef.h>
#include <stdbool.h>

typedef enum {
    CAI_OK = 0,
    CAI_ERR_NULL = 1,
    CAI_ERR_DIM = 2,
    CAI_ERR_ALLOC = 3,
    CAI_ERR_OVERFLOW = 4,
    CAI_ERR_NONFINITE = 5
} CaiStatus;

typedef struct {
    size_t rows;
    size_t cols;
    float *data;
} Matrix;

typedef struct {
    size_t size;
    float *data;
} Vector;

/* بررسی سلامت اعداد اعشاری */
bool is_finite_f(float x);
bool vec_is_finite(const Vector *v);
bool mat_is_finite(const Matrix *m);

/* ساخت و آزادسازی حافظه */
Vector* vec_create(size_t size);
void vec_free(Vector *v);
CaiStatus vec_fill(Vector *v, float val);

Matrix* mat_create(size_t rows, size_t cols);
void mat_free(Matrix *m);
CaiStatus mat_fill(Matrix *m, float val);

/* عملیات ریاضی پایه با بررسی ابعاد و سلامت عددی */
Vector* mat_vec_mul(const Matrix *m, const Vector *v, CaiStatus *status);
Matrix* mat_mul(const Matrix *a, const Matrix *b, CaiStatus *status);

/* توابع فعال‌سازی */
float act_linear(float x);
float act_relu(float x);
float act_leaky_relu(float x);
float act_sigmoid(float x);
float act_tanh(float x);
CaiStatus vec_apply_activation(Vector *v, float (*act_fn)(float));
CaiStatus vec_softmax(Vector *v);

/* لایه تمام‌متصل (Dense) */
typedef struct {
    size_t input_size;
    size_t output_size;
    Matrix *weights;
    Vector *bias;
    float (*activation)(float);
    bool use_softmax;
} DenseLayer;

DenseLayer* dense_create(size_t input_size,
                         size_t output_size,
                         float (*act_fn)(float),
                         bool use_softmax,
                         CaiStatus *status);
void dense_free(DenseLayer *layer);
Vector* dense_forward(const DenseLayer *layer, const Vector *input, CaiStatus *status);

/* شبکه چندلایه (MLP) */
typedef struct {
    size_t num_layers;
    DenseLayer **layers;
} MLP;

MLP* mlp_create(size_t num_layers, CaiStatus *status);
CaiStatus mlp_set_layer(MLP *mlp, size_t index, DenseLayer *layer);
void mlp_free(MLP *mlp);
Vector* mlp_forward(const MLP *mlp, const Vector *input, CaiStatus *status);

#endif /* C_AI_H */
