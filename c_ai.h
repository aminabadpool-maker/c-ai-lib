#ifndef C_AI_H
#define C_AI_H

#include <stddef.h>

typedef struct {
    size_t rows;
    size_t cols;
    float *data;
} Matrix;

typedef struct {
    size_t size;
    float *data;
} Vector;

/* توابع ساخت و آزادسازی حافظه */
Vector* vec_create(size_t size);
void vec_free(Vector *v);

Matrix* mat_create(size_t rows, size_t cols);
void mat_free(Matrix *m);
void mat_fill(Matrix *m, float val);

/* عملیات ریاضی پایه */
Vector* mat_vec_mul(const Matrix *m, const Vector *v);
Matrix* mat_mul(const Matrix *a, const Matrix *b);

/* توابع فعال‌سازی */
float act_linear(float x);
float act_relu(float x);
float act_leaky_relu(float x);
float act_sigmoid(float x);
float act_tanh(float x);
void vec_apply_activation(Vector *v, float (*act_fn)(float));

/* لایه تمام‌متصل (Dense) */
typedef struct {
    Matrix *weights;
    Vector *bias;
    float (*activation)(float);
} DenseLayer;

DenseLayer* dense_create(size_t input_size, size_t output_size, float (*act_fn)(float));
void dense_free(DenseLayer *layer);
Vector* dense_forward(const DenseLayer *layer, const Vector *input);

#endif /* C_AI_H */
