#include "c_ai.h"
#include <stdlib.h>
#include <math.h>

#define LEAKY_RELU_ALPHA 0.01f

Vector* vec_create(size_t size) {
    Vector *v = (Vector*)malloc(sizeof(Vector));
    if (!v) return NULL;
    v->size = size;
    v->data = (float*)calloc(size, sizeof(float));
    if (!v->data) {
        free(v);
        return NULL;
    }
    return v;
}

void vec_free(Vector *v) {
    if (!v) return;
    free(v->data);
    free(v);
}

Matrix* mat_create(size_t rows, size_t cols) {
    Matrix *m = (Matrix*)malloc(sizeof(Matrix));
    if (!m) return NULL;
    m->rows = rows;
    m->cols = cols;
    m->data = (float*)calloc(rows * cols, sizeof(float));
    if (!m->data) {
        free(m);
        return NULL;
    }
    return m;
}

void mat_free(Matrix *m) {
    if (!m) return;
    free(m->data);
    free(m);
}

void mat_fill(Matrix *m, float val) {
    if (!m || !m->data) return;
    for (size_t i = 0; i < m->rows * m->cols; ++i) {
        m->data[i] = val;
    }
}

Vector* mat_vec_mul(const Matrix *m, const Vector *v) {
    if (!m || !v || m->cols != v->size) return NULL;
    Vector *out = vec_create(m->rows);
    if (!out) return NULL;

    for (size_t i = 0; i < m->rows; ++i) {
        float sum = 0.0f;
        for (size_t j = 0; j < m->cols; ++j) {
            sum += m->data[i * m->cols + j] * v->data[j];
        }
        out->data[i] = sum;
    }
    return out;
}

Matrix* mat_mul(const Matrix *a, const Matrix *b) {
    if (!a || !b || a->cols != b->rows) return NULL;
    Matrix *c = mat_create(a->rows, b->cols);
    if (!c) return NULL;

    for (size_t i = 0; i < a->rows; ++i) {
        for (size_t k = 0; k < a->cols; ++k) {
            float a_ik = a->data[i * a->cols + k];
            for (size_t j = 0; j < b->cols; ++j) {
                c->data[i * b->cols + j] += a_ik * b->data[k * b->cols + j];
            }
        }
    }
    return c;
}

float act_linear(float x) {
    return x;
}

float act_relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

float act_leaky_relu(float x) {
    return x > 0.0f ? x : LEAKY_RELU_ALPHA * x;
}

float act_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float act_tanh(float x) {
    return tanhf(x);
}

void vec_apply_activation(Vector *v, float (*act_fn)(float)) {
    if (!v || !act_fn) return;
    for (size_t i = 0; i < v->size; ++i) {
        v->data[i] = act_fn(v->data[i]);
    }
}

DenseLayer* dense_create(size_t input_size, size_t output_size, float (*act_fn)(float)) {
    DenseLayer *layer = (DenseLayer*)malloc(sizeof(DenseLayer));
    if (!layer) return NULL;

    layer->weights = mat_create(output_size, input_size);
    layer->bias = vec_create(output_size);
    layer->activation = act_fn;

    if (!layer->weights || !layer->bias) {
        dense_free(layer);
        return NULL;
    }

    for (size_t i = 0; i < output_size * input_size; ++i) {
        layer->weights->data[i] = 0.1f;
    }
    return layer;
}

void dense_free(DenseLayer *layer) {
    if (!layer) return;
    mat_free(layer->weights);
    vec_free(layer->bias);
    free(layer);
}

Vector* dense_forward(const DenseLayer *layer, const Vector *input) {
    if (!layer || !input) return NULL;
    Vector *out = mat_vec_mul(layer->weights, input);
    if (!out) return NULL;

    for (size_t i = 0; i < out->size; ++i) {
        out->data[i] += layer->bias->data[i];
    }

    if (layer->activation) {
        vec_apply_activation(out, layer->activation);
    }
    return out;
}
