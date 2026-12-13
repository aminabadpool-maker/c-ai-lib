#include "c_ai.h"
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#define LEAKY_RELU_ALPHA 0.01f

static void set_status(CaiStatus *status, CaiStatus code) {
    if (status) {
        *status = code;
    }
}

bool is_finite_f(float x) {
    return isfinite(x) != 0;
}

bool vec_is_finite(const Vector *v) {
    if (!v || !v->data || v->size == 0) return false;
    for (size_t i = 0; i < v->size; ++i) {
        if (!isfinite(v->data[i])) return false;
    }
    return true;
}

bool mat_is_finite(const Matrix *m) {
    if (!m || !m->data || m->rows == 0 || m->cols == 0) return false;
    size_t total = m->rows * m->cols;
    for (size_t i = 0; i < total; ++i) {
        if (!isfinite(m->data[i])) return false;
    }
    return true;
}

Vector* vec_create(size_t size) {
    if (size == 0 || size > (SIZE_MAX / sizeof(float))) {
        return NULL;
    }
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
    v->data = NULL;
    v->size = 0;
    free(v);
}

CaiStatus vec_fill(Vector *v, float val) {
    if (!v || !v->data || v->size == 0) return CAI_ERR_NULL;
    if (!isfinite(val)) return CAI_ERR_NONFINITE;
    for (size_t i = 0; i < v->size; ++i) {
        v->data[i] = val;
    }
    return CAI_OK;
}

Matrix* mat_create(size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) return NULL;
    if (rows > SIZE_MAX / cols) return NULL;
    size_t total = rows * cols;
    if (total > SIZE_MAX / sizeof(float)) return NULL;

    Matrix *m = (Matrix*)malloc(sizeof(Matrix));
    if (!m) return NULL;

    m->rows = rows;
    m->cols = cols;
    m->data = (float*)calloc(total, sizeof(float));
    if (!m->data) {
        free(m);
        return NULL;
    }
    return m;
}

void mat_free(Matrix *m) {
    if (!m) return;
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
    free(m);
}

CaiStatus mat_fill(Matrix *m, float val) {
    if (!m || !m->data || m->rows == 0 || m->cols == 0) return CAI_ERR_NULL;
    if (!isfinite(val)) return CAI_ERR_NONFINITE;
    size_t total = m->rows * m->cols;
    for (size_t i = 0; i < total; ++i) {
        m->data[i] = val;
    }
    return CAI_OK;
}

Vector* mat_vec_mul(const Matrix *m, const Vector *v, CaiStatus *status) {
    if (!m || !m->data || !v || !v->data) {
        set_status(status, CAI_ERR_NULL);
        return NULL;
    }
    if (m->rows == 0 || m->cols == 0 || v->size == 0 || m->cols != v->size) {
        set_status(status, CAI_ERR_DIM);
        return NULL;
    }
    if (!mat_is_finite(m) || !vec_is_finite(v)) {
        set_status(status, CAI_ERR_NONFINITE);
        return NULL;
    }

    Vector *out = vec_create(m->rows);
    if (!out) {
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }

    for (size_t i = 0; i < m->rows; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < m->cols; ++j) {
            sum += (double)m->data[i * m->cols + j] * (double)v->data[j];
        }
        float res = (float)sum;
        if (!isfinite(res)) {
            vec_free(out);
            set_status(status, CAI_ERR_NONFINITE);
            return NULL;
        }
        out->data[i] = res;
    }

    set_status(status, CAI_OK);
    return out;
}

Matrix* mat_mul(const Matrix *a, const Matrix *b, CaiStatus *status) {
    if (!a || !a->data || !b || !b->data) {
        set_status(status, CAI_ERR_NULL);
        return NULL;
    }
    if (a->rows == 0 || a->cols == 0 || b->rows == 0 || b->cols == 0 || a->cols != b->rows) {
        set_status(status, CAI_ERR_DIM);
        return NULL;
    }
    if (!mat_is_finite(a) || !mat_is_finite(b)) {
        set_status(status, CAI_ERR_NONFINITE);
        return NULL;
    }

    Matrix *c = mat_create(a->rows, b->cols);
    if (!c) {
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }

    for (size_t i = 0; i < a->rows; ++i) {
        for (size_t k = 0; k < a->cols; ++k) {
            double a_ik = (double)a->data[i * a->cols + k];
            for (size_t j = 0; j < b->cols; ++j) {
                double val = (double)c->data[i * b->cols + j] +
                             a_ik * (double)b->data[k * b->cols + j];
                float fval = (float)val;
                if (!isfinite(fval)) {
                    mat_free(c);
                    set_status(status, CAI_ERR_NONFINITE);
                    return NULL;
                }
                c->data[i * b->cols + j] = fval;
            }
        }
    }

    set_status(status, CAI_OK);
    return c;
}

float act_linear(float x) {
    return x;
}

float act_relu(float x) {
    if (!isfinite(x)) return NAN;
    return x > 0.0f ? x : 0.0f;
}

float act_leaky_relu(float x) {
    if (!isfinite(x)) return NAN;
    return x > 0.0f ? x : LEAKY_RELU_ALPHA * x;
}

float act_sigmoid(float x) {
    if (!isfinite(x)) return NAN;
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = expf(x);
        return z / (1.0f + z);
    }
}

float act_tanh(float x) {
    if (!isfinite(x)) return NAN;
    return tanhf(x);
}

CaiStatus vec_apply_activation(Vector *v, float (*act_fn)(float)) {
    if (!v || !v->data || v->size == 0 || !act_fn) {
        return CAI_ERR_NULL;
    }
    for (size_t i = 0; i < v->size; ++i) {
        if (!isfinite(v->data[i])) {
            return CAI_ERR_NONFINITE;
        }
        float y = act_fn(v->data[i]);
        if (!isfinite(y)) {
            return CAI_ERR_NONFINITE;
        }
        v->data[i] = y;
    }
    return CAI_OK;
}

CaiStatus vec_softmax(Vector *v) {
    if (!v || !v->data || v->size == 0) {
        return CAI_ERR_NULL;
    }
    if (!vec_is_finite(v)) {
        return CAI_ERR_NONFINITE;
    }

    float max_val = v->data[0];
    for (size_t i = 1; i < v->size; ++i) {
        if (v->data[i] > max_val) {
            max_val = v->data[i];
        }
    }

    double sum = 0.0;
    for (size_t i = 0; i < v->size; ++i) {
        double e = exp((double)v->data[i] - (double)max_val);
        if (!isfinite(e)) {
            return CAI_ERR_NONFINITE;
        }
        v->data[i] = (float)e;
        sum += e;
    }

    if (!(sum > 0.0) || !isfinite(sum)) {
        return CAI_ERR_NONFINITE;
    }

    for (size_t i = 0; i < v->size; ++i) {
        float prob = (float)((double)v->data[i] / sum);
        if (!isfinite(prob)) {
            return CAI_ERR_NONFINITE;
        }
        v->data[i] = prob;
    }

    return CAI_OK;
}

DenseLayer* dense_create(size_t input_size,
                         size_t output_size,
                         float (*act_fn)(float),
                         bool use_softmax,
                         CaiStatus *status) {
    if (input_size == 0 || output_size == 0) {
        set_status(status, CAI_ERR_DIM);
        return NULL;
    }

    DenseLayer *layer = (DenseLayer*)malloc(sizeof(DenseLayer));
    if (!layer) {
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }

    layer->input_size = input_size;
    layer->output_size = output_size;
    layer->activation = act_fn;
    layer->use_softmax = use_softmax;
    layer->weights = mat_create(output_size, input_size);
    layer->bias = vec_create(output_size);

    if (!layer->weights || !layer->bias) {
        dense_free(layer);
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }

    if (mat_fill(layer->weights, 0.1f) != CAI_OK || vec_fill(layer->bias, 0.0f) != CAI_OK) {
        dense_free(layer);
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }

    set_status(status, CAI_OK);
    return layer;
}

void dense_free(DenseLayer *layer) {
    if (!layer) return;
    mat_free(layer->weights);
    vec_free(layer->bias);
    layer->weights = NULL;
    layer->bias = NULL;
    free(layer);
}

Vector* dense_forward(const DenseLayer *layer, const Vector *input, CaiStatus *status) {
    if (!layer || !input || !input->data) {
        set_status(status, CAI_ERR_NULL);
        return NULL;
    }
    if (input->size != layer->input_size || layer->output_size == 0) {
        set_status(status, CAI_ERR_DIM);
        return NULL;
    }
    if (!vec_is_finite(input) || !mat_is_finite(layer->weights) || !vec_is_finite(layer->bias)) {
        set_status(status, CAI_ERR_NONFINITE);
        return NULL;
    }

    CaiStatus mul_st = CAI_OK;
    Vector *out = mat_vec_mul(layer->weights, input, &mul_st);
    if (!out) {
        set_status(status, mul_st);
        return NULL;
    }

    for (size_t i = 0; i < out->size; ++i) {
        double sum = (double)out->data[i] + (double)layer->bias->data[i];
        float fsum = (float)sum;
        if (!isfinite(fsum)) {
            vec_free(out);
            set_status(status, CAI_ERR_NONFINITE);
            return NULL;
        }
        out->data[i] = fsum;
    }

    if (layer->activation) {
        CaiStatus act_st = vec_apply_activation(out, layer->activation);
        if (act_st != CAI_OK) {
            vec_free(out);
            set_status(status, act_st);
            return NULL;
        }
    }

    if (layer->use_softmax) {
        CaiStatus sm_st = vec_softmax(out);
        if (sm_st != CAI_OK) {
            vec_free(out);
            set_status(status, sm_st);
            return NULL;
        }
    }

    set_status(status, CAI_OK);
    return out;
}

MLP* mlp_create(size_t num_layers, CaiStatus *status) {
    if (num_layers == 0 || num_layers > (SIZE_MAX / sizeof(DenseLayer*))) {
        set_status(status, CAI_ERR_DIM);
        return NULL;
    }

    MLP *mlp = (MLP*)malloc(sizeof(MLP));
    if (!mlp) {
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }

    mlp->num_layers = num_layers;
    mlp->layers = (DenseLayer**)calloc(num_layers, sizeof(DenseLayer*));
    if (!mlp->layers) {
        free(mlp);
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }

    set_status(status, CAI_OK);
    return mlp;
}

CaiStatus mlp_set_layer(MLP *mlp, size_t index, DenseLayer *layer) {
    if (!mlp || !mlp->layers || !layer) return CAI_ERR_NULL;
    if (index >= mlp->num_layers) return CAI_ERR_DIM;
    mlp->layers[index] = layer;
    return CAI_OK;
}

void mlp_free(MLP *mlp) {
    if (!mlp) return;
    if (mlp->layers) {
        for (size_t i = 0; i < mlp->num_layers; ++i) {
            dense_free(mlp->layers[i]);
            mlp->layers[i] = NULL;
        }
        free(mlp->layers);
        mlp->layers = NULL;
    }
    mlp->num_layers = 0;
    free(mlp);
}

Vector* mlp_forward(const MLP *mlp, const Vector *input, CaiStatus *status) {
    if (!mlp || !mlp->layers || mlp->num_layers == 0 || !input) {
        set_status(status, CAI_ERR_NULL);
        return NULL;
    }

    Vector *current = vec_create(input->size);
    if (!current) {
        set_status(status, CAI_ERR_ALLOC);
        return NULL;
    }
    if (!vec_is_finite(input)) {
        vec_free(current);
        set_status(status, CAI_ERR_NONFINITE);
        return NULL;
    }
    for (size_t i = 0; i < input->size; ++i) {
        current->data[i] = input->data[i];
    }

    for (size_t i = 0; i < mlp->num_layers; ++i) {
        if (!mlp->layers[i]) {
            vec_free(current);
            set_status(status, CAI_ERR_NULL);
            return NULL;
        }
        CaiStatus st = CAI_OK;
        Vector *next = dense_forward(mlp->layers[i], current, &st);
        vec_free(current);
        if (!next) {
            set_status(status, st);
            return NULL;
        }
        current = next;
    }

    set_status(status, CAI_OK);
    return current;
}
