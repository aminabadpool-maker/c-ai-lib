#include "c_ai.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define LEAKY_RELU_ALPHA 0.01f

static void set_status(CaiStatus *status, CaiStatus code) {
    if (status) *status = code;
}

bool is_finite_f(float x) { return isfinite(x) != 0; }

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
    if (size == 0 || size > (SIZE_MAX / sizeof(float))) return NULL;
    Vector *v = (Vector*)malloc(sizeof(Vector));
    if (!v) return NULL;
    v->size = size;
    v->data = (float*)calloc(size, sizeof(float));
    if (!v->data) { free(v); return NULL; }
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
    for (size_t i = 0; i < v->size; ++i) v->data[i] = val;
    return CAI_OK;
}

Matrix* mat_create(size_t rows, size_t cols) {
    if (rows == 0 || cols == 0 || rows > SIZE_MAX / cols) return NULL;
    size_t total = rows * cols;
    if (total > SIZE_MAX / sizeof(float)) return NULL;
    Matrix *m = (Matrix*)malloc(sizeof(Matrix));
    if (!m) return NULL;
    m->rows = rows;
    m->cols = cols;
    m->data = (float*)calloc(total, sizeof(float));
    if (!m->data) { free(m); return NULL; }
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
    for (size_t i = 0; i < total; ++i) m->data[i] = val;
    return CAI_OK;
}

Vector* mat_vec_mul(const Matrix *m, const Vector *v, CaiStatus *status) {
    if (!m || !m->data || !v || !v->data) { set_status(status, CAI_ERR_NULL); return NULL; }
    if (m->rows == 0 || m->cols == 0 || v->size == 0 || m->cols != v->size) {
        set_status(status, CAI_ERR_DIM); return NULL;
    }
    if (!mat_is_finite(m) || !vec_is_finite(v)) { set_status(status, CAI_ERR_NONFINITE); return NULL; }
    Vector *out = vec_create(m->rows);
    if (!out) { set_status(status, CAI_ERR_ALLOC); return NULL; }
    for (size_t i = 0; i < m->rows; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < m->cols; ++j) {
            sum += (double)m->data[i * m->cols + j] * (double)v->data[j];
        }
        float res = (float)sum;
        if (!isfinite(res)) { vec_free(out); set_status(status, CAI_ERR_NONFINITE); return NULL; }
        out->data[i] = res;
    }
    set_status(status, CAI_OK);
    return out;
}

Matrix* mat_mul(const Matrix *a, const Matrix *b, CaiStatus *status) {
    if (!a || !a->data || !b || !b->data) { set_status(status, CAI_ERR_NULL); return NULL; }
    if (a->rows == 0 || a->cols == 0 || b->rows == 0 || b->cols == 0 || a->cols != b->rows) {
        set_status(status, CAI_ERR_DIM); return NULL;
    }
    if (!mat_is_finite(a) || !mat_is_finite(b)) { set_status(status, CAI_ERR_NONFINITE); return NULL; }
    Matrix *c = mat_create(a->rows, b->cols);
    if (!c) { set_status(status, CAI_ERR_ALLOC); return NULL; }
    for (size_t i = 0; i < a->rows; ++i) {
        for (size_t k = 0; k < a->cols; ++k) {
            double a_ik = (double)a->data[i * a->cols + k];
            for (size_t j = 0; j < b->cols; ++j) {
                double val = (double)c->data[i * b->cols + j] + a_ik * (double)b->data[k * b->cols + j];
                float fval = (float)val;
                if (!isfinite(fval)) { mat_free(c); set_status(status, CAI_ERR_NONFINITE); return NULL; }
                c->data[i * b->cols + j] = fval;
            }
        }
    }
    set_status(status, CAI_OK);
    return c;
}

float act_linear(float x) { return isfinite(x) ? x : NAN; }
float act_linear_deriv(float x) { return isfinite(x) ? 1.0f : NAN; }
float act_relu(float x) { return isfinite(x) ? (x > 0.0f ? x : 0.0f) : NAN; }
float act_relu_deriv(float x) { return isfinite(x) ? (x > 0.0f ? 1.0f : 0.0f) : NAN; }
float act_leaky_relu(float x) { return isfinite(x) ? (x > 0.0f ? x : LEAKY_RELU_ALPHA * x) : NAN; }
float act_leaky_relu_deriv(float x) { return isfinite(x) ? (x > 0.0f ? 1.0f : LEAKY_RELU_ALPHA) : NAN; }
float act_sigmoid(float x) {
    if (!isfinite(x)) return NAN;
    if (x >= 0.0f) { float z = expf(-x); return 1.0f / (1.0f + z); }
    float z = expf(x);
    return z / (1.0f + z);
}
float act_sigmoid_deriv(float x) {
    float s = act_sigmoid(x);
    return isfinite(s) ? (s * (1.0f - s)) : NAN;
}
float act_tanh(float x) { return isfinite(x) ? tanhf(x) : NAN; }
float act_tanh_deriv(float x) {
    if (!isfinite(x)) return NAN;
    float t = tanhf(x);
    return 1.0f - (t * t);
}

ActivationFn act_get_deriv(ActivationFn act_fn) {
    if (act_fn == act_linear) return act_linear_deriv;
    if (act_fn == act_relu) return act_relu_deriv;
    if (act_fn == act_leaky_relu) return act_leaky_relu_deriv;
    if (act_fn == act_sigmoid) return act_sigmoid_deriv;
    if (act_fn == act_tanh) return act_tanh_deriv;
    return NULL;
}

CaiStatus vec_apply_activation(Vector *v, ActivationFn act_fn) {
    if (!v || !v->data || v->size == 0 || !act_fn) return CAI_ERR_NULL;
    for (size_t i = 0; i < v->size; ++i) {
        if (!isfinite(v->data[i])) return CAI_ERR_NONFINITE;
        float y = act_fn(v->data[i]);
        if (!isfinite(y)) return CAI_ERR_NONFINITE;
        v->data[i] = y;
    }
    return CAI_OK;
}

CaiStatus vec_softmax(Vector *v) {
    if (!v || !v->data || v->size == 0) return CAI_ERR_NULL;
    if (!vec_is_finite(v)) return CAI_ERR_NONFINITE;
    float max_val = v->data[0];
    for (size_t i = 1; i < v->size; ++i) {
        if (v->data[i] > max_val) max_val = v->data[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < v->size; ++i) {
        double e = exp((double)v->data[i] - (double)max_val);
        if (!isfinite(e)) return CAI_ERR_NONFINITE;
        v->data[i] = (float)e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return CAI_ERR_NONFINITE;
    for (size_t i = 0; i < v->size; ++i) {
        float prob = (float)((double)v->data[i] / sum);
        if (!isfinite(prob)) return CAI_ERR_NONFINITE;
        v->data[i] = prob;
    }
    return CAI_OK;
}

#define CAI_MODEL_MAGIC 0x43414931u
#define CAI_MODEL_VERSION 1u

typedef enum {
    CAI_ACT_NONE = 0,
    CAI_ACT_LINEAR = 1,
    CAI_ACT_RELU = 2,
    CAI_ACT_LEAKY_RELU = 3,
    CAI_ACT_SIGMOID = 4,
    CAI_ACT_TANH = 5
} CaiActId;

typedef struct { uint32_t magic; uint32_t version; uint64_t num_layers; } CaiFileHeader;
typedef struct { uint64_t input_size; uint64_t output_size; uint32_t act_id; uint32_t use_softmax; } CaiLayerHeader;

static uint32_t act_to_id(ActivationFn act_fn) {
    if (act_fn == act_linear) return CAI_ACT_LINEAR;
    if (act_fn == act_relu) return CAI_ACT_RELU;
    if (act_fn == act_leaky_relu) return CAI_ACT_LEAKY_RELU;
    if (act_fn == act_sigmoid) return CAI_ACT_SIGMOID;
    if (act_fn == act_tanh) return CAI_ACT_TANH;
    return CAI_ACT_NONE;
}

static ActivationFn id_to_act(uint32_t act_id, bool *valid) {
    if (valid) *valid = true;
    switch (act_id) {
        case CAI_ACT_NONE: return NULL;
        case CAI_ACT_LINEAR: return act_linear;
        case CAI_ACT_RELU: return act_relu;
        case CAI_ACT_LEAKY_RELU: return act_leaky_relu;
        case CAI_ACT_SIGMOID: return act_sigmoid;
        case CAI_ACT_TANH: return act_tanh;
        default: if (valid) *valid = false; return NULL;
    }
}

DenseLayer* dense_create(size_t input_size, size_t output_size, ActivationFn act_fn, bool use_softmax, CaiStatus *status) {
    if (input_size == 0 || output_size == 0) { set_status(status, CAI_ERR_DIM); return NULL; }
    DenseLayer *layer = (DenseLayer*)malloc(sizeof(DenseLayer));
    if (!layer) { set_status(status, CAI_ERR_ALLOC); return NULL; }
    layer->input_size = input_size; layer->output_size = output_size;
    layer->activation = act_fn; layer->activation_deriv = act_get_deriv(act_fn);
    layer->use_softmax = use_softmax;
    layer->weights = mat_create(output_size, input_size);
    layer->bias = vec_create(output_size);
    layer->vel_weights = mat_create(output_size, input_size);
    layer->vel_bias = vec_create(output_size);
    if (!layer->weights || !layer->bias || !layer->vel_weights || !layer->vel_bias) {
        dense_free(layer); set_status(status, CAI_ERR_ALLOC); return NULL;
    }
    if (mat_fill(layer->weights, 0.1f) != CAI_OK || vec_fill(layer->bias, 0.0f) != CAI_OK ||
        mat_fill(layer->vel_weights, 0.0f) != CAI_OK || vec_fill(layer->vel_bias, 0.0f) != CAI_OK) {
        dense_free(layer); set_status(status, CAI_ERR_ALLOC); return NULL;
    }
    set_status(status, CAI_OK);
    return layer;
}

void dense_free(DenseLayer *layer) {
    if (!layer) return;
    mat_free(layer->weights); vec_free(layer->bias);
    mat_free(layer->vel_weights); vec_free(layer->vel_bias);
    layer->weights = NULL; layer->bias = NULL;
    layer->vel_weights = NULL; layer->vel_bias = NULL;
    free(layer);
}

Vector* dense_forward(const DenseLayer *layer, const Vector *input, CaiStatus *status) {
    if (!layer || !input || !input->data) { set_status(status, CAI_ERR_NULL); return NULL; }
    if (input->size != layer->input_size || layer->output_size == 0) { set_status(status, CAI_ERR_DIM); return NULL; }
    if (!vec_is_finite(input) || !mat_is_finite(layer->weights) || !vec_is_finite(layer->bias)) {
        set_status(status, CAI_ERR_NONFINITE); return NULL;
    }
    CaiStatus mul_st = CAI_OK;
    Vector *out = mat_vec_mul(layer->weights, input, &mul_st);
    if (!out) { set_status(status, mul_st); return NULL; }
    for (size_t i = 0; i < out->size; ++i) {
        float fsum = (float)((double)out->data[i] + (double)layer->bias->data[i]);
        if (!isfinite(fsum)) { vec_free(out); set_status(status, CAI_ERR_NONFINITE); return NULL; }
        out->data[i] = fsum;
    }
    if (layer->activation && vec_apply_activation(out, layer->activation) != CAI_OK) {
        vec_free(out); set_status(status, CAI_ERR_NONFINITE); return NULL;
    }
    if (layer->use_softmax && vec_softmax(out) != CAI_OK) {
        vec_free(out); set_status(status, CAI_ERR_NONFINITE); return NULL;
    }
    set_status(status, CAI_OK);
    return out;
}

MLP* mlp_create(size_t num_layers, CaiStatus *status) {
    if (num_layers == 0 || num_layers > (SIZE_MAX / sizeof(DenseLayer*))) { set_status(status, CAI_ERR_DIM); return NULL; }
    MLP *mlp = (MLP*)malloc(sizeof(MLP));
    if (!mlp) { set_status(status, CAI_ERR_ALLOC); return NULL; }
    mlp->num_layers = num_layers;
    mlp->layers = (DenseLayer**)calloc(num_layers, sizeof(DenseLayer*));
    if (!mlp->layers) { free(mlp); set_status(status, CAI_ERR_ALLOC); return NULL; }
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
        for (size_t i = 0; i < mlp->num_layers; ++i) { dense_free(mlp->layers[i]); mlp->layers[i] = NULL; }
        free(mlp->layers); mlp->layers = NULL;
    }
    mlp->num_layers = 0;
    free(mlp);
}

Vector* mlp_forward(const MLP *mlp, const Vector *input, CaiStatus *status) {
    if (!mlp || !mlp->layers || mlp->num_layers == 0 || !input) { set_status(status, CAI_ERR_NULL); return NULL; }
    if (!vec_is_finite(input)) { set_status(status, CAI_ERR_NONFINITE); return NULL; }
    Vector *current = vec_create(input->size);
    if (!current) { set_status(status, CAI_ERR_ALLOC); return NULL; }
    for (size_t i = 0; i < input->size; ++i) current->data[i] = input->data[i];
    for (size_t i = 0; i < mlp->num_layers; ++i) {
        if (!mlp->layers[i]) { vec_free(current); set_status(status, CAI_ERR_NULL); return NULL; }
        CaiStatus st = CAI_OK;
        Vector *next = dense_forward(mlp->layers[i], current, &st);
        vec_free(current);
        if (!next) { set_status(status, st); return NULL; }
        current = next;
    }
    set_status(status, CAI_OK);
    return current;
}

static void free_cache_arrays(Vector **inputs, Vector **z_vecs, Vector **a_vecs, Vector **out_vecs, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (inputs) vec_free(inputs[i]);
        if (z_vecs) vec_free(z_vecs[i]);
        if (a_vecs) vec_free(a_vecs[i]);
        if (out_vecs) vec_free(out_vecs[i]);
    }
    free(inputs); free(z_vecs); free(a_vecs); free(out_vecs);
}

CaiStatus mlp_train_step_momentum(MLP *mlp,
                                  const Vector *input,
                                  const Vector *target,
                                  float learning_rate,
                                  float momentum,
                                  float *loss_out) {
    if (!mlp || !mlp->layers || mlp->num_layers == 0 || !input || !input->data || !target || !target->data) return CAI_ERR_NULL;
    if (!isfinite(learning_rate) || learning_rate <= 0.0f) return CAI_ERR_INVALID_ARG;
    if (!isfinite(momentum) || momentum < 0.0f || momentum >= 1.0f) return CAI_ERR_INVALID_ARG;
    if (!vec_is_finite(input) || !vec_is_finite(target)) return CAI_ERR_NONFINITE;
    size_t L = mlp->num_layers;
    DenseLayer *last_layer = mlp->layers[L - 1];
    if (!last_layer || input->size != mlp->layers[0]->input_size || target->size != last_layer->output_size) return CAI_ERR_DIM;
    for (size_t l = 0; l < L; ++l) {
        DenseLayer *layer = mlp->layers[l];
        if (!layer || !layer->weights || !layer->bias || !layer->vel_weights || !layer->vel_bias) return CAI_ERR_NULL;
        if (!mat_is_finite(layer->weights) || !vec_is_finite(layer->bias) ||
            !mat_is_finite(layer->vel_weights) || !vec_is_finite(layer->vel_bias)) return CAI_ERR_NONFINITE;
        if (layer->activation && !layer->activation_deriv) layer->activation_deriv = act_get_deriv(layer->activation);
        if (layer->activation && !layer->activation_deriv) return CAI_ERR_INVALID_ARG;
        if (l > 0 && layer->input_size != mlp->layers[l - 1]->output_size) return CAI_ERR_DIM;
    }
    Vector **inputs = (Vector**)calloc(L, sizeof(Vector*));
    Vector **z_vecs = (Vector**)calloc(L, sizeof(Vector*));
    Vector **a_vecs = (Vector**)calloc(L, sizeof(Vector*));
    Vector **out_vecs = (Vector**)calloc(L, sizeof(Vector*));
    if (!inputs || !z_vecs || !a_vecs || !out_vecs) {
        free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_ALLOC;
    }
    for (size_t l = 0; l < L; ++l) {
        DenseLayer *layer = mlp->layers[l];
        const Vector *x_cur = (l == 0) ? input : out_vecs[l - 1];
        inputs[l] = vec_create(x_cur->size); z_vecs[l] = vec_create(layer->output_size);
        a_vecs[l] = vec_create(layer->output_size); out_vecs[l] = vec_create(layer->output_size);
        if (!inputs[l] || !z_vecs[l] || !a_vecs[l] || !out_vecs[l]) {
            free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_ALLOC;
        }
        for (size_t j = 0; j < x_cur->size; ++j) inputs[l]->data[j] = x_cur->data[j];
        for (size_t i = 0; i < layer->output_size; ++i) {
            double sum = (double)layer->bias->data[i];
            for (size_t j = 0; j < layer->input_size; ++j) {
                sum += (double)layer->weights->data[i * layer->input_size + j] * (double)x_cur->data[j];
            }
            float z_val = (float)sum;
            if (!isfinite(z_val)) { free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE; }
            z_vecs[l]->data[i] = z_val;
            float a_val = layer->activation ? layer->activation(z_val) : z_val;
            if (!isfinite(a_val)) { free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE; }
            a_vecs[l]->data[i] = a_val; out_vecs[l]->data[i] = a_val;
        }
        if (layer->use_softmax && vec_softmax(out_vecs[l]) != CAI_OK) {
            free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE;
        }
    }
    Vector *final_out = out_vecs[L - 1];
    double mse = 0.0;
    for (size_t i = 0; i < final_out->size; ++i) {
        double diff = (double)final_out->data[i] - (double)target->data[i];
        mse += 0.5 * diff * diff;
    }
    if (!isfinite(mse)) { free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE; }
    if (loss_out) *loss_out = (float)mse;

    Vector *d_out = vec_create(final_out->size);
    if (!d_out) { free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_ALLOC; }
    for (size_t i = 0; i < final_out->size; ++i) d_out->data[i] = final_out->data[i] - target->data[i];

    for (size_t idx = L; idx > 0; --idx) {
        size_t l = idx - 1;
        DenseLayer *layer = mlp->layers[l];
        Vector *d_a = vec_create(layer->output_size);
        Vector *d_z = vec_create(layer->output_size);
        Vector *d_prev_out = (l > 0) ? vec_create(layer->input_size) : NULL;
        if (!d_a || !d_z || (l > 0 && !d_prev_out)) {
            vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
            free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_ALLOC;
        }
        if (layer->use_softmax) {
            double dot = 0.0;
            for (size_t k = 0; k < layer->output_size; ++k) dot += (double)d_out->data[k] * (double)out_vecs[l]->data[k];
            for (size_t i = 0; i < layer->output_size; ++i) {
                double val = (double)out_vecs[l]->data[i] * ((double)d_out->data[i] - dot);
                if (!isfinite(val)) {
                    vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE;
                }
                d_a->data[i] = (float)val;
            }
        } else {
            for (size_t i = 0; i < layer->output_size; ++i) d_a->data[i] = d_out->data[i];
        }
        for (size_t i = 0; i < layer->output_size; ++i) {
            float deriv = layer->activation ? layer->activation_deriv(z_vecs[l]->data[i]) : 1.0f;
            double dz = (double)d_a->data[i] * (double)deriv;
            if (!isfinite(deriv) || !isfinite(dz)) {
                vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE;
            }
            d_z->data[i] = (float)dz;
        }
        if (d_prev_out) {
            for (size_t j = 0; j < layer->input_size; ++j) {
                double sum = 0.0;
                for (size_t i = 0; i < layer->output_size; ++i) {
                    sum += (double)layer->weights->data[i * layer->input_size + j] * (double)d_z->data[i];
                }
                if (!isfinite(sum)) {
                    vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE;
                }
                d_prev_out->data[j] = (float)sum;
            }
        }
        for (size_t i = 0; i < layer->output_size; ++i) {
            double vb = (double)momentum * (double)layer->vel_bias->data[i] +
                        (double)learning_rate * (double)d_z->data[i];
            double new_b = (double)layer->bias->data[i] - vb;
            if (!isfinite(vb) || !isfinite(new_b)) {
                vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE;
            }
            layer->vel_bias->data[i] = (float)vb;
            layer->bias->data[i] = (float)new_b;
            for (size_t j = 0; j < layer->input_size; ++j) {
                size_t idx_w = i * layer->input_size + j;
                double grad_w = (double)d_z->data[i] * (double)inputs[l]->data[j];
                double vw = (double)momentum * (double)layer->vel_weights->data[idx_w] +
                            (double)learning_rate * grad_w;
                double new_w = (double)layer->weights->data[idx_w] - vw;
                if (!isfinite(vw) || !isfinite(new_w)) {
                    vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L); return CAI_ERR_NONFINITE;
                }
                layer->vel_weights->data[idx_w] = (float)vw;
                layer->weights->data[idx_w] = (float)new_w;
            }
        }
        vec_free(d_a); vec_free(d_z); vec_free(d_out);
        d_out = d_prev_out;
    }
    vec_free(d_out);
    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
    return CAI_OK;
}

CaiStatus mlp_train_step(MLP *mlp,
                         const Vector *input,
                         const Vector *target,
                         float learning_rate,
                         float *loss_out) {
    return mlp_train_step_momentum(mlp, input, target, learning_rate, 0.0f, loss_out);
}

CaiStatus mlp_save(const MLP *mlp, const char *path) {
    if (!mlp || !mlp->layers || mlp->num_layers == 0 || !path || path[0] == '\0') return CAI_ERR_NULL;
    for (size_t i = 0; i < mlp->num_layers; ++i) {
        const DenseLayer *layer = mlp->layers[i];
        if (!layer || !layer->weights || !layer->weights->data || !layer->bias || !layer->bias->data) return CAI_ERR_NULL;
        if (layer->input_size == 0 || layer->output_size == 0) return CAI_ERR_DIM;
        if (layer->input_size > SIZE_MAX / layer->output_size) return CAI_ERR_DIM;
        size_t w_count = layer->output_size * layer->input_size;
        if (w_count > SIZE_MAX / sizeof(float) || layer->output_size > SIZE_MAX / sizeof(float)) return CAI_ERR_DIM;
        if (!mat_is_finite(layer->weights) || !vec_is_finite(layer->bias)) return CAI_ERR_NONFINITE;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) return CAI_ERR_IO;
    CaiFileHeader hdr = { CAI_MODEL_MAGIC, CAI_MODEL_VERSION, (uint64_t)mlp->num_layers };
    if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1 || ferror(fp)) { fclose(fp); return CAI_ERR_IO; }
    for (size_t i = 0; i < mlp->num_layers; ++i) {
        const DenseLayer *layer = mlp->layers[i];
        CaiLayerHeader lhdr = { (uint64_t)layer->input_size, (uint64_t)layer->output_size,
                                act_to_id(layer->activation), layer->use_softmax ? 1u : 0u };
        if (fwrite(&lhdr, sizeof(lhdr), 1, fp) != 1 || ferror(fp)) { fclose(fp); return CAI_ERR_IO; }
        size_t w_count = layer->output_size * layer->input_size;
        if (fwrite(layer->weights->data, sizeof(float), w_count, fp) != w_count ||
            fwrite(layer->bias->data, sizeof(float), layer->output_size, fp) != layer->output_size ||
            ferror(fp)) {
            fclose(fp); return CAI_ERR_IO;
        }
    }
    return (fclose(fp) == 0) ? CAI_OK : CAI_ERR_IO;
}

MLP* mlp_load(const char *path, CaiStatus *status) {
    if (!path || path[0] == '\0') { set_status(status, CAI_ERR_NULL); return NULL; }
    FILE *fp = fopen(path, "rb");
    if (!fp) { set_status(status, CAI_ERR_IO); return NULL; }
    CaiFileHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || ferror(fp)) { fclose(fp); set_status(status, CAI_ERR_IO); return NULL; }
    if (hdr.magic != CAI_MODEL_MAGIC || hdr.version != CAI_MODEL_VERSION) { fclose(fp); set_status(status, CAI_ERR_FORMAT); return NULL; }
    if (hdr.num_layers == 0 || hdr.num_layers > (size_t)(SIZE_MAX / sizeof(DenseLayer*))) { fclose(fp); set_status(status, CAI_ERR_DIM); return NULL; }
    CaiStatus mlp_st = CAI_OK;
    MLP *mlp = mlp_create((size_t)hdr.num_layers, &mlp_st);
    if (!mlp) { fclose(fp); set_status(status, mlp_st); return NULL; }
    for (size_t i = 0; i < mlp->num_layers; ++i) {
        CaiLayerHeader lhdr;
        if (fread(&lhdr, sizeof(lhdr), 1, fp) != 1 || ferror(fp)) { mlp_free(mlp); fclose(fp); set_status(status, CAI_ERR_IO); return NULL; }
        if (lhdr.input_size == 0 || lhdr.output_size == 0 ||
            lhdr.input_size > (uint64_t)SIZE_MAX || lhdr.output_size > (uint64_t)SIZE_MAX ||
            lhdr.input_size > (uint64_t)(SIZE_MAX / lhdr.output_size) ||
            (lhdr.input_size * lhdr.output_size) > (uint64_t)(SIZE_MAX / sizeof(float)) ||
            lhdr.output_size > (uint64_t)(SIZE_MAX / sizeof(float))) {
            mlp_free(mlp); fclose(fp); set_status(status, CAI_ERR_DIM); return NULL;
        }
        bool act_valid = false;
        ActivationFn act_fn = id_to_act(lhdr.act_id, &act_valid);
        if (!act_valid || (lhdr.use_softmax != 0u && lhdr.use_softmax != 1u)) {
            mlp_free(mlp); fclose(fp); set_status(status, CAI_ERR_FORMAT); return NULL;
        }
        CaiStatus l_st = CAI_OK;
        DenseLayer *layer = dense_create((size_t)lhdr.input_size, (size_t)lhdr.output_size, act_fn, lhdr.use_softmax == 1u, &l_st);
        if (!layer) { mlp_free(mlp); fclose(fp); set_status(status, l_st); return NULL; }
        size_t w_count = layer->output_size * layer->input_size;
        if (fread(layer->weights->data, sizeof(float), w_count, fp) != w_count ||
            fread(layer->bias->data, sizeof(float), layer->output_size, fp) != layer->output_size ||
            ferror(fp)) {
            dense_free(layer); mlp_free(mlp); fclose(fp); set_status(status, CAI_ERR_IO); return NULL;
        }
        if (!mat_is_finite(layer->weights) || !vec_is_finite(layer->bias)) {
            dense_free(layer); mlp_free(mlp); fclose(fp); set_status(status, CAI_ERR_NONFINITE); return NULL;
        }
        mlp->layers[i] = layer;
    }
    if (fclose(fp) != 0) { mlp_free(mlp); set_status(status, CAI_ERR_IO); return NULL; }
    set_status(status, CAI_OK);
    return mlp;
}

static unsigned int cai_next_seed(unsigned int *seed) {
    unsigned int s = (seed && *seed != 0u) ? *seed : 123456789u;
    s = s * 1103515245u + 12345u;
    if (s == 0u) s = 1u;
    if (seed) *seed = s;
    return s;
}

CaiStatus mlp_fit_momentum(MLP *mlp,
                           const Vector * const *inputs,
                           const Vector * const *targets,
                           size_t num_samples,
                           size_t epochs,
                           float learning_rate,
                           float momentum,
                           bool shuffle,
                           unsigned int *seed,
                           float *final_loss_out) {
    if (!mlp || !inputs || !targets) return CAI_ERR_NULL;
    if (num_samples == 0 || epochs == 0) return CAI_ERR_DIM;
    if (!isfinite(learning_rate) || learning_rate <= 0.0f) return CAI_ERR_INVALID_ARG;
    if (!isfinite(momentum) || momentum < 0.0f || momentum >= 1.0f) return CAI_ERR_INVALID_ARG;
    for (size_t n = 0; n < num_samples; ++n) {
        if (!inputs[n] || !targets[n]) return CAI_ERR_NULL;
    }

    size_t *order = (size_t*)malloc(num_samples * sizeof(size_t));
    if (!order) return CAI_ERR_ALLOC;
    for (size_t n = 0; n < num_samples; ++n) order[n] = n;

    double last_epoch_loss = 0.0;
    for (size_t ep = 0; ep < epochs; ++ep) {
        if (shuffle && num_samples > 1) {
            for (size_t i = num_samples - 1; i > 0; --i) {
                unsigned int r = cai_next_seed(seed);
                size_t j = (size_t)(r % (unsigned int)(i + 1));
                size_t tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
        double epoch_loss = 0.0;
        for (size_t k = 0; k < num_samples; ++k) {
            size_t idx = order[k];
            float step_loss = 0.0f;
            CaiStatus st = mlp_train_step_momentum(mlp, inputs[idx], targets[idx], learning_rate, momentum, &step_loss);
            if (st != CAI_OK) { free(order); return st; }
            if (!isfinite(step_loss)) { free(order); return CAI_ERR_NONFINITE; }
            epoch_loss += (double)step_loss;
        }
        last_epoch_loss = epoch_loss / (double)num_samples;
        if (!isfinite(last_epoch_loss)) { free(order); return CAI_ERR_NONFINITE; }
    }

    free(order);
    if (final_loss_out) *final_loss_out = (float)last_epoch_loss;
    return CAI_OK;
}

CaiStatus mlp_fit(MLP *mlp,
                  const Vector * const *inputs,
                  const Vector * const *targets,
                  size_t num_samples,
                  size_t epochs,
                  float learning_rate,
                  bool shuffle,
                  unsigned int *seed,
                  float *final_loss_out) {
    return mlp_fit_momentum(mlp, inputs, targets, num_samples, epochs, learning_rate, 0.0f, shuffle, seed, final_loss_out);
}
