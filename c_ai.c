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
    for (size_t r = 0; r < output_size; ++r) {
        for (size_t c = 0; c < input_size; ++c) {
            int idx_sc = (int)(r * input_size + c) - 1;
            layer->weights->data[r * input_size + c] = 0.05f * (float)idx_sc;
        }
    }
    if (vec_fill(layer->bias, 0.0f) != CAI_OK ||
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

typedef struct {
    size_t num_layers;
    float **z;
    float **a;
    float **out;
    float **d_a;
    float **d_z;
    float **d_out;
    size_t *sizes;
} TrainWorkspace;

static void train_workspace_free(TrainWorkspace *ws) {
    if (!ws) return;
    for (size_t l = 0; l < ws->num_layers; ++l) {
        if (ws->z) free(ws->z[l]);
        if (ws->a) free(ws->a[l]);
        if (ws->out) free(ws->out[l]);
        if (ws->d_a) free(ws->d_a[l]);
        if (ws->d_z) free(ws->d_z[l]);
        if (ws->d_out) free(ws->d_out[l]);
    }
    free(ws->z);
    free(ws->a);
    free(ws->out);
    free(ws->d_a);
    free(ws->d_z);
    free(ws->d_out);
    free(ws->sizes);
    free(ws);
}

static TrainWorkspace* train_workspace_create(const MLP *mlp, CaiStatus *status) {
    if (!mlp || !mlp->layers || mlp->num_layers == 0) {
        if (status) *status = CAI_ERR_NULL;
        return NULL;
    }
    size_t L = mlp->num_layers;
    TrainWorkspace *ws = (TrainWorkspace*)calloc(1, sizeof(TrainWorkspace));
    if (!ws) {
        if (status) *status = CAI_ERR_ALLOC;
        return NULL;
    }
    ws->num_layers = L;
    ws->sizes = (size_t*)calloc(L, sizeof(size_t));
    ws->z     = (float**)calloc(L, sizeof(float*));
    ws->a     = (float**)calloc(L, sizeof(float*));
    ws->out   = (float**)calloc(L, sizeof(float*));
    ws->d_a   = (float**)calloc(L, sizeof(float*));
    ws->d_z   = (float**)calloc(L, sizeof(float*));
    ws->d_out = (float**)calloc(L, sizeof(float*));
    if (!ws->sizes || !ws->z || !ws->a || !ws->out || !ws->d_a || !ws->d_z || !ws->d_out) {
        train_workspace_free(ws);
        if (status) *status = CAI_ERR_ALLOC;
        return NULL;
    }
    for (size_t l = 0; l < L; ++l) {
        const DenseLayer *layer = mlp->layers[l];
        if (!layer || layer->output_size == 0) {
            train_workspace_free(ws);
            if (status) *status = CAI_ERR_DIM;
            return NULL;
        }
        size_t n = layer->output_size;
        ws->sizes[l] = n;
        ws->z[l]     = (float*)malloc(n * sizeof(float));
        ws->a[l]     = (float*)malloc(n * sizeof(float));
        ws->out[l]   = (float*)malloc(n * sizeof(float));
        ws->d_a[l]   = (float*)malloc(n * sizeof(float));
        ws->d_z[l]   = (float*)malloc(n * sizeof(float));
        ws->d_out[l] = (float*)malloc(n * sizeof(float));
        if (!ws->z[l] || !ws->a[l] || !ws->out[l] || !ws->d_a[l] || !ws->d_z[l] || !ws->d_out[l]) {
            train_workspace_free(ws);
            if (status) *status = CAI_ERR_ALLOC;
            return NULL;
        }
    }
    if (status) *status = CAI_OK;
    return ws;
}

static CaiStatus mlp_train_step_ws(MLP *mlp,
                                     const Vector *input,
                                     const Vector *target,
                                     float learning_rate,
                                     float momentum,
                                     TrainWorkspace *ws,
                                     float *loss_out) {
    if (!mlp || !mlp->layers || mlp->num_layers == 0 || !input || !input->data || !target || !target->data || !ws) {
        return CAI_ERR_NULL;
    }
    if (!isfinite(learning_rate) || learning_rate <= 0.0f ||
        !isfinite(momentum) || momentum < 0.0f || momentum >= 1.0f) {
        return CAI_ERR_INVALID_ARG;
    }
    size_t L = mlp->num_layers;
    DenseLayer *last_layer = mlp->layers[L - 1];
    if (!last_layer || !last_layer->output_size) return CAI_ERR_DIM;
    if (!mlp->layers[0] || input->size == 0 || target->size == 0 ||
        input->size != mlp->layers[0]->input_size ||
        target->size != last_layer->output_size) {
        return CAI_ERR_DIM;
    }
    if (!ws->sizes || !ws->z || !ws->a || !ws->out || !ws->d_a || !ws->d_z || !ws->d_out) return CAI_ERR_NULL;
    if (ws->num_layers != L) return CAI_ERR_DIM;
    for (size_t l = 0; l < L; ++l) {
        DenseLayer *layer = mlp->layers[l];
        if (!layer || !layer->weights || !layer->weights->data || !layer->bias || !layer->bias->data ||
            !layer->vel_weights || !layer->vel_weights->data || !layer->vel_bias || !layer->vel_bias->data) return CAI_ERR_NULL;
        if (!ws->z[l] || !ws->a[l] || !ws->out[l] || !ws->d_a[l] || !ws->d_z[l] || !ws->d_out[l]) return CAI_ERR_NULL;
        if (ws->sizes[l] != layer->output_size) return CAI_ERR_DIM;
        if (!mat_is_finite(layer->weights) || !vec_is_finite(layer->bias) ||
            !mat_is_finite(layer->vel_weights) || !vec_is_finite(layer->vel_bias)) return CAI_ERR_NONFINITE;
        if (layer->activation && !layer->activation_deriv) layer->activation_deriv = act_get_deriv(layer->activation);
        if (layer->activation && !layer->activation_deriv) return CAI_ERR_INVALID_ARG;
        if (l > 0 && layer->input_size != mlp->layers[l - 1]->output_size) return CAI_ERR_DIM;
    }
    for (size_t l = 0; l < L; ++l) {
        DenseLayer *layer = mlp->layers[l];
        size_t in_sz = layer->input_size;
        size_t out_sz = layer->output_size;
        const float *x_data = (l == 0) ? input->data : ws->out[l - 1];
        for (size_t i = 0; i < out_sz; ++i) {
            float sum = layer->bias->data[i];
            const float *w_row = &layer->weights->data[i * in_sz];
            for (size_t j = 0; j < in_sz; ++j) {
                sum += w_row[j] * x_data[j];
            }
            float z_val = sum;
            if (!isfinite(z_val)) return CAI_ERR_NONFINITE;
            ws->z[l][i] = z_val;
            float a_val = layer->activation ? layer->activation(z_val) : z_val;
            if (!isfinite(a_val)) return CAI_ERR_NONFINITE;
            ws->a[l][i] = a_val;
            ws->out[l][i] = a_val;
        }
        if (layer->use_softmax) {
            Vector v_out = { out_sz, ws->out[l] };
            if (vec_softmax(&v_out) != CAI_OK || !vec_is_finite(&v_out)) return CAI_ERR_NONFINITE;
        }
    }
    const float *final_out = ws->out[L - 1];
    size_t final_sz = last_layer->output_size;
    double mse = 0.0;
    for (size_t i = 0; i < final_sz; ++i) {
        double diff = (double)final_out[i] - (double)target->data[i];
        mse += 0.5 * diff * diff;
        ws->d_out[L - 1][i] = (float)diff;
    }
    if (!isfinite(mse)) return CAI_ERR_NONFINITE;
    if (loss_out) *loss_out = (float)mse;
    for (size_t idx = L; idx > 0; --idx) {
        size_t l = idx - 1;
        DenseLayer *layer = mlp->layers[l];
        size_t in_sz = layer->input_size;
        size_t out_sz = layer->output_size;
        const float *cur_d_out = ws->d_out[l];
        if (layer->use_softmax) {
            double dot = 0.0;
            for (size_t k = 0; k < out_sz; ++k) dot += (double)cur_d_out[k] * (double)ws->out[l][k];
            for (size_t i = 0; i < out_sz; ++i) {
                double val = (double)ws->out[l][i] * ((double)cur_d_out[i] - dot);
                if (!isfinite(val)) return CAI_ERR_NONFINITE;
                ws->d_a[l][i] = (float)val;
            }
        } else {
            for (size_t i = 0; i < out_sz; ++i) ws->d_a[l][i] = cur_d_out[i];
        }
        for (size_t i = 0; i < out_sz; ++i) {
            float deriv = layer->activation ? layer->activation_deriv(ws->z[l][i]) : 1.0f;
            double dz = (double)ws->d_a[l][i] * (double)deriv;
            if (!isfinite(deriv) || !isfinite(dz)) return CAI_ERR_NONFINITE;
            ws->d_z[l][i] = (float)dz;
        }
        if (l > 0) {
            float *prev_d_out = ws->d_out[l - 1];
            for (size_t j = 0; j < in_sz; ++j) prev_d_out[j] = 0.0f;
            for (size_t i = 0; i < out_sz; ++i) {
            const float *w_row = &layer->weights->data[i * in_sz];
                float dz_i = ws->d_z[l][i];
                for (size_t j = 0; j < in_sz; ++j) {
                    prev_d_out[j] += w_row[j] * dz_i;
                }
            }
            for (size_t j = 0; j < in_sz; ++j) {
                if (!isfinite(prev_d_out[j])) return CAI_ERR_NONFINITE;
            }
        }
        const float *x_in = (l == 0) ? input->data : ws->out[l - 1];
        for (size_t i = 0; i < out_sz; ++i) {
            float *w_row = &layer->weights->data[i * in_sz];
            float *vw_row = &layer->vel_weights->data[i * in_sz];
            float dz_i = ws->d_z[l][i];
            for (size_t j = 0; j < in_sz; ++j) {
                double grad_w = (double)dz_i * (double)x_in[j];
                double vw_d = (double)momentum * (double)vw_row[j] + (double)learning_rate * grad_w;
                double nw_d = (double)w_row[j] - vw_d;
                if (!isfinite(vw_d) || !isfinite(nw_d)) return CAI_ERR_NONFINITE;
                vw_row[j] = (float)vw_d;
                w_row[j] = (float)nw_d;
            }
        }
        for (size_t i = 0; i < out_sz; ++i) {
            float vb = momentum * layer->vel_bias->data[i] + learning_rate * ws->d_z[l][i];
            float new_b = layer->bias->data[i] - vb;
            if (!isfinite(vb) || !isfinite(new_b)) return CAI_ERR_NONFINITE;
            layer->vel_bias->data[i] = vb;
            layer->bias->data[i] = new_b;
        }
    }
    return CAI_OK;
}

CaiStatus mlp_train_step_momentum(MLP *mlp,
                                  const Vector *input,
                                  const Vector *target,
                                  float learning_rate,
                                  float momentum,
                                  float *loss_out) {
    CaiStatus ws_st = CAI_OK;
    TrainWorkspace *ws = train_workspace_create(mlp, &ws_st);
    if (!ws) return ws_st;
    CaiStatus st = mlp_train_step_ws(mlp, input, target, learning_rate, momentum, ws, loss_out);
    train_workspace_free(ws);
    return st;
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

    CaiStatus ws_st = CAI_OK;
    TrainWorkspace *ws = train_workspace_create(mlp, &ws_st);
    if (!ws) {
        free(order);
        return ws_st;
    }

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
            CaiStatus st = mlp_train_step_ws(mlp, inputs[idx], targets[idx], learning_rate, momentum, ws, &step_loss);
            if (st != CAI_OK) { train_workspace_free(ws); free(order); return st; }
            if (!isfinite(step_loss)) { train_workspace_free(ws); free(order); return CAI_ERR_NONFINITE; }
            epoch_loss += (double)step_loss;
        }
        last_epoch_loss = epoch_loss / (double)num_samples;
        if (!isfinite(last_epoch_loss)) { train_workspace_free(ws); free(order); return CAI_ERR_NONFINITE; }
    }

    free(order);
    if (final_loss_out) *final_loss_out = (float)last_epoch_loss;
    train_workspace_free(ws);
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
