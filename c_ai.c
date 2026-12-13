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
    if (!isfinite(x)) return NAN;
    return x;
}

float act_linear_deriv(float x) {
    if (!isfinite(x)) return NAN;
    return 1.0f;
}

float act_relu(float x) {
    if (!isfinite(x)) return NAN;
    return x > 0.0f ? x : 0.0f;
}

float act_relu_deriv(float x) {
    if (!isfinite(x)) return NAN;
    return x > 0.0f ? 1.0f : 0.0f;
}

float act_leaky_relu(float x) {
    if (!isfinite(x)) return NAN;
    return x > 0.0f ? x : LEAKY_RELU_ALPHA * x;
}

float act_leaky_relu_deriv(float x) {
    if (!isfinite(x)) return NAN;
    return x > 0.0f ? 1.0f : LEAKY_RELU_ALPHA;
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

float act_sigmoid_deriv(float x) {
    float s = act_sigmoid(x);
    if (!isfinite(s)) return NAN;
    return s * (1.0f - s);
}

float act_tanh(float x) {
    if (!isfinite(x)) return NAN;
    return tanhf(x);
}

float act_tanh_deriv(float x) {
    float t = tanhf(x);
    if (!isfinite(t)) return NAN;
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
                         ActivationFn act_fn,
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
    layer->activation_deriv = act_get_deriv(act_fn);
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

static void free_cache_arrays(Vector **inputs,
                              Vector **z_vecs,
                              Vector **a_vecs,
                              Vector **out_vecs,
                              size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (inputs) vec_free(inputs[i]);
        if (z_vecs) vec_free(z_vecs[i]);
        if (a_vecs) vec_free(a_vecs[i]);
        if (out_vecs) vec_free(out_vecs[i]);
    }
    free(inputs);
    free(z_vecs);
    free(a_vecs);
    free(out_vecs);
}

CaiStatus mlp_train_step(MLP *mlp,
                         const Vector *input,
                         const Vector *target,
                         float learning_rate,
                         float *loss_out) {
    if (!mlp || !mlp->layers || mlp->num_layers == 0 || !input || !input->data || !target || !target->data) {
        return CAI_ERR_NULL;
    }
    if (!isfinite(learning_rate) || learning_rate <= 0.0f) {
        return CAI_ERR_INVALID_ARG;
    }
    if (!vec_is_finite(input) || !vec_is_finite(target)) {
        return CAI_ERR_NONFINITE;
    }

    size_t L = mlp->num_layers;
    DenseLayer *last_layer = mlp->layers[L - 1];
    if (!last_layer || input->size != mlp->layers[0]->input_size || target->size != last_layer->output_size) {
        return CAI_ERR_DIM;
    }

    for (size_t l = 0; l < L; ++l) {
        DenseLayer *layer = mlp->layers[l];
        if (!layer || !layer->weights || !layer->bias) return CAI_ERR_NULL;
        if (!mat_is_finite(layer->weights) || !vec_is_finite(layer->bias)) return CAI_ERR_NONFINITE;
        if (layer->activation && !layer->activation_deriv) {
            layer->activation_deriv = act_get_deriv(layer->activation);
        }
        if (layer->activation && !layer->activation_deriv) {
            return CAI_ERR_INVALID_ARG;
        }
        if (l > 0 && layer->input_size != mlp->layers[l - 1]->output_size) {
            return CAI_ERR_DIM;
        }
    }

    Vector **inputs = (Vector**)calloc(L, sizeof(Vector*));
    Vector **z_vecs = (Vector**)calloc(L, sizeof(Vector*));
    Vector **a_vecs = (Vector**)calloc(L, sizeof(Vector*));
    Vector **out_vecs = (Vector**)calloc(L, sizeof(Vector*));
    if (!inputs || !z_vecs || !a_vecs || !out_vecs) {
        free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
        return CAI_ERR_ALLOC;
    }

    /* 1. عبور رو به جلو و ذخیره مقادیر میانی */
    for (size_t l = 0; l < L; ++l) {
        DenseLayer *layer = mlp->layers[l];
        const Vector *x_cur = (l == 0) ? input : out_vecs[l - 1];

        inputs[l] = vec_create(x_cur->size);
        z_vecs[l] = vec_create(layer->output_size);
        a_vecs[l] = vec_create(layer->output_size);
        out_vecs[l] = vec_create(layer->output_size);
        if (!inputs[l] || !z_vecs[l] || !a_vecs[l] || !out_vecs[l]) {
            free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
            return CAI_ERR_ALLOC;
        }

        for (size_t j = 0; j < x_cur->size; ++j) {
            inputs[l]->data[j] = x_cur->data[j];
        }

        for (size_t i = 0; i < layer->output_size; ++i) {
            double sum = (double)layer->bias->data[i];
            for (size_t j = 0; j < layer->input_size; ++j) {
                sum += (double)layer->weights->data[i * layer->input_size + j] * (double)x_cur->data[j];
            }
            float z_val = (float)sum;
            if (!isfinite(z_val)) {
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                return CAI_ERR_NONFINITE;
            }
            z_vecs[l]->data[i] = z_val;

            float a_val = layer->activation ? layer->activation(z_val) : z_val;
            if (!isfinite(a_val)) {
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                return CAI_ERR_NONFINITE;
            }
            a_vecs[l]->data[i] = a_val;
            out_vecs[l]->data[i] = a_val;
        }

        if (layer->use_softmax) {
            CaiStatus sm_st = vec_softmax(out_vecs[l]);
            if (sm_st != CAI_OK) {
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                return sm_st;
            }
        }
    }

    /* 2. محاسبه خطای MSE روی خروجی نهایی */
    Vector *final_out = out_vecs[L - 1];
    double mse = 0.0;
    for (size_t i = 0; i < final_out->size; ++i) {
        double diff = (double)final_out->data[i] - (double)target->data[i];
        mse += 0.5 * diff * diff;
    }
    if (!isfinite(mse)) {
        free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
        return CAI_ERR_NONFINITE;
    }
    if (loss_out) {
        *loss_out = (float)mse;
    }

    /* 3. پس‌انتشار خطا از آخرین لایه به لایه اول */
    Vector *d_out = vec_create(final_out->size);
    if (!d_out) {
        free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
        return CAI_ERR_ALLOC;
    }

    for (size_t i = 0; i < final_out->size; ++i) {
        d_out->data[i] = final_out->data[i] - target->data[i];
    }

    for (size_t idx = L; idx > 0; --idx) {
        size_t l = idx - 1;
        DenseLayer *layer = mlp->layers[l];

        Vector *d_a = vec_create(layer->output_size);
        Vector *d_z = vec_create(layer->output_size);
        Vector *d_prev_out = (l > 0) ? vec_create(layer->input_size) : NULL;
        if (!d_a || !d_z || (l > 0 && !d_prev_out)) {
            vec_free(d_a);
            vec_free(d_z);
            vec_free(d_prev_out);
            vec_free(d_out);
            free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
            return CAI_ERR_ALLOC;
        }

        if (layer->use_softmax) {
            double dot = 0.0;
            for (size_t k = 0; k < layer->output_size; ++k) {
                dot += (double)d_out->data[k] * (double)out_vecs[l]->data[k];
            }
            for (size_t i = 0; i < layer->output_size; ++i) {
                double val = (double)out_vecs[l]->data[i] * ((double)d_out->data[i] - dot);
                if (!isfinite(val)) {
                    vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                    return CAI_ERR_NONFINITE;
                }
                d_a->data[i] = (float)val;
            }
        } else {
            for (size_t i = 0; i < layer->output_size; ++i) {
                d_a->data[i] = d_out->data[i];
            }
        }

        for (size_t i = 0; i < layer->output_size; ++i) {
            float deriv = layer->activation ? layer->activation_deriv(z_vecs[l]->data[i]) : 1.0f;
            if (!isfinite(deriv)) {
                vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                return CAI_ERR_NONFINITE;
            }
            double dz = (double)d_a->data[i] * (double)deriv;
            if (!isfinite(dz)) {
                vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                return CAI_ERR_NONFINITE;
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
                    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                    return CAI_ERR_NONFINITE;
                }
                d_prev_out->data[j] = (float)sum;
            }
        }

        /* به‌روزرسانی وزن‌ها و بایاس‌ها با گرادیان‌کاهش ساده (SGD) */
        for (size_t i = 0; i < layer->output_size; ++i) {
            double new_b = (double)layer->bias->data[i] - (double)learning_rate * (double)d_z->data[i];
            if (!isfinite(new_b)) {
                vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                return CAI_ERR_NONFINITE;
            }
            layer->bias->data[i] = (float)new_b;

            for (size_t j = 0; j < layer->input_size; ++j) {
                size_t idx_w = i * layer->input_size + j;
                double grad_w = (double)d_z->data[i] * (double)inputs[l]->data[j];
                double new_w = (double)layer->weights->data[idx_w] - (double)learning_rate * grad_w;
                if (!isfinite(new_w)) {
                    vec_free(d_a); vec_free(d_z); vec_free(d_prev_out); vec_free(d_out);
                    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
                    return CAI_ERR_NONFINITE;
                }
                layer->weights->data[idx_w] = (float)new_w;
            }
        }

        vec_free(d_a);
        vec_free(d_z);
        vec_free(d_out);
        d_out = d_prev_out;
    }

    vec_free(d_out);
    free_cache_arrays(inputs, z_vecs, a_vecs, out_vecs, L);
    return CAI_OK;
}
