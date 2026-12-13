#include "c_ai.h"
#include <stdio.h>

static void print_vec(const char *title, const Vector *v) {
    if (!v) return;
    printf("%s:\n", title);
    for (size_t i = 0; i < v->size; ++i) {
        printf("  [%zu] = %.4f\n", i, v->data[i]);
    }
}

int main(void) {
    Vector *input = vec_create(3);
    input->data[0] = 1.0f;
    input->data[1] = 2.0f;
    input->data[2] = -5.0f;

    DenseLayer *l_linear = dense_create(3, 2, act_linear);
    DenseLayer *l_relu   = dense_create(3, 2, act_relu);
    DenseLayer *l_leaky  = dense_create(3, 2, act_leaky_relu);
    DenseLayer *l_tanh   = dense_create(3, 2, act_tanh);
    DenseLayer *l_sig    = dense_create(3, 2, act_sigmoid);

    Vector *o_linear = dense_forward(l_linear, input);
    Vector *o_relu   = dense_forward(l_relu, input);
    Vector *o_leaky  = dense_forward(l_leaky, input);
    Vector *o_tanh   = dense_forward(l_tanh, input);
    Vector *o_sig    = dense_forward(l_sig, input);

    print_vec("Linear", o_linear);
    print_vec("ReLU", o_relu);
    print_vec("Leaky ReLU", o_leaky);
    print_vec("Tanh", o_tanh);
    print_vec("Sigmoid", o_sig);

    vec_free(o_sig);
    vec_free(o_tanh);
    vec_free(o_leaky);
    vec_free(o_relu);
    vec_free(o_linear);

    dense_free(l_sig);
    dense_free(l_tanh);
    dense_free(l_leaky);
    dense_free(l_relu);
    dense_free(l_linear);
    vec_free(input);

    return 0;
}
