#include "c_ai.h"
#include <stdio.h>

int main(void) {
    Vector *input = vec_create(3);
    input->data[0] = 1.0f;
    input->data[1] = 2.0f;
    input->data[2] = -1.0f;

    DenseLayer *layer = dense_create(3, 2, act_relu);
    Vector *output = dense_forward(layer, input);

    if (output) {
        printf("خروجی لایه:\n");
        for (size_t i = 0; i < output->size; ++i) {
            printf("out[%zu] = %.4f\n", i, output->data[i]);
        }
    }

    vec_free(output);
    dense_free(layer);
    vec_free(input);
    return 0;
}
