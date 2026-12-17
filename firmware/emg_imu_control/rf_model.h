#pragma once
#include <stdint.h>

#define RF_N_TREES     40
#define RF_N_FEATURES  72
#define RF_N_CLASSES   5

typedef struct {
    int16_t  left;        // indice hijo izq (-1 = hoja)
    int16_t  right;       // indice hijo der
    uint8_t  feature;     // feature index
    float    threshold;
    uint8_t  class_label; // solo valido en hojas
} RFNode;

extern const float  RF_SCALER_MEAN[RF_N_FEATURES];
extern const float  RF_SCALER_SCALE[RF_N_FEATURES];
extern const RFNode* RF_TREES[RF_N_TREES];
extern const int16_t RF_TREE_SIZES[RF_N_TREES];

int rf_predict(const float *x);
