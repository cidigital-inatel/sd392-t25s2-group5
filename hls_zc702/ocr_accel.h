#ifndef OCR_ACCEL_H
#define OCR_ACCEL_H

#include <ap_int.h>
#include <ap_axi_sdata.h>
#include <hls_stream.h>
#include "pesos_emnist_int8.h"

// Define pacotes AXI-Stream de 8 bits para entrada e 32 bits para saída
typedef ap_axiu<8, 0, 0, 0> axis_in_t;
typedef ap_axiu<32, 0, 0, 0> axis_out_t;

// Função topo (Top Function) a ser sintetizada no Vitis HLS
void ocr_accel(
    hls::stream<axis_in_t> &in_stream,
    hls::stream<axis_out_t> &out_stream
);

#endif // OCR_ACCEL_H
