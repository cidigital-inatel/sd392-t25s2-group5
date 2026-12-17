#include "ocr_accel.h"

void ocr_accel(
    hls::stream<axis_in_t> &in_stream,
    hls::stream<axis_out_t> &out_stream
) {
    // Interfaces de hardware para integração direta com AXI DMA e Zynq PS7
    #pragma HLS INTERFACE axis port=in_stream
    #pragma HLS INTERFACE axis port=out_stream
    #pragma HLS INTERFACE s_axilite port=return bundle=CTRL

    // Mapeia os arrays de pesos grandes para BRAM interna da ZC702
    #pragma HLS BIND_STORAGE variable=fc1_w type=rom_1p impl=bram
    #pragma HLS BIND_STORAGE variable=conv2_w type=rom_1p impl=bram

    // Buffers intermediários em BRAM/LUTRAM (on-chip)
    int8_t img_in[28][28];
    int8_t pool1_out[32][14][14];
    int8_t pool2_out[64][7][7];
    int8_t fc1_out[128];

    // 1. LEITURA DA IMAGEM VIA AXI-STREAM (28x28)
    READ_INPUT: for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
            #pragma HLS PIPELINE II=1
            axis_in_t pkt = in_stream.read();
            img_in[r][c] = (int8_t)pkt.data;
        }
    }

    // 2. CAMADA CONV1 (1x28x28 -> 32x28x28) + RELU + MAXPOOL (32x14x14)
    CONV1_POOL1: for (int oc = 0; oc < 32; oc++) {
        for (int pr = 0; pr < 14; pr++) {
            for (int pc = 0; pc < 14; pc++) {
                int8_t max_val = 0; // ReLU já garante mínimo >= 0

                // Janela 2x2 do MaxPool
                for (int kr = 0; kr < 2; kr++) {
                    for (int kc = 0; kc < 2; kc++) {
                        int r = pr * 2 + kr;
                        int c = pc * 2 + kc;
                        int32_t acc = (int32_t)conv1_b[oc] << 4;

                        // Convolução 3x3 com padding=1
                        for (int i = -1; i <= 1; i++) {
                            for (int j = -1; j <= 1; j++) {
                                #pragma HLS PIPELINE II=1
                                int ir = r + i;
                                int ic = c + j;
                                if (ir >= 0 && ir < 28 && ic >= 0 && ic < 28) {
                                    int w_idx = oc * 9 + (i + 1) * 3 + (j + 1);
                                    acc += (int32_t)img_in[ir][ic] * (int32_t)conv1_w[w_idx];
                                }
                            }
                        }

                        // Reescalonamento para INT8 + ReLU
                        int32_t scaled = acc >> CONV1_W_FIXPOS;
                        if (scaled > 127) scaled = 127;
                        if (scaled < 0) scaled = 0;

                        if ((int8_t)scaled > max_val) {
                            max_val = (int8_t)scaled;
                        }
                    }
                }
                pool1_out[oc][pr][pc] = max_val;
            }
        }
    }

    // 3. CAMADA CONV2 (32x14x14 -> 64x14x14) + RELU + MAXPOOL (64x7x7)
    CONV2_POOL2: for (int oc = 0; oc < 64; oc++) {
        for (int pr = 0; pr < 7; pr++) {
            for (int pc = 0; pc < 7; pc++) {
                int8_t max_val = 0;

                for (int kr = 0; kr < 2; kr++) {
                    for (int kc = 0; kc < 2; kc++) {
                        int r = pr * 2 + kr;
                        int c = pc * 2 + kc;
                        int32_t acc = (int32_t)conv2_b[oc] << 4;

                        for (int ic_ch = 0; ic_ch < 32; ic_ch++) {
                            for (int i = -1; i <= 1; i++) {
                                for (int j = -1; j <= 1; j++) {
                                    #pragma HLS PIPELINE II=1
                                    int ir = r + i;
                                    int ic = c + j;
                                    if (ir >= 0 && ir < 14 && ic >= 0 && ic < 14) {
                                        int w_idx = ((oc * 32 + ic_ch) * 9) + (i + 1) * 3 + (j + 1);
                                        acc += (int32_t)pool1_out[ic_ch][ir][ic] * (int32_t)conv2_w[w_idx];
                                    }
                                }
                            }
                        }

                        int32_t scaled = acc >> CONV2_W_FIXPOS;
                        if (scaled > 127) scaled = 127;
                        if (scaled < 0) scaled = 0;

                        if ((int8_t)scaled > max_val) {
                            max_val = (int8_t)scaled;
                        }
                    }
                }
                pool2_out[oc][pr][pc] = max_val;
            }
        }
    }

    // 4. CAMADA DENSA FC1 (3136 -> 128) + RELU
    FC1_LAYER: for (int o = 0; o < 128; o++) {
        int32_t acc = (int32_t)fc1_b[o] << 4;
        for (int ch = 0; ch < 64; ch++) {
            for (int r = 0; r < 7; r++) {
                for (int c = 0; c < 7; c++) {
                    #pragma HLS PIPELINE II=1
                    int flat_idx = (ch * 49) + (r * 7) + c;
                    acc += (int32_t)pool2_out[ch][r][c] * (int32_t)fc1_w[o * 3136 + flat_idx];
                }
            }
        }
        int32_t scaled = acc >> FC1_W_FIXPOS;
        if (scaled > 127) scaled = 127;
        if (scaled < 0) scaled = 0;
        fc1_out[o] = (int8_t)scaled;
    }

    // 5. CAMADA DENSA FC2 (128 -> 62) E ENVIO VIA AXI-STREAM
    FC2_OUTPUT: for (int o = 0; o < 62; o++) {
        int32_t acc = (int32_t)fc2_b[o] << 4;
        for (int i = 0; i < 128; i++) {
            #pragma HLS PIPELINE II=1
            acc += (int32_t)fc1_out[i] * (int32_t)fc2_w[o * 128 + i];
        }

        axis_out_t out_pkt;
        out_pkt.data = acc;
        out_pkt.keep = -1;
        out_pkt.strb = -1;
        out_pkt.last = (o == 61) ? 1 : 0; // Sinaliza TLAST no último elemento
        out_stream.write(out_pkt);
    }
}
