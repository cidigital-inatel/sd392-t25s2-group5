# Acelerador Customizado em Vitis HLS 2025.2 para a Placa ZC702

Esta etapa documenta a implementação do **Caminho B**: construção de um núcleo acelerador dedicado (*custom IP core*) em C++ sintetizável no **Vitis HLS 2025.2** e integração no **Vivado 2025.2** para a placa **AMD/Xilinx ZC702** (`xc7z020clg484-1`), preservando os parâmetros de quantização `INT8` validados anteriormente no fluxo Vitis AI v3.5.

## 1. Motivação Arquitetural

* **Restrição da plataforma alvo:** A compilação inicial no Vitis AI v3.5 validou a rede `EMNISTCNN` na arquitetura `DPUCZDX8G_ISA1_B4096` (voltada a placas Zynq UltraScale+ MPSoC de 64 bits). A **ZC702** utiliza o SoC **Zynq-7000 (`xc7z020clg484-1`)**, que combina um processador **ARM Cortex-A9 de 32 bits (`arm32`)** com lógica programável mais enxuta (220 blocos DSP48E1 e 140 blocos de BRAM de 36 Kb, cerca de 630 KB *on-chip*).
* **Alternativa sem DPU legada:** Como o suporte oficial pré-compilado do Vitis AI para Zynq-7000 foi descontinuado após a versão 1.4, optou-se por sintetizar um acelerador próprio em **Vitis HLS 2025.2**, eliminando a dependência de imagens legadas de sistema operacional e aproveitando diretamente o toolchain atual (**Vivado/Vitis 2025.2**).

## 2. Fusão de Camadas (*BatchNorm Folding*) e Exportação `INT8`

O script `exportar_pesos_hls.py` converte o modelo recalibrado com caracteres tipográficos reais (`73,52%` Top-1 e `96,97%` Top-5) para o cabeçalho estático `pesos_emnist_int8.h`:

* **BatchNorm Folding:** Absorve os parâmetros das camadas `BatchNorm2d` ($\mu$, $\sigma^2$, $\gamma$, $\beta$ e $\epsilon$) diretamente nos pesos e vieses de `conv1` e `conv2`:
  * $W_{\text{fundido}} = W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}$
  * $b_{\text{fundido}} = (b - \mu) \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \beta$
* **Quantização em potência de dois:** Os tensores de `conv1`, `conv2`, `fc1` e `fc2` são armazenados em `int8_t` ($[-128, 127]$) com expoentes inteiros `fix_point`, preservando `INPUT_FIXPOS = 5` e `OUTPUT_FIXPOS = 1` obtidos na recalibração. Isso substitui divisões em ponto flutuante por deslocamentos de bits (`>>`) na FPGA.

## 3. Arquitetura do IP Acelerador (`ocr_accel`)

O núcleo sintetizado (`ocr_accel.h` e `ocr_accel.cpp`) usa `ocr_accel` como *top function* e clock alvo de `10 ns` (`100 MHz`):

* **Interfaces AXI:**
  * Entrada `in_stream`: **AXI4-Stream** (`ap_axiu<8, 0, 0, 0>`) recebendo os `28 × 28 = 784` pixels em `int8_t`.
  * Saída `out_stream`: **AXI4-Stream** (`ap_axiu<32, 0, 0, 0>`) transmitindo os 62 escores finais com `TLAST = 1` no último elemento.
  * Controle: **AXI4-Lite** (`s_axilite`, bundle `CTRL`) para inicialização e verificação de término pelo ARM.
* **Memória *on-chip*:** As matrizes mais densas (`conv2_w` e `fc1_w`) foram mapeadas em ROM de porta única em BRAM (`#pragma HLS BIND_STORAGE ... type=rom_1p impl=bram`), mantendo também `pool1_out`, `pool2_out` e `fc1_out` em memória interna.
* **Aritmética mista e *pipelining*:** Multiplicações `int8_t × int8_t` acumuladas em `int32_t` (evitando *overflow* antes do shift `>>` e da saturação em `[0, 127]` após a `ReLU`), com `#pragma HLS PIPELINE II=1` nos laços internos.

## 4. Acompanhamento da Síntese (`C Synthesis` — `xc7z020clg484-1`)

Status atual: **C Synthesis concluída com sucesso** no Vitis HLS 2025.2.

| Métrica | Valor Obtido | Observação |
| :--- | :---: | :--- |
| Clock alvo | `10,00 ns` (`100 MHz`) | Restrição definida no componente HLS |
| Clock estimado | `[preencher] ns` | Do bloco *Timing* do Synthesis Report |
| Latência | `[preencher] ciclos` (`[preencher] ms`) | Tempo por inferência (`28 × 28`) |
| `BRAM_18K` | `[preencher]` (`[preencher]%`) | Pesos e buffers intermediários *on-chip* |
| `DSP` | `[preencher]` (`[preencher]%`) | Multiplicadores-acumuladores `INT8` |
| `FF` | `[preencher]` (`[preencher]%`) | Registradores |
| `LUT` | `[preencher]` (`[preencher]%`) | Lógica combinacional e controle |

## 5. Próximas Etapas na Bancada (ZC702)

- [ ] Validar a equivalência numérica em *C Simulation* (`testbench.cpp`) com `caractere_teste.jpg`.
- [ ] Executar `Package` (*Export RTL*) para gerar o IP empacotado (`.zip`).
- [ ] Integrar no **Vivado 2025.2**: *ZYNQ7 Processing System* (*preset* ZC702) + **AXI DMA** + IP `ocr_accel`.
- [ ] Medir e comparar na placa física: baseline **C/C++ `INT8` puro no ARM Cortex-A9** vs. execução acelerada **ARM + IP FPGA via DMA** (*speedup* real).
