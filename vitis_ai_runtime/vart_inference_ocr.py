import os
import sys
import time
import numpy as np
import cv2
# Importa as APIs oficiais do Vitis AI Runtime (XIR e VART)
import xir
import vart

# 1. MAPEAMENTO DE CLASSES EMNIST (62 classes alfanuméricas)
EMNIST_CLASSES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
    'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'
]


def preprocess_image(image_path, input_dim, input_fixpos):
    """
    Pré-processa a imagem e converte para o formato nativo da DPU:
    - Layout NHWC [1, 28, 28, 1] (ou NCHW caso solicitado)
    - Quantização em ponto fixo INT8 usando 2^fix_point
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Imagem '{image_path}' não encontrada.")

    # Redimensiona para o formato de entrada (28x28)
    img_resized = cv2.resize(img, (28, 28))

    # Inverte as cores (letra branca sobre fundo preto, padrão EMNIST)
    img_inverted = cv2.bitwise_not(img_resized)

    # Binarização de alto contraste para eliminar ruído de fundo
    _, img_bin = cv2.threshold(img_inverted, 127, 255, cv2.THRESH_BINARY)

    # Normalização estatística idêntica ao treinamento (média=0.1736, desvio=0.3248)
    img_normalized = (img_bin / 255.0 - 0.1736) / 0.3248

    # Ajusta o layout de dimensões conforme exigido pelo tensor da DPU
    if tuple(input_dim) == (1, 28, 28, 1):
        # Layout NHWC (padrão nativo DPU Xilinx)
        img_reshaped = np.expand_dims(img_normalized, axis=(0, -1))
    else:
        # Fallback NCHW [1, 1, 28, 28]
        img_reshaped = np.expand_dims(img_normalized, axis=(0, 1))

    # Escalonamento para ponto fixo INT8: valor_int8 = clip(round(valor_float * 2^fix_point), -128, 127)
    input_scale = 2 ** input_fixpos
    input_int8 = np.clip(np.round(img_reshaped * input_scale), -128, 127).astype(np.int8)

    # Garante contiguidade na memória para transferência DMA eficiente ao barramento CMA
    return np.ascontiguousarray(input_int8)


def run_vart_inference(model_path, image_path):
    print(f"[VART] Carregando o grafo de hardware a partir de: {model_path}")

    # 2. CARREGAR O GRAFO DO MODELO COMPILADO VIA XIR
    graph = xir.Graph.deserialize(model_path)
    root_subgraph = graph.get_root_subgraph()
    child_subgraphs = root_subgraph.toposort_child_subgraph()

    # Filtra o subgráfico compilado especificamente para execução em silício (DPU)
    dpu_subgraphs = [
        s for s in child_subgraphs
        if s.has_attr("device") and s.get_attr("device").upper() == "DPU"
    ]

    if not dpu_subgraphs:
        raise RuntimeError("[ERRO] Nenhum subgráfico mapeado para DPU foi encontrado no .xmodel.")

    dpu_subgraph = dpu_subgraphs[0]
    print(f"[VART] Subgráfico DPU identificado: {dpu_subgraph.get_name()}")

    # 3. CRIAR O RUNNER OFICIAL DO VITIS AI RUNTIME
    # Exige o driver físico /dev/dpu e alocação de memória CMA no hardware alvo
    runner = vart.Runner.create_runner(dpu_subgraph, "run")

    # 4. INSPEÇÃO DOS TENSORES E FATORES DE ESCALA (FIX_POINT) DO HARDWARE
    input_tensors = runner.get_input_tensors()
    output_tensors = runner.get_output_tensors()

    input_dim = tuple(input_tensors[0].dims)     # Esperado: (1, 28, 28, 1)
    output_dim = tuple(output_tensors[0].dims)   # Esperado: (1, 62)

    input_fixpos = input_tensors[0].get_attr("fix_point")
    output_fixpos = output_tensors[0].get_attr("fix_point")

    print(f"[VART] Tensor Entrada : shape={input_dim}, dtype=int8, fix_point={input_fixpos}")
    print(f"[VART] Tensor Saída   : shape={output_dim}, dtype=int8, fix_point={output_fixpos}")

    # Prepara o buffer de entrada já quantizado em INT8 e contíguo
    input_data = preprocess_image(image_path, input_dim, input_fixpos)

    # Aloca o buffer de saída INT8 em memória contígua para troca DMA com a DPU
    output_data = np.ascontiguousarray(np.empty(output_dim, dtype=np.int8))

    # 5. DISPARAR A EXECUÇÃO ASSÍNCRONA NA DPU
    print("[VART] Executando inferência acelerada em hardware...")
    t_start = time.perf_counter()
    job_id = runner.execute_async([input_data], [output_data])
    runner.wait(job_id)
    t_end = time.perf_counter()

    dpu_latency_ms = (t_end - t_start) * 1000.0

    # 6. DEQUANTIZAÇÃO E PÓS-PROCESSAMENTO NA CPU HOST
    # Converte a saída INT8 de volta para escala real: logits = output_int8 * 2^(-output_fixpos)
    output_scale = 2 ** (-output_fixpos)
    logits = output_data[0].astype(np.float32) * output_scale

    # Softmax numericamente estável via NumPy
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)

    predicted_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_idx])
    predicted_char = EMNIST_CLASSES[predicted_idx]

    print("\n" + "=" * 54)
    print("    RESULTADO DA EXECUÇÃO VIA VITIS AI RUNTIME (VART)")
    print("=" * 54)
    print(f" MODELO COMPILADO : {model_path}")
    print(f" CARACTERE OCR    : '{predicted_char}'")
    print(f" CONFIANÇA VART   : {confidence * 100:.2f}%")
    print(f" LATÊNCIA DPU     : {dpu_latency_ms:.3f} ms")
    print("=" * 54 + "\n")

    # Libera os recursos de hardware do runner
    del runner


if __name__ == "__main__":
    modelo_final = "./compiled_output/ocr_emnist.xmodel"
    imagem_real = "caractere_teste.jpg"

    run_vart_inference(modelo_final, imagem_real)
