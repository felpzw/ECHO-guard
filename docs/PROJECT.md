# PROJECT.md — Detecção Acústica de Perigo Residencial com Edge AI (TinyML)

**Disciplina:** Tópicos Especiais 2  
**Plataforma de Hardware:** Tiny Machine Learning Kit (Arduino Nano 33 BLE Sense + microfone PDM integrado)  
**Ambiente Embarcado:** PlatformIO (`nordicnrf52` / `nano33ble` / `arduino`)  
**Plataforma de Treinamento:** Edge Impulse Studio  

---

## 1. Objetivo do Projeto

Desenvolver um sistema embarcado de **Edge AI (TinyML)** capaz de capturar e classificar áudio em tempo real na borda para identificar **eventos sonoros de perigo residencial** (`glass_breaking`, `siren_alarm`, `knock_impact`) com baixa latência e baixo consumo de memória.

---

## 2. Dataset de Referência: ESC-50

O **ESC-50** (*Environmental Sound Classification*) é utilizado como base inicial de áudio ambiental.

### Propriedades do ESC-50
* **Volume total:** **2.000 clipes** de áudio.
* **Duração:** **5 segundos** por clipe.
* **Formato original:** WAV, **44,1 kHz**, **mono**, **16 bits**.
* **Organização:** **50 classes** (40 clipes por classe), divididas em **5 folds** pré-definidos.
* **Repositório:** [karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50).

### Diretrizes de Preparação dos Dados
* Reamostrar os clipes para **16 kHz** (mono, 16 bits) antes ou durante o upload no Edge Impulse.
* Recortar (*split*) os arquivos de 5 segundos para trechos alinhados à janela do modelo, isolando o evento acústico de interesse.
* Manter clipes derivados do mesmo áudio original no mesmo conjunto (*Training* ou *Testing*) para evitar vazamento de dados.
* Complementar com amostras gravadas no próprio microfone da placa e no ambiente residencial real.

---

## 3. Definição de Classes

### Classes Críticas
* `glass_breaking`: vidros quebrando ou estilhaçando.
* `siren_alarm`: apenas sirenes de emergência/rua (excluindo alarmes de relógio ou outros sinais similares).
* `knock_impact`: batidas fortes em portas, janelas, paredes ou superfícies rígidas.

---

## 4. Parâmetros de Captura e Inferência

### Aquisição de Áudio
* **Taxa de amostragem:** **16.000 Hz (16 kHz)**.
* **Canais:** **Mono** (1 canal).
* **Resolução:** **16 bits** PCM.

### Janela e Extração de Características (*Edge Impulse*)
* **Tamanho da janela (*Window size*):** **1.000 ms** (1,0 s) — equilíbrio entre captura de eventos curtos e uso de RAM no Nano 33 BLE (256 KB).
* **Passo de deslizamento (*Window increase / stride*):**
  * **Treinamento:** **1.000 ms** (1 arquivo recortado = 1 janela ativa).
  * **Inferência contínua na placa:** **250 ms** a **500 ms** (3 a 4 fatias por janela).
* **Bloco DSP:** **Audio (MFE)** para extração de energia espectral em bandas Mel, com parâmetros recomendados:
  * *Frame length / stride:* `0,02 s` / `0,02 s`
  * *Filter number:* `32` | *FFT length:* `256` ou `512`
  * *Low frequency:* `80–100 Hz` *(preserva impactos graves de `knock_impact`)*
  * *High frequency:* `8.000 Hz` *(preserva altas frequências de `glass_breaking`)*
  * *Noise floor:* `-52 dB` (ajustável até `-60 dB`)
* **Exportação:** biblioteca C++ / Arduino com quantização **Int8** e otimização de memória (**EON Compiler**).

### Arquitetura e Hiperparâmetros da Rede Neural (*Edge Impulse*)
* **Tipo de modelo:** **CNN 2D** sobre o espectrograma **MFE** (tempo × frequência), otimizada para os 256 KB de RAM do Nano 33 BLE.
* **Configurações de treinamento (finais):**
  * **Number of training cycles (Épocas):** `80`.
  * **Learning rate:** `0.001`.
  * **Validation set size:** `20%`.
  * **Auto-balance dataset:** **Ativado (`ON`)**.
  * **Data augmentation:** **Ativado (`ON`)** — *Add noise:* `None`; *Mask time bands:* `Low`; *Mask frequency bands:* `Low`; *Warp time axis:* `Off`.
* **Arquitetura final (camadas):**
  1. `Input` (`1.600` features) → `Reshape` 2D (`32` colunas — espectrograma MFE).
  2. `Conv2D` (`16` filtros, kernel `3x3`, `1` camada) + `MaxPool2D` + `Dropout` (`0.25`).
  3. `Conv2D` (`32` filtros, kernel `3x3`, `1` camada) + `MaxPool2D` + `Dropout` (`0.25`).
  4. `Flatten` → `Dense` (`16` neurônios) → `Dropout` (`0.25`) → `Output` (`Softmax`).
* **Perfil de saída:** **Quantized (Int8)** com **EON Compiler**.
* **Resultados de referência:** Validação (`Int8`) **87,7%** (`ROC-AUC 0,970`, `loss 0,393`) | Teste (`116` amostras) **85,3%** (`ROC-AUC 0,965`, `loss 0,446`).

### Pós-Processamento no Microcontrolador
* **Gate de energia (RMS/pico mínimo):** descartar janelas de silêncio ou ruído muito baixo antes de disparar alertas (evita falsos positivos do `softmax` em um modelo de apenas 3 classes).
* **Rejeição de sons fora do domínio:** utilizar o bloco de **Anomaly Detection** do Edge Impulse ou complementar com amostras de ruído de fundo gravadas manualmente na placa em etapa posterior.
* **Limiar de confiança mínimo:** **0,80** (ajustável após testes em campo).
* **Confirmação temporal e debounce:**
  * `siren_alarm` (som contínuo): exigir **2 a 3 janelas consecutivas** acima do limiar.
  * `glass_breaking` e `knock_impact` (eventos impulsivos): **1 janela** acima do limiar com **debounce de 2 a 3 segundos** para evitar alertas duplicados.

---