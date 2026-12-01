# PROJECT.md — Detecção Acústica de Perigo Residencial com Edge AI (TinyML)

**Disciplina:** Tópicos Especiais 2  
**Plataforma de Hardware:** Tiny Machine Learning Kit (Arduino Nano 33 BLE Sense + microfone PDM integrado)  
**Ambiente Embarcado:** PlatformIO (`nordicnrf52` / `nano33ble` / `arduino`)  
**Plataforma de Treinamento:** Edge Impulse Studio  

---

## 1. Objetivo do Projeto

Desenvolver um sistema embarcado de **Edge AI (TinyML)** capaz de capturar e classificar áudio em tempo real na borda para identificar **eventos sonoros de perigo residencial** (`glass_breaking`, `siren_alarm`, `knock_impact`), diferenciando-os de ruídos domésticos cotidianos (`ambient_noise`, `unknown_other`) com baixa latência e baixo consumo de memória.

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
* `siren_alarm`: sirenes de emergência/rua, alarmes de fumaça ou sinais sonoros contínuos de alerta.
* `knock_impact`: batidas fortes em portas, janelas, paredes ou superfícies rígidas.

### Classes de Fundo / Distração
* `ambient_noise`: silêncio relativo e ruído constante de fundo do ambiente doméstico.
* `unknown_other`: vozes, TV, música, passos, talheres, animais e outros sons cotidianos não críticos.

---

## 4. Parâmetros de Captura e Inferência

### Aquisição de Áudio
* **Taxa de amostragem:** **16.000 Hz (16 kHz)**.
* **Canais:** **Mono** (1 canal).
* **Resolução:** **16 bits** PCM.

### Janela e Extração de Características (*Edge Impulse*)
* **Tamanho da janela (*Window size*):** **1.000 ms** a **1.500 ms** (1,0 s a 1,5 s).
* **Passo de deslizamento (*Window increase / stride*):** **200 ms** a **500 ms** para garantir sobreposição e captura de transientes curtos.
* **Bloco DSP:** **Audio (MFE)** para extração de energia espectral em bandas Mel.
* **Exportação:** biblioteca C++ / Arduino com quantização **Int8** e otimização de memória (ex.: EON Compiler).

### Pós-Processamento no Microcontrolador
* **Limiar de confiança mínimo:** **0,80** (ajustável após testes em campo).
* **Confirmação temporal e debounce:** exigir múltiplas janelas consecutivas para sons contínuos (como `siren_alarm`) e aplicar controle de repetição/debounce para eventos impulsivos (como `glass_breaking` e `knock_impact`) antes de acionar alertas.

---

## 5. Estrutura Inicial do Repositório

```text
ECHO-GUARD/
├
├── README.md
├── .gitignore
├── platformio.ini
├── src/
│   ├── main.cpp
│   ├── audio_capture.h
│   └── alert_handler.h
├── include/
│   └── project_config.h
├── lib/
│   └── <nome_lib_edge_impulse>/
├── scripts/
│   ├── prepare_wavs.py
│   └── serial_logger.py
├── data/
│   ├── raw/
│   └── processed/
└── docs/
    └── PROJECT.md
