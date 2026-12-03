# ECHO-Guard

Sistema embarcado de **Edge AI (TinyML)** para detecção acústica de eventos de perigo residencial em tempo real usando o **Arduino Nano 33 BLE Sense** (microfone PDM integrado), **Edge Impulse Studio** e **PlatformIO**.

---

## Classes Detectadas

| Classe | Descrição | LED RGB na Placa |
| :--- | :--- | :--- |
| `glass_breaking` | Vidros quebrando ou estilhaçando | **Vermelho** |
| `siren_alarm` | Sirenes de emergência/rua | **Azul** |
| `knock_impact` | Batidas fortes em portas, janelas ou paredes | **Amarelo** |
| `background_noise` | Ruído ambiente e sons cotidianos | Apagado *(verde breve no boot)* |

---

## Especificações do Modelo e Hardware

- **Placa:** Arduino Nano 33 BLE Sense (nRF52840 Cortex-M4F @ 64 MHz, 256 KB RAM, 1 MB Flash)
- **Áudio:** `16 kHz`, mono, `16-bit PCM`, janela fixa de `1,0 s` (`16.000` amostras)
- **DSP:** `Audio (MFE)` (`80–8.000 Hz`, `32` filtros, `-52 dB`, `1.600` features)
- **Rede Neural:** CNN 2D (`Conv2D 16 → Dropout 0.25 → Conv2D 32 → Dropout 0.25 → Flatten → Dense 16 → Dropout 0.25 → Output`)
- **Otimização:** Quantização **Int8** + **EON Compiler** + **CMSIS-NN**
- **Desempenho:** Validação `87,7%` (`ROC-AUC 0,970`) | Teste `85,3%` (`ROC-AUC 0,965`)
- **Uso de Memória:** ~`17,4%` RAM estática | ~`21,0%` Flash

---

## Estrutura do Projeto

```text
ECHO-guard/
├── README.md
├── platformio.ini                 # Configuração PlatformIO (nano33ble + CMSIS-NN)
├── src/
│   └── main.cpp                   # Firmware (captura PDM, calibração, inferência, alertas e LED)
├── lib/
│   └── ECHO-guard_inferencing/    # Biblioteca Arduino exportada do Edge Impulse
├── docs/
│   └── PROJECT.md                 # Documentação técnica e hiperparâmetros completos
├── data_format.ipynb              # Preparação e mesclagem do dataset (ESC-50 + FSD50K)
└── data_format_fsd50k.ipynb       # Coleta em streaming do FSD50K (Hugging Face)
```

---

## Como Executar

### 1. Compilar e subir na placa (PlatformIO)
```bash
pio run
pio run -t upload
```

### 2. Monitorar os resultados no Serial (`115200` baud)
```bash
pio device monitor
```

Ao iniciar, a placa pisca em **ciano por 3 segundos** para calibrar automaticamente o piso de ruído ambiente da sala, pisca em **verde** indicando prontidão e inicia o monitoramento contínuo.

---

## Documentação Completa

Para detalhes sobre preparação dos dados, parâmetros do bloco MFE, arquitetura da rede e regras de pós-processamento, consulte [`docs/PROJECT.md`](docs/PROJECT.md).
