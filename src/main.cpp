#define EIDSP_QUANTIZE_FILTERBANK 1

#include <Arduino.h>
#include <PDM.h>
#include <ECHO-guard_inferencing.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#if !defined(EI_CLASSIFIER_SENSOR) || EI_CLASSIFIER_SENSOR != EI_CLASSIFIER_SENSOR_MICROPHONE
#error "Modelo inválido para o sensor de microfone."
#endif

// -----------------------------------------------------------------------------
// Parâmetros de Captura, Calibração e Pós-Processamento (docs/PROJECT.md)
// -----------------------------------------------------------------------------
static constexpr int PDM_GAIN = 90;                          // 0..127 (reduzido para evitar saturar ambientes ruidosos)
static constexpr uint8_t CALIBRATION_WINDOWS = 3;            // 3 janelas de 1,0 s no boot para medir o ruído da sala
static constexpr float MIN_WINDOW_RMS_FLOOR = 0.008f;        // Piso mínimo do gate para ambientes muito silenciosos
static constexpr float MAX_DYNAMIC_RMS_GATE = 0.050f;        // Teto de segurança para o gate nunca bloquear eventos reais
static constexpr float AMBIENT_GATE_MULTIPLIER = 1.35f;      // Gate dinâmico = clamp(min_rms * 1.35, piso, teto)
static constexpr float TARGET_PEAK = 0.708f;                 // -3 dBFS (escala usada no treinamento)
static constexpr float MAX_NORM_GAIN = 1.0f;                 // 1.0x = sem amplificação artificial (mantém apenas remoção de DC offset)
static constexpr float CONFIDENCE_THRESHOLD = 0.80f;         // Limiar para glass_breaking e knock_impact
static constexpr float SIREN_STREAK_THRESHOLD = 0.60f;       // Limiar p/ sirene em 2 janelas consecutivas
static constexpr float SIREN_INSTANT_THRESHOLD = 0.85f;      // Limiar p/ sirene imediata em 1 janela
static constexpr uint8_t SIREN_CONSECUTIVE_WINDOWS = 2;      // Janelas consecutivas p/ confirmar sirene
static constexpr unsigned long DEBOUNCE_IMPULSIVE_MS = 2500; // Debounce p/ glass_breaking e knock_impact
static constexpr unsigned long DEBOUNCE_SIREN_MS = 5000;     // Debounce p/ siren_alarm
static constexpr unsigned long ALERT_LED_HOLD_MS = 2000;     // Tempo que o LED de alerta fica aceso
static constexpr bool DEBUG_NN = false;

// -----------------------------------------------------------------------------
// Buffer de Áudio (captura íntegra de 1,0 s sem overrun)
// -----------------------------------------------------------------------------
typedef struct {
    int16_t *buffer;
    volatile uint8_t buf_ready;
    volatile uint32_t buf_count;
    uint32_t n_samples;
} inference_t;

static inference_t inference;
static signed short sampleBuffer[2048];

// Estado da calibração e pós-processamento
static float ambient_rms = MIN_WINDOW_RMS_FLOOR;
static float dynamic_rms_gate = MIN_WINDOW_RMS_FLOOR;
static uint8_t siren_streak = 0;
static unsigned long last_glass_alert_ms = 0;
static unsigned long last_knock_alert_ms = 0;
static unsigned long last_siren_alert_ms = 0;
static unsigned long alert_led_until_ms = 0;

// -----------------------------------------------------------------------------
// Declarações antecipadas
// -----------------------------------------------------------------------------
static void pdm_data_ready_inference_callback(void);
static bool microphone_inference_start(uint32_t n_samples);
static bool microphone_inference_record(void);
static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr);
static float remove_dc_and_compute_rms(int32_t &out_peak_int);
static float normalize_window_if_active(float window_rms, int32_t peak_int);
static void calibrate_ambient_noise(void);
static void set_rgb_led(bool r, bool g, bool b);
static void trigger_alert(const char *label, float confidence, float rms);
static void handle_predictions(const ei_impulse_result_t &result, float window_rms, float applied_gain);

// -----------------------------------------------------------------------------
// LED RGB do Arduino Nano 33 BLE (ativo em nível LOW)
// -----------------------------------------------------------------------------
static void set_rgb_led(bool r, bool g, bool b)
{
    digitalWrite(LEDR, r ? LOW : HIGH);
    digitalWrite(LEDG, g ? LOW : HIGH);
    digitalWrite(LEDB, b ? LOW : HIGH);
}

// -----------------------------------------------------------------------------
// Setup
// -----------------------------------------------------------------------------
void setup()
{
    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);
    set_rgb_led(false, false, false);

    Serial.begin(115200);
    unsigned long serial_wait_start = millis();
    while (!Serial && (millis() - serial_wait_start < 3000)) {
        delay(10);
    }

    ei_printf("\n========================================\n");
    ei_printf("  ECHO-Guard — TinyML Audio Monitor\n");
    ei_printf("========================================\n");
    ei_printf("Frequencia: %d Hz | Janela: %d ms (modo janela integra, sem overrun)\n",
              EI_CLASSIFIER_FREQUENCY,
              EI_CLASSIFIER_RAW_SAMPLE_COUNT / (EI_CLASSIFIER_FREQUENCY / 1000));
    ei_printf("Classes (%d): ", EI_CLASSIFIER_LABEL_COUNT);
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        ei_printf("%s%s", ei_classifier_inferencing_categories[i],
                  (i + 1 < EI_CLASSIFIER_LABEL_COUNT) ? ", " : "\n");
    }
    ei_printf("PDM Gain: %d | Max Norm Gain: %.1fx | Limiar: %.2f\n\n",
              PDM_GAIN, MAX_NORM_GAIN, CONFIDENCE_THRESHOLD);

    if (!microphone_inference_start(EI_CLASSIFIER_RAW_SAMPLE_COUNT)) {
        ei_printf("ERR: Falha ao alocar buffer de audio (%d amostras)\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT);
        set_rgb_led(true, false, false);
        while (true) {
            delay(1000);
        }
    }

    // Calibração automática do piso de ruído do ambiente atual
    calibrate_ambient_noise();

    // Verde breve indicando sistema pronto
    set_rgb_led(false, true, false);
    delay(400);
    set_rgb_led(false, false, false);
    ei_printf("Monitoramento iniciado...\n");
}

// -----------------------------------------------------------------------------
// Loop principal
// -----------------------------------------------------------------------------
void loop()
{
    if (alert_led_until_ms != 0 && millis() >= alert_led_until_ms) {
        set_rgb_led(false, false, false);
        alert_led_until_ms = 0;
    }

    if (!microphone_inference_record()) {
        ei_printf("ERR: Falha na captura de audio\n");
        return;
    }

    int32_t peak_int = 0;
    float window_rms = remove_dc_and_compute_rms(peak_int);
    float applied_gain = normalize_window_if_active(window_rms, peak_int);

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_RAW_SAMPLE_COUNT;
    signal.get_data = &microphone_audio_signal_get_data;
    ei_impulse_result_t result = {0};

    EI_IMPULSE_ERROR r = run_classifier(&signal, &result, DEBUG_NN);
    if (r != EI_IMPULSE_OK) {
        ei_printf("ERR: Falha na inferencia (%d)\n", r);
        return;
    }

    handle_predictions(result, window_rms, applied_gain);
}

// -----------------------------------------------------------------------------
// Calibração automática do piso de ruído ambiente no boot
// -----------------------------------------------------------------------------
static void calibrate_ambient_noise(void)
{
    ei_printf("Aquecendo microfone PDM (descartando transiente inicial)...\n");
    set_rgb_led(false, true, true);
    // Descarta 1 janela completa (1,0 s) para eliminar o estalo/transiente de inicialização do PDM
    microphone_inference_record();

    ei_printf("Calibrando ruido ambiente (%d s)... mantenha o ambiente normal.\n", CALIBRATION_WINDOWS);
    float min_rms = 1.0f;
    for (uint8_t i = 0; i < CALIBRATION_WINDOWS; i++) {
        set_rgb_led(false, true, true);
        microphone_inference_record();
        int32_t peak_int = 0;
        float rms = remove_dc_and_compute_rms(peak_int);
        if (rms < min_rms) {
            min_rms = rms;
        }
        ei_printf("  [Calibracao %d/%d] RMS: %.4f\n", i + 1, CALIBRATION_WINDOWS, rms);
        set_rgb_led(false, false, false);
    }

    // Usa o menor RMS medido (ignora falas/batidas acidentais durante a calibração)
    ambient_rms = min_rms;
    dynamic_rms_gate = ambient_rms * AMBIENT_GATE_MULTIPLIER;
    if (dynamic_rms_gate < MIN_WINDOW_RMS_FLOOR) {
        dynamic_rms_gate = MIN_WINDOW_RMS_FLOOR;
    }
    if (dynamic_rms_gate > MAX_DYNAMIC_RMS_GATE) {
        dynamic_rms_gate = MAX_DYNAMIC_RMS_GATE;
    }

    ei_printf("Calibracao concluida! Ambient RMS: %.4f | Gate dinamico: %.4f\n\n",
              ambient_rms, dynamic_rms_gate);
}

// -----------------------------------------------------------------------------
// Pós-processamento: Gate dinâmico + Limiar + Confirmação + Debounce
// -----------------------------------------------------------------------------
static void trigger_alert(const char *label, float confidence, float rms)
{
    ei_printf("\n>>> [ALERTA] %s detectado! (confianca: %.1f%% | rms: %.4f | gate: %.4f) <<<\n\n",
              label, confidence * 100.0f, rms, dynamic_rms_gate);

    if (strcmp(label, "glass_breaking") == 0) {
        set_rgb_led(true, false, false);  // Vermelho
    } else if (strcmp(label, "siren_alarm") == 0) {
        set_rgb_led(false, false, true);  // Azul
    } else if (strcmp(label, "knock_impact") == 0) {
        set_rgb_led(true, true, false);   // Amarelo
    }

    alert_led_until_ms = millis() + ALERT_LED_HOLD_MS;
}

static void handle_predictions(const ei_impulse_result_t &result, float window_rms, float applied_gain)
{
    ei_printf("[DSP:%dms NN:%dms RMS:%.4f/%.4f G:%.1fx]",
              result.timing.dsp, result.timing.classification, window_rms, dynamic_rms_gate, applied_gain);

    const char *best_label = "background_noise";
    float best_score = 0.0f;
    float siren_score = 0.0f;

    for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
        const char *lbl = result.classification[ix].label;
        float val = result.classification[ix].value;
        ei_printf(" %s:%.2f", lbl, val);
        if (val > best_score) {
            best_score = val;
            best_label = lbl;
        }
        if (strcmp(lbl, "siren_alarm") == 0) {
            siren_score = val;
        }
    }
    ei_printf("\n");

    // 1) Gate dinâmico de energia: ignora ruído ambiente normal da sala atual
    if (window_rms < dynamic_rms_gate) {
        siren_streak = 0;
        return;
    }

    unsigned long now = millis();

    // 2) Regra dedicada para sirene (mais responsiva no modo de janela 1,0 s)
    if (strcmp(best_label, "siren_alarm") == 0 && siren_score >= SIREN_STREAK_THRESHOLD) {
        siren_streak++;
        bool instant_confirm = (siren_score >= SIREN_INSTANT_THRESHOLD);
        bool streak_confirm = (siren_streak >= SIREN_CONSECUTIVE_WINDOWS);
        if ((instant_confirm || streak_confirm) && (now - last_siren_alert_ms >= DEBOUNCE_SIREN_MS)) {
            last_siren_alert_ms = now;
            siren_streak = 0;
            trigger_alert("siren_alarm", siren_score, window_rms);
        }
        return;
    }

    siren_streak = 0;

    // 3) Limiar de confiança e regras para eventos impulsivos
    if (best_score < CONFIDENCE_THRESHOLD || strcmp(best_label, "background_noise") == 0) {
        return;
    }

    if (strcmp(best_label, "glass_breaking") == 0) {
        if (now - last_glass_alert_ms >= DEBOUNCE_IMPULSIVE_MS) {
            last_glass_alert_ms = now;
            trigger_alert(best_label, best_score, window_rms);
        }
    } else if (strcmp(best_label, "knock_impact") == 0) {
        if (now - last_knock_alert_ms >= DEBOUNCE_IMPULSIVE_MS) {
            last_knock_alert_ms = now;
            trigger_alert(best_label, best_score, window_rms);
        }
    }
}

// -----------------------------------------------------------------------------
// Remoção de DC offset + cálculo exato de RMS e pico da janela
// -----------------------------------------------------------------------------
static float remove_dc_and_compute_rms(int32_t &out_peak_int)
{
    int16_t *buf = inference.buffer;
    const uint32_t n = inference.n_samples;
    out_peak_int = 0;
    if (n == 0) {
        return 0.0f;
    }

    int64_t sum = 0;
    for (uint32_t i = 0; i < n; i++) {
        sum += buf[i];
    }
    int32_t mean = static_cast<int32_t>(sum / static_cast<int64_t>(n));

    double sum_sq = 0.0;
    int32_t peak_int = 0;
    for (uint32_t i = 0; i < n; i++) {
        int32_t v = static_cast<int32_t>(buf[i]) - mean;
        if (v < -32768) v = -32768;
        if (v > 32767) v = 32767;
        buf[i] = static_cast<int16_t>(v);

        int32_t av = (v < 0) ? -v : v;
        if (av > peak_int) {
            peak_int = av;
        }
        float vf = static_cast<float>(v) / 32768.0f;
        sum_sq += static_cast<double>(vf * vf);
    }

    out_peak_int = peak_int;
    return sqrtf(static_cast<float>(sum_sq / static_cast<double>(n)));
}

// -----------------------------------------------------------------------------
// Normalização suave condicional (somente acima do gate dinâmico)
// -----------------------------------------------------------------------------
static float normalize_window_if_active(float window_rms, int32_t peak_int)
{
    if (window_rms < dynamic_rms_gate || peak_int <= 0) {
        return 1.0f;
    }

    float peak = static_cast<float>(peak_int) / 32768.0f;
    float gain = TARGET_PEAK / peak;
    if (gain < 1.0f) {
        return 1.0f;
    }
    if (gain > MAX_NORM_GAIN) {
        gain = MAX_NORM_GAIN;
    }

    int16_t *buf = inference.buffer;
    const uint32_t n = inference.n_samples;
    for (uint32_t i = 0; i < n; i++) {
        float scaled = static_cast<float>(buf[i]) * gain;
        if (scaled > 32767.0f) scaled = 32767.0f;
        if (scaled < -32768.0f) scaled = -32768.0f;
        buf[i] = static_cast<int16_t>(scaled);
    }

    return gain;
}

// -----------------------------------------------------------------------------
// Rotinas PDM (captura limpa de 1,0 s sem overrun — padrão Edge Impulse)
// -----------------------------------------------------------------------------
static void pdm_data_ready_inference_callback(void)
{
    int bytesAvailable = PDM.available();
    int bytesRead = PDM.read((char *)&sampleBuffer[0], bytesAvailable);

    if (inference.buf_ready == 0) {
        for (int i = 0; i < (bytesRead >> 1); i++) {
            inference.buffer[inference.buf_count++] = sampleBuffer[i];

            if (inference.buf_count >= inference.n_samples) {
                inference.buf_count = 0;
                inference.buf_ready = 1;
                break;
            }
        }
    }
}

static bool microphone_inference_start(uint32_t n_samples)
{
    inference.buffer = (int16_t *)malloc(n_samples * sizeof(int16_t));
    if (inference.buffer == nullptr) {
        return false;
    }

    inference.buf_count = 0;
    inference.n_samples = n_samples;
    inference.buf_ready = 1;

    PDM.onReceive(&pdm_data_ready_inference_callback);
    PDM.setBufferSize(4096);

    if (!PDM.begin(1, EI_CLASSIFIER_FREQUENCY)) {
        ei_printf("ERR: Falha ao iniciar microfone PDM!\n");
        free(inference.buffer);
        inference.buffer = nullptr;
        return false;
    }

    PDM.setGain(PDM_GAIN);
    return true;
}

static bool microphone_inference_record(void)
{
    inference.buf_count = 0;
    inference.buf_ready = 0;

    while (inference.buf_ready == 0) {
        delay(1);
    }

    return true;
}

static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr)
{
    numpy::int16_to_float(&inference.buffer[offset], out_ptr, length);
    return 0;
}
