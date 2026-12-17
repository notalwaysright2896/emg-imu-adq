#include <Arduino.h>
#include <math.h>
#include <Arduino_LSM9DS1.h>
#include <Wire.h>
#include "rf_model.h"
#include <mbed.h>
#include <string.h>

using namespace rtos;

// ======================================================
// TIPOS DE MOTOR
// ======================================================
enum MotorDir { DIR_STOP = 0, DIR_FWD = 1, DIR_REV = -1 };

typedef struct {
    volatile int8_t  target_dir;
    volatile uint8_t target_pwm;
    int8_t           current_dir;
    int16_t          current_pwm;
} MotorState;

// ======================================================
// FORWARD DECLARATIONS
// ======================================================
struct Biquad;
float biquad_process(Biquad *f, float x);
void calibrate_offsets();
void emg_imu_isr();
void rf_classifier_task();
void emg_imu_task();
void motor_control_task();
void motor_ramp_isr();
void tb6612_drive(uint8_t in1, uint8_t in2, uint8_t pwm_pin, int8_t dir, uint8_t magnitude);
void motor_step_ramp(MotorState *m);
void map_prediction_to_setpoint(int cls);
float window_rms(const float *w, uint16_t n);

// ======================================================
// CONFIGURACIÓN GENERAL
// ======================================================
static const uint16_t TOTAL_NR_FEATURES = 72;
static volatile int last_prediction = -1;

static const uint16_t FS_HZ = 2000;
static const uint32_t DT_US = 1000000UL / FS_HZ;

#define N_IMU_CHANNELS   6
#define N_FEATURES_IMU   54

// El IMU se lee una de cada IMU_DECIMATION muestras (ver ARREGLO 5).
// Con FS_HZ = 2000 y valor 4, el registro se refresca a 500 Hz, muy por
// encima de los ~105 Hz a los que el LSM9DS1 produce datos nuevos.
static const uint8_t IMU_DECIMATION = 4;

static const uint16_t WINDOW_SIZE = 768;
static const uint16_t STEP = 288;
static const uint16_t N_FEATURES_EMG = 6;

static const uint8_t EMG1_PIN = A0;
static const uint8_t EMG2_PIN = A1;
static const uint8_t EMG3_PIN = A2;
static const uint8_t EMG_FEATURES_NR = 18;
static volatile uint8_t emg_data_ready = 0;

// ------------------------------------------------------
// ARREGLO 3 — UMBRAL DE ACTIVACIÓN
// ------------------------------------------------------
// Valor calculado por el pipeline de entrenamiento
// (print_thresholds): mínimo RMS activo entre los 10 sujetos,
// multiplicado por THRESHOLD_SAFETY = 0.8.
//   Umbral global (ningún usuario se pierde) : 10.5 ADC
//   Umbral conservador p25 (más restrictivo) : 17.3 ADC
// El RMS se evalúa sobre la señal FILTRADA, sin normalizar,
// tomando el máximo de los tres canales.
// ARREGLO 6 — coste de Serial.
// Cada llamada a Serial.print sobre USB CDC puede bloquear ~10 ms esperando al
// host. Con nueve llamadas por ventana se consumian ~97 ms de los 144 ms
// disponibles y la frecuencia efectiva no pasaba de 1550 Hz. Con LOG_CSV_ONLY
// se emite UNA sola linea por ventana, ya formateada en un buffer.
#define LOG_CSV_ONLY 1

static const float RMS_ACTIVATION_THRESHOLD = 10.5f;
static volatile float last_window_rms = 0.0f;
static volatile uint32_t last_infer_us = 0;

static float features_raw_emg1[WINDOW_SIZE];
static float features_raw_emg2[WINDOW_SIZE];
static float features_raw_emg3[WINDOW_SIZE];
float sig_normal[WINDOW_SIZE];
float features_emg1[EMG_FEATURES_NR];
float features_emg2[EMG_FEATURES_NR];
float features_emg3[EMG_FEATURES_NR];

float features_imu[N_FEATURES_IMU];
float imu_flat[WINDOW_SIZE * N_IMU_CHANNELS];

static volatile float FINAL_VECTOR_EMG_IMU[TOTAL_NR_FEATURES];

// CALIBRACIÓN DC
static float offset_emg1 = 2048.0f;
static float offset_emg2 = 2048.0f;
static float offset_emg3 = 2048.0f;
#define CALIBRATION_SAMPLES 2000

void calibrate_offsets() {
    Serial.println("Calibrando offsets DC... brazo relajado.");
    float sum1 = 0, sum2 = 0, sum3 = 0;
    for (int i = 0; i < CALIBRATION_SAMPLES; i++) {
        sum1 += analogRead(EMG1_PIN);
        sum2 += analogRead(EMG2_PIN);
        sum3 += analogRead(EMG3_PIN);
        delayMicroseconds(500);
    }
    offset_emg1 = sum1 / CALIBRATION_SAMPLES;
    offset_emg2 = sum2 / CALIBRATION_SAMPLES;
    offset_emg3 = sum3 / CALIBRATION_SAMPLES;
    Serial.print("Offsets: ");
    Serial.print(offset_emg1); Serial.print(" ");
    Serial.print(offset_emg2); Serial.print(" ");
    Serial.println(offset_emg3);
}

// ======================================================
// FILTROS EMG — Notch 50Hz + Butterworth BP 30-800Hz
// ======================================================
typedef struct Biquad {
    float b0, b1, b2;
    float a1, a2;
    float x1, x2;
    float y1, y2;
} Biquad;

float biquad_process(Biquad *f, float x) {
    float y = f->b0*x + f->b1*f->x1 + f->b2*f->x2
                      - f->a1*f->y1 - f->a2*f->y2;
    f->x2 = f->x1;  f->x1 = x;
    f->y2 = f->y1;  f->y1 = y;
    return y;
}

#define NOTCH_B0  0.99738884f
#define NOTCH_B1 -1.97021865f
#define NOTCH_B2  0.99738884f
#define NOTCH_A1 -1.97021865f
#define NOTCH_A2  0.99477767f

#define BP0_B0  0.37932084f
#define BP0_B1  0.75864168f
#define BP0_B2  0.37932084f
#define BP0_A1  1.03038032f
#define BP0_A2  0.28857974f

#define BP1_B0  1.0f
#define BP1_B1  2.0f
#define BP1_B2  1.0f
#define BP1_A1  1.32403253f
#define BP1_A2  0.63959825f

#define BP2_B0  1.0f
#define BP2_B1 -2.0f
#define BP2_B2  1.0f
#define BP2_A1 -1.82821268f
#define BP2_A2  0.83680899f

#define BP3_B0  1.0f
#define BP3_B1 -2.0f
#define BP3_B2  1.0f
#define BP3_A1 -1.92330636f
#define BP3_A2  0.9319539f

typedef struct {
    float emg1;
    float emg2;
    float emg3;
    float ax;
    float ay;
    float az;
    float gx;
    float gy;
    float gz;
} SampleFrame;

static SampleFrame window_buffer[WINDOW_SIZE];

Biquad notch[3] = {
    {NOTCH_B0, NOTCH_B1, NOTCH_B2, NOTCH_A1, NOTCH_A2, 0,0,0,0},
    {NOTCH_B0, NOTCH_B1, NOTCH_B2, NOTCH_A1, NOTCH_A2, 0,0,0,0},
    {NOTCH_B0, NOTCH_B1, NOTCH_B2, NOTCH_A1, NOTCH_A2, 0,0,0,0},
};

Biquad bp[3][4] = {
    {
        {BP0_B0, BP0_B1, BP0_B2, BP0_A1, BP0_A2, 0,0,0,0},
        {BP1_B0, BP1_B1, BP1_B2, BP1_A1, BP1_A2, 0,0,0,0},
        {BP2_B0, BP2_B1, BP2_B2, BP2_A1, BP2_A2, 0,0,0,0},
        {BP3_B0, BP3_B1, BP3_B2, BP3_A1, BP3_A2, 0,0,0,0},
    },
    {
        {BP0_B0, BP0_B1, BP0_B2, BP0_A1, BP0_A2, 0,0,0,0},
        {BP1_B0, BP1_B1, BP1_B2, BP1_A1, BP1_A2, 0,0,0,0},
        {BP2_B0, BP2_B1, BP2_B2, BP2_A1, BP2_A2, 0,0,0,0},
        {BP3_B0, BP3_B1, BP3_B2, BP3_A1, BP3_A2, 0,0,0,0},
    },
    {
        {BP0_B0, BP0_B1, BP0_B2, BP0_A1, BP0_A2, 0,0,0,0},
        {BP1_B0, BP1_B1, BP1_B2, BP1_A1, BP1_A2, 0,0,0,0},
        {BP2_B0, BP2_B1, BP2_B2, BP2_A1, BP2_A2, 0,0,0,0},
        {BP3_B0, BP3_B1, BP3_B2, BP3_A1, BP3_A2, 0,0,0,0},
    },
};

float emg_filter(uint8_t ch, float sample) {
    sample = biquad_process(&notch[ch], sample);
    sample = biquad_process(&bp[ch][0], sample);
    sample = biquad_process(&bp[ch][1], sample);
    sample = biquad_process(&bp[ch][2], sample);
    sample = biquad_process(&bp[ch][3], sample);
    return sample;
}

// ======================================================
// BUFFERS Y ESTADO
// ======================================================
volatile bool sample_flag = false;
volatile uint32_t next_sample_us = 0;
static volatile uint16_t window_index = 0;

// ======================================================
// DRIVER DE MOTOR TB6612FNG + RAMPA TRAPEZOIDAL
// ======================================================
static const uint8_t PIN_STBY = D2;

static const uint8_t PIN_AIN1 = D3;
static const uint8_t PIN_AIN2 = D4;
static const uint8_t PIN_PWMA = D5;

static const uint8_t PIN_BIN1 = D6;
static const uint8_t PIN_BIN2 = D7;
static const uint8_t PIN_PWMB = D8;

static const uint8_t  PWM_MAX        = 255;
static const uint8_t  PWM_STEP       = 5;
static const uint32_t RAMP_PERIOD_MS = 20;

static const uint32_t PREDICTION_TIMEOUT_MS = 500;
static volatile uint32_t last_prediction_ms = 0;

static MotorState motorL = {DIR_STOP, 0, DIR_STOP, 0};
static MotorState motorR = {DIR_STOP, 0, DIR_STOP, 0};

void tb6612_drive(uint8_t in1, uint8_t in2, uint8_t pwm_pin,
                  int8_t dir, uint8_t magnitude) {
    if (dir == DIR_FWD) {
        digitalWrite(in1, HIGH);
        digitalWrite(in2, LOW);
    } else if (dir == DIR_REV) {
        digitalWrite(in1, LOW);
        digitalWrite(in2, HIGH);
    } else {
        digitalWrite(in1, HIGH);
        digitalWrite(in2, HIGH);
        magnitude = 0;
    }
    analogWrite(pwm_pin, magnitude);
}

void motor_step_ramp(MotorState *m) {
    int8_t  applied_dir = m->current_dir;
    uint8_t applied_mag = (uint8_t)m->current_pwm;

    if (m->target_dir != m->current_dir && m->current_pwm > 0) {
        m->current_pwm -= PWM_STEP;
        if (m->current_pwm < 0) m->current_pwm = 0;
        applied_dir = m->current_dir;
        applied_mag = (uint8_t)m->current_pwm;
    } else {
        m->current_dir = m->target_dir;
        if (m->current_pwm < (int16_t)m->target_pwm) {
            m->current_pwm += PWM_STEP;
            if (m->current_pwm > (int16_t)m->target_pwm)
                m->current_pwm = (int16_t)m->target_pwm;
        } else if (m->current_pwm > (int16_t)m->target_pwm) {
            m->current_pwm -= PWM_STEP;
            if (m->current_pwm < (int16_t)m->target_pwm)
                m->current_pwm = (int16_t)m->target_pwm;
        }
        applied_dir = m->current_dir;
        applied_mag = (uint8_t)m->current_pwm;
    }

    if (m == &motorL)
        tb6612_drive(PIN_AIN1, PIN_AIN2, PIN_PWMA, applied_dir, applied_mag);
    else
        tb6612_drive(PIN_BIN1, PIN_BIN2, PIN_PWMB, applied_dir, applied_mag);
}

void map_prediction_to_setpoint(int cls) {
    switch (cls) {
        case 0:
            motorL.target_dir = DIR_STOP; motorL.target_pwm = 0;
            motorR.target_dir = DIR_STOP; motorR.target_pwm = 0;
            break;
        case 1:
            motorL.target_dir = DIR_FWD;  motorL.target_pwm = PWM_MAX;
            motorR.target_dir = DIR_REV;  motorR.target_pwm = PWM_MAX;
            break;
        case 2:
            motorL.target_dir = DIR_REV;  motorL.target_pwm = PWM_MAX;
            motorR.target_dir = DIR_FWD;  motorR.target_pwm = PWM_MAX;
            break;
        case 3:
            motorL.target_dir = DIR_FWD;  motorL.target_pwm = PWM_MAX;
            motorR.target_dir = DIR_FWD;  motorR.target_pwm = PWM_MAX;
            break;
        case 4:
            motorL.target_dir = DIR_REV;  motorL.target_pwm = PWM_MAX;
            motorR.target_dir = DIR_REV;  motorR.target_pwm = PWM_MAX;
            break;
        default:
            motorL.target_dir = DIR_STOP; motorL.target_pwm = 0;
            motorR.target_dir = DIR_STOP; motorR.target_pwm = 0;
            break;
    }
}

// ======================================================
// RMS DE VENTANA (sobre señal filtrada, sin normalizar)
// ======================================================
// Réplica de np.sqrt(np.mean(w**2)) del pipeline de entrenamiento.
float window_rms(const float *w, uint16_t n) {
    float s = 0.0f;
    for (uint16_t i = 0; i < n; i++) s += w[i] * w[i];
    return sqrtf(s / (float)n);
}

// ======================================================
// FEATURES EMG
// ======================================================
// Orden exacto de extract_emg_features() del pipeline:
//   [0] MAV  [1] STD  [2] RMS  [3] WL  [4] Range  [5] ZC
// Las seis se calculan sobre la ventana NORMALIZADA (media 0, sigma 1),
// igual que en Python.
void compute_features(const float *win, uint16_t n, float out_features[N_FEATURES_EMG]) {
  float sum_normal = 0.0f, sum_std = 0.0f;

  for (uint16_t i = 0; i < n; ++i) sum_normal += win[i];
  float mean = sum_normal / (float)n;

  for (uint16_t i = 0; i < n; i++) {
    float diff = win[i] - mean;
    sum_std += diff * diff;
  }
  float sig_std = sqrtf(sum_std / (float)n);

  // Python: if sig_std > 1e-8 -> normaliza; si no, usa la señal tal cual.
  if (sig_std > 1e-8f) {
    for (uint16_t i = 0; i < n; i++) sig_normal[i] = (win[i] - mean) / sig_std;
  } else {
    for (uint16_t i = 0; i < n; i++) sig_normal[i] = win[i];
  }

  // ARREGLO 1 — out_features[1] debe ser la desviación de la señal
  // NORMALIZADA (como np.std(sig_norm) en Python), no la de la señal cruda.
  float mean_n = 0.0f;
  for (uint16_t i = 0; i < n; i++) mean_n += sig_normal[i];
  mean_n /= (float)n;
  float acc_n = 0.0f;
  for (uint16_t i = 0; i < n; i++) {
    float d = sig_normal[i] - mean_n;
    acc_n += d * d;
  }
  float std_norm = sqrtf(acc_n / (float)n);

  float sum_sq = 0.0f, sum_abs = 0.0f, wl = 0.0f;
  float max_val = -1e9f, min_val = 1e9f;
  for (uint16_t i = 0; i < n; i++) {
    float sample = sig_normal[i];
    sum_sq  += sample * sample;
    sum_abs += fabsf(sample);
    if (i > 0) wl += fabsf(sig_normal[i] - sig_normal[i - 1]);
    if (sample > max_val) max_val = sample;
    if (sample < min_val) min_val = sample;
  }

  float mav   = sum_abs / (float)n;
  float rms   = sqrtf(sum_sq / (float)n);
  float range = max_val - min_val;

  // ZC como np.sum(np.diff(np.sign(sig_norm)) != 0): cuenta todo cambio
  // de signo, incluidas las transiciones que pasan exactamente por cero.
  uint16_t zc = 0;
  for (uint16_t i = 0; i < n - 1; i++) {
    float a = sig_normal[i], b = sig_normal[i + 1];
    int sa = (a > 0.0f) - (a < 0.0f);
    int sb = (b > 0.0f) - (b < 0.0f);
    if (sa != sb) zc++;
  }

  out_features[0] = mav;
  out_features[1] = std_norm;
  out_features[2] = rms;
  out_features[3] = wl;
  out_features[4] = range;
  out_features[5] = (float)zc;
}

// ======================================================
// FEATURES IMU
// ======================================================
void compute_imu_features(const float *imu_win, uint16_t n, float out_features[N_FEATURES_IMU]) {
  uint8_t feat_idx = 0;
  const uint16_t mid = n / 2;

  float sum_t  = 0.0f;
  float sum_t2 = 0.0f;
  for (uint16_t i = 0; i < n; i++) {
    sum_t  += (float)i;
    sum_t2 += (float)i * (float)i;
  }
  float denom_t = (float)n * sum_t2 - sum_t * sum_t;

  for (uint8_t ch = 0; ch < N_IMU_CHANNELS; ch++) {
    float sum_abs = 0.0f, sum_sq = 0.0f, sum_val = 0.0f, wl = 0.0f;
    for (uint16_t i = 0; i < n; i++) {
      float v = imu_win[i * N_IMU_CHANNELS + ch];
      sum_abs += fabsf(v);
      sum_sq  += v * v;
      sum_val += v;
      if (i > 0) wl += fabsf(v - imu_win[(i-1) * N_IMU_CHANNELS + ch]);
    }
    float mean_ch = sum_val / (float)n;
    float var_ch  = sum_sq / (float)n - mean_ch * mean_ch;
    if (var_ch < 0.0f) var_ch = 0.0f;          // protege contra error de redondeo
    out_features[feat_idx++] = sum_abs / (float)n;
    out_features[feat_idx++] = sqrtf(var_ch);
    out_features[feat_idx++] = sqrtf(sum_sq / (float)n);
    out_features[feat_idx++] = wl;
  }

  for (uint8_t ch = 0; ch < N_IMU_CHANNELS; ch++) {
    float sum_val = 0.0f;
    for (uint16_t i = 0; i < n; i++) sum_val += imu_win[i * N_IMU_CHANNELS + ch];
    out_features[feat_idx++] = sum_val / (float)n;
  }

  for (uint8_t ch = 0; ch < N_IMU_CHANNELS; ch++) {
    // ARREGLO 2 — el centinela del máximo debe ser el valor MÁS BAJO posible
    // y el del mínimo el MÁS ALTO, para que la primera muestra los desplace.
    // Antes estaba al revés y range devolvía 2e9 constante.
    float max_val = -1e9f, min_val = 1e9f;
    float sum_tx = 0.0f, sum_x = 0.0f, e1 = 0.0f, e2 = 0.0f;
    for (uint16_t i = 0; i < n; i++) {
      float v = imu_win[i * N_IMU_CHANNELS + ch];
      if (v > max_val) max_val = v;
      if (v < min_val) min_val = v;
      sum_tx += (float)i * v;
      sum_x  += v;
      if (i < mid) e1 += v * v;
      else         e2 += v * v;
    }
    float range = max_val - min_val;
    float slope = (denom_t > 1e-8f) ? ((float)n * sum_tx - sum_t * sum_x) / denom_t : 0.0f;
    // Python: e1_mean / (e2_mean + 1e-8)
    float ratio = (e1 / (float)mid) / ((e2 / (float)(n - mid)) + 1e-8f);
    out_features[feat_idx++] = range;
    out_features[feat_idx++] = slope;
    out_features[feat_idx++] = ratio;
  }

  const uint8_t CORR_I[6] = {0, 0, 1, 3, 3, 4};
  const uint8_t CORR_J[6] = {1, 2, 2, 4, 5, 5};
  for (uint8_t p = 0; p < 6; p++) {
    uint8_t ci = CORR_I[p], cj = CORR_J[p];
    float mean_i = 0.0f, mean_j = 0.0f;
    for (uint16_t i = 0; i < n; i++) {
      mean_i += imu_win[i * N_IMU_CHANNELS + ci];
      mean_j += imu_win[i * N_IMU_CHANNELS + cj];
    }
    mean_i /= (float)n;
    mean_j /= (float)n;
    float cov = 0.0f, std_i = 0.0f, std_j = 0.0f;
    for (uint16_t i = 0; i < n; i++) {
      float xi = imu_win[i * N_IMU_CHANNELS + ci] - mean_i;
      float xj = imu_win[i * N_IMU_CHANNELS + cj] - mean_j;
      cov   += xi * xj;
      std_i += xi * xi;
      std_j += xj * xj;
    }
    // Python: mean(xi*xj) / (std(xi)*std(xj)), con guarda sobre el producto de std
    float sdi = sqrtf(std_i / (float)n);
    float sdj = sqrtf(std_j / (float)n);
    float denom = sdi * sdj;
    out_features[feat_idx++] = (denom > 1e-8f) ? ((cov / (float)n) / denom) : 0.0f;
  }
}

// ======================================================
// RTOS CONFIG
// ======================================================
Thread emg_imu_thread(osPriorityNormal, 4096);
Thread rf_classifier(osPriorityNormal1, 4096);
Thread motor_thread(osPriorityNormal2, 2048);
Semaphore emg_imu_sem(0);
Semaphore rf_classifier_sem(0);
Semaphore motor_sem(0);
mbed::Ticker emg_imu_ticker;
mbed::Ticker motor_ramp_ticker;

// ======================================================
// SETUP
// ======================================================
void setup() {
  Serial.begin(115200);
  while (!Serial) {}
  IMU.begin();
  // Bus I2C del LSM9DS1 a 400 kHz (fast mode). Medido en la placa: reduce cada
  // lectura de 1011 us a 327 us. El sensor admite esta velocidad segun su hoja
  // de datos. Segun la version del core, el LSM9DS1 del Nano 33 cuelga de Wire
  // o de Wire1, asi que se configuran ambos: fijar solo Wire1 dejaba el bus en
  // 100 kHz y la frecuencia efectiva se quedaba en 1605 Hz.
  Wire.setClock(400000);
  Wire1.setClock(400000);
  analogReadResolution(12);
  pinMode(EMG1_PIN, INPUT);
  pinMode(EMG2_PIN, INPUT);
  pinMode(EMG3_PIN, INPUT);

  pinMode(PIN_STBY, OUTPUT);
  pinMode(PIN_AIN1, OUTPUT);
  pinMode(PIN_AIN2, OUTPUT);
  pinMode(PIN_PWMA, OUTPUT);
  pinMode(PIN_BIN1, OUTPUT);
  pinMode(PIN_BIN2, OUTPUT);
  pinMode(PIN_PWMB, OUTPUT);
  digitalWrite(PIN_STBY, HIGH);
  tb6612_drive(PIN_AIN1, PIN_AIN2, PIN_PWMA, DIR_STOP, 0);
  tb6612_drive(PIN_BIN1, PIN_BIN2, PIN_PWMB, DIR_STOP, 0);

  calibrate_offsets();

  last_prediction_ms = millis();

  emg_imu_thread.start(emg_imu_task);
  rf_classifier.start(rf_classifier_task);
  motor_thread.start(motor_control_task);

  emg_imu_ticker.attach_us(emg_imu_isr, 500);
  motor_ramp_ticker.attach(motor_ramp_isr, (float)RAMP_PERIOD_MS/1000.0f);

  Serial.println("EMG + Notch + Butterworth + features + umbral de activacion + control motor iniciado.");
}

void loop() {}

void emg_imu_isr() {
    emg_imu_sem.release();
}

void motor_ramp_isr() {
    motor_sem.release();
}

// ======================================================
// TAREA DE CONTROL DE MOTOR
// ======================================================
void motor_control_task() {
  while (true) {
    motor_sem.acquire();

    if ((millis() - last_prediction_ms) > PREDICTION_TIMEOUT_MS) {
      motorL.target_dir = DIR_STOP; motorL.target_pwm = 0;
      motorR.target_dir = DIR_STOP; motorR.target_pwm = 0;
    }

    motor_step_ramp(&motorL);
    motor_step_ramp(&motorR);
  }
}

void rf_classifier_task() {
  const char* gesture_labels[] = {
    "paro", "giro_derecha", "giro_izquierda", "extension", "flexion"
  };
  while (true) {
    rf_classifier_sem.acquire();
    int cls = last_prediction;

    // ARREGLO 3 — si la compuerta bloqueó (cls = -1) se fuerza paro; la rampa
    // frena de forma suave y nunca se conserva el comando anterior.
    map_prediction_to_setpoint((cls >= 0 && cls < 5) ? cls : 0);

    // ARREGLO 6 — UNA sola llamada a Serial por ventana.
    // Formato: D,<millis>,<clase>,<rms>   con clase = -1 si no hubo activación.
    float r = last_window_rms;
    int r_ent = (int)r;
    int r_dec = (int)((r - (float)r_ent) * 100.0f + 0.5f);
    if (r_dec > 99) { r_ent++; r_dec = 0; }
    char linea[48];
    snprintf(linea, sizeof(linea), "D,%lu,%d,%d.%02d",
             (unsigned long)millis(), cls, r_ent, r_dec);
    Serial.println(linea);

#if !LOG_CSV_ONLY
    if (cls >= 0 && cls < 5) {
      Serial.print("Gesto: ");
      Serial.println(gesture_labels[cls]);
    } else {
      Serial.println("Sin activacion -> paro");
    }
#else
    (void)gesture_labels;
#endif

    last_prediction_ms = millis();
  }
}

void emg_imu_task() {
  while (true) {
    emg_imu_sem.acquire();

    int raw_emg1 = analogRead(EMG1_PIN);
    int raw_emg2 = analogRead(EMG2_PIN);
    int raw_emg3 = analogRead(EMG3_PIN);

    float v_centered_emg1 = (float)raw_emg1 - offset_emg1;
    float v_centered_emg2 = (float)raw_emg2 - offset_emg2;
    float v_centered_emg3 = (float)raw_emg3 - offset_emg3;

    float v_filt_emg1 = emg_filter(0, v_centered_emg1);
    float v_filt_emg2 = emg_filter(1, v_centered_emg2);
    float v_filt_emg3 = emg_filter(2, v_centered_emg3);

    // ARREGLO 5 — frecuencia de muestreo real.
    // Medido en la placa: cada IMU.readXxx() cuesta 1011 us con el bus I2C a
    // 100 kHz, de modo que las dos lecturas consumían 2022 us por muestra
    // frente a un presupuesto de 500 us. La frecuencia efectiva caía a ~255 Hz
    // y, al estar los filtros calculados para 2000 Hz, su banda real se
    // desplazaba a 3.8-102 Hz. Dos medidas corrigen esto:
    //   1) el bus se eleva a 400 kHz en setup(), lo que reduce cada lectura a
    //      327 us (medido);
    //   2) el IMU se consulta una de cada IMU_DECIMATION muestras.
    // El sensor entrega datos nuevos a ~105 Hz (ODR por omisión del LSM9DS1),
    // de modo que leerlo a 500 Hz lo sobremuestrea casi cinco veces y la serie
    // temporal resultante es equivalente a la de los archivos de
    // entrenamiento, donde el valor se repite durante unas 19 muestras.
    // Entre lecturas se conserva el último valor, sin consultar disponibilidad.
    static float ax = 0, ay = 0, az = 0, gx = 0, gy = 0, gz = 0;
    static uint8_t imu_div = 0;
    if (imu_div == 0) {
      IMU.readAcceleration(ax, ay, az);
      IMU.readGyroscope(gx, gy, gz);
    }
    if (++imu_div >= IMU_DECIMATION) imu_div = 0;

    window_buffer[window_index].emg1 = v_filt_emg1;
    window_buffer[window_index].emg2 = v_filt_emg2;
    window_buffer[window_index].emg3 = v_filt_emg3;
    window_buffer[window_index].ax   = ax;
    window_buffer[window_index].ay   = ay;
    window_buffer[window_index].az   = az;
    window_buffer[window_index].gx   = gx;
    window_buffer[window_index].gy   = gy;
    window_buffer[window_index].gz   = gz;
    window_index++;

    // --- Diagnóstico: frecuencia de muestreo efectiva, una vez por segundo ---
    static uint32_t diag_n = 0, diag_t0 = 0;
    if (diag_t0 == 0) diag_t0 = millis();
    if (++diag_n >= FS_HZ) {
      uint32_t dt = millis() - diag_t0;
      uint32_t hz = dt ? (1000UL * diag_n / dt) : 0;
      char d[56];
      snprintf(d, sizeof(d), "FS,%lu,Hz,infer,%lu,us",
               (unsigned long)hz, (unsigned long)last_infer_us);
      Serial.println(d);
      diag_n = 0; diag_t0 = millis();
    }

    if (window_index >= WINDOW_SIZE) {
      for (uint16_t i = 0; i < WINDOW_SIZE; i++) {
        features_raw_emg1[i] = window_buffer[i].emg1;
        features_raw_emg2[i] = window_buffer[i].emg2;
        features_raw_emg3[i] = window_buffer[i].emg3;
      }

      // ARREGLO 3 — compuerta de activación: RMS de la ventana filtrada
      // sin normalizar, máximo de los tres canales (igual que el criterio
      // usado en el entrenamiento para seleccionar ventanas activas).
      float rms1 = window_rms(features_raw_emg1, WINDOW_SIZE);
      float rms2 = window_rms(features_raw_emg2, WINDOW_SIZE);
      float rms3 = window_rms(features_raw_emg3, WINDOW_SIZE);
      float rms_max = rms1;
      if (rms2 > rms_max) rms_max = rms2;
      if (rms3 > rms_max) rms_max = rms3;
      last_window_rms = rms_max;

      if (rms_max < RMS_ACTIVATION_THRESHOLD) {
        last_prediction = -1;              // sin activación: no se clasifica
      } else {
        compute_features(features_raw_emg1, WINDOW_SIZE, features_emg1);
        compute_features(features_raw_emg2, WINDOW_SIZE, features_emg2);
        compute_features(features_raw_emg3, WINDOW_SIZE, features_emg3);

        for (uint8_t i = 0; i < N_FEATURES_EMG; i++) {
          FINAL_VECTOR_EMG_IMU[i]                      = features_emg1[i];
          FINAL_VECTOR_EMG_IMU[N_FEATURES_EMG + i]     = features_emg2[i];
          FINAL_VECTOR_EMG_IMU[2 * N_FEATURES_EMG + i] = features_emg3[i];
        }

        for (uint16_t i = 0; i < WINDOW_SIZE; i++) {
          imu_flat[i*6+0] = window_buffer[i].ax;
          imu_flat[i*6+1] = window_buffer[i].ay;
          imu_flat[i*6+2] = window_buffer[i].az;
          imu_flat[i*6+3] = window_buffer[i].gx;
          imu_flat[i*6+4] = window_buffer[i].gy;
          imu_flat[i*6+5] = window_buffer[i].gz;
        }
        compute_imu_features(imu_flat, WINDOW_SIZE, features_imu);
        for (uint16_t i = 0; i < N_FEATURES_IMU; i++)
          FINAL_VECTOR_EMG_IMU[EMG_FEATURES_NR + i] = features_imu[i];

        uint32_t t0 = micros();
        last_prediction = rf_predict((const float*)FINAL_VECTOR_EMG_IMU);
        last_infer_us = micros() - t0;   // se reporta en la linea FS, no aqui
      }

      // ARREGLO 4 — el deslizamiento de la ventana se hace aquí, de forma
      // síncrona. Antes ocurría en rf_classifier_task, de modo que este hilo
      // podía escribir en window_buffer[768] antes de que el otro reiniciara
      // el índice: desbordamiento de un elemento.
      memmove(window_buffer, window_buffer + STEP,
              (WINDOW_SIZE - STEP) * sizeof(SampleFrame));
      window_index = WINDOW_SIZE - STEP;

      rf_classifier_sem.release();
    }
  }
}
