#include <Arduino.h>
#include <mbed.h>
#include "rtos.h"
#include <Arduino_LSM9DS1.h>

using namespace rtos;

#define SERIAL_CHUNK_SIZE 64

#define EMG_FRAME_SIZE  (2 + 1 + 4 + 4 + 6 + 1)
#define IMU_FRAME_SIZE  (2 + 1 + 4 + 4 + 12 + 1)
// SOF + 'I' + frame_id + ts + (acc+gyr) + crc


/* ================= CONFIG ================= */

#define EMG1_ADC A0
#define EMG2_ADC A1
#define EMG3_ADC A2

/* ================= IMU ================= */

uint8_t imu_payload_acc[6];
uint8_t imu_payload_gyr[6];

#define IMU_SUB_ACC 'A'
#define IMU_SUB_GYR 'G'

#define BUFFER_SIZE 8192
#define EMG_PERIOD_US 500   // 2 kHz
#define IMU_SAMPLE_PERIOD_US 9615 // 104 hz

/* ================= FRAME ================= */

static const uint8_t SOF[2] = {0xAA, 0x55};
uint32_t emg_frame_id = 0;
uint32_t imu_frame_id = 0;

/* ================= RING BUFFER ================= */

uint8_t ring[BUFFER_SIZE];
volatile uint16_t w_idx = 0;
volatile uint16_t r_idx = 0;

inline uint16_t ring_next(uint16_t i) {
    return (i + 1) % BUFFER_SIZE;
}

bool ring_write(uint8_t b) {
    uint16_t n = ring_next(w_idx);
    if (n == r_idx) return false;
    ring[w_idx] = b;
    w_idx = n;
    return true;
}

bool ring_read(uint8_t &b) {
    if (r_idx == w_idx) return false;
    b = ring[r_idx];
    r_idx = ring_next(r_idx);
    return true;
}

inline uint16_t ring_used() {
    if (w_idx >= r_idx) return w_idx - r_idx;
    return BUFFER_SIZE - (r_idx - w_idx);
}

inline uint16_t ring_free() {
    // -1 para distinguir full vs empty
    return BUFFER_SIZE - ring_used() - 1;
}


/* ================= RTOS ================= */

Thread emg_thread(osPriorityHigh, 4096);
Thread serial_thread(osPriorityLow, 4096);
Thread imu_thread_sample(osPriorityNormal, 4096);

Semaphore emg_sem(0);
Semaphore imu_sem_sample(0);
Semaphore serial_sem(0);

mbed::Ticker emg_ticker;
mbed::Ticker imu_ticker;

/* ================= CRC ================= */

uint8_t crc8(const uint8_t *data, size_t len) {
    uint8_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++)
            crc = (crc & 0x80) ? (crc << 1) ^ 0x07 : (crc << 1);
    }
    return crc;
}

/* Commit imu frame*/
/* ================= IMU FRAME COMMIT ================= */

void commitIMUFrame(uint8_t *acc_payload, uint8_t *gyr_payload)
{
    uint8_t payload[12];

    // concat accel + gyro
    for (int i = 0; i < 6; i++) {
        payload[i]     = acc_payload[i];
        payload[i + 6] = gyr_payload[i];
    }

    uint8_t crc = crc8(payload, 12);

    uint32_t frame_id = imu_frame_id++;
    uint32_t ts = micros();

    core_util_critical_section_enter();

    if (ring_free() < IMU_FRAME_SIZE) {
        core_util_critical_section_exit();
        return; // drop consciente
    }

    ring_write(0xAA);
    ring_write(0x55);
    ring_write('I');

    ring_write((frame_id >> 24) & 0xFF);
    ring_write((frame_id >> 16) & 0xFF);
    ring_write((frame_id >> 8)  & 0xFF);
    ring_write(frame_id & 0xFF);

    ring_write((ts >> 24) & 0xFF);
    ring_write((ts >> 16) & 0xFF);
    ring_write((ts >> 8)  & 0xFF);
    ring_write(ts & 0xFF);

    for (int i = 0; i < 12; i++)
        ring_write(payload[i]);

    ring_write(crc);

    if (ring_used() >= SERIAL_CHUNK_SIZE) {
        serial_sem.release();
    }

    core_util_critical_section_exit();
}


/* ================= ISR ================= */

void emg_isr() {
    emg_sem.release();
}

void imu_isr_sample(){
    imu_sem_sample.release();
}

/* ================= EMG THREAD ================= */

void emg_task() {
    uint8_t payload[6];

    while (true) {
        emg_sem.acquire();

        uint16_t s1 = analogRead(EMG1_ADC); 
        uint16_t s2 = analogRead(EMG2_ADC); 
        uint16_t s3 = analogRead(EMG3_ADC); 
        payload[0] = s1 >> 8; 
        payload[1] = s1; 
        payload[2] = s2 >> 8; 
        payload[3] = s2; 
        payload[4] = s3 >> 8;
        payload[5] = s3; 
        uint32_t ts = micros(); 
        uint32_t id = emg_frame_id++; 
        uint8_t crc = crc8(payload, 6);

       core_util_critical_section_enter();

        if (ring_free() < EMG_FRAME_SIZE) {
            core_util_critical_section_exit();
            // drop consciente del frame EMG
            return;
        }

        ring_write(SOF[0]);
        ring_write(SOF[1]);
        ring_write('E');

        for (int i = 3; i >= 0; i--)
            ring_write((id >> (8*i)) & 0xFF);

        for (int i = 3; i >= 0; i--)
            ring_write((ts >> (8*i)) & 0xFF);

        for (int i = 0; i < 6; i++)
            ring_write(payload[i]);

        ring_write(crc);

        // 👉 despierta serial si ya hay un chunk
        if (ring_used() >= SERIAL_CHUNK_SIZE) {
            serial_sem.release();
        }

        core_util_critical_section_exit();
            }
        }

bool acc_data_av = 0;
bool gyr_data_av = 0;
void imu_task_sample()
{
    float ax, ay, az;
    float gx, gy, gz;

    while(true){
        imu_sem_sample.acquire();

         if (IMU.accelerationAvailable())
         {
            IMU.readAcceleration(ax, ay, az);
            acc_data_av = true;
         }

         if (IMU.gyroscopeAvailable())
         {
            IMU.readGyroscope(gx, gy, gz);
            gyr_data_av = true;
         }

        int16_t acc_x = ax * 1000;
        int16_t acc_y = ay * 1000;
        int16_t acc_z = az * 1000;

        int16_t gyr_x = gx * 1000;
        int16_t gyr_y = gy * 1000;
        int16_t gyr_z = gz * 1000;

        imu_payload_acc[0] = acc_x >> 8; imu_payload_acc[1] = acc_x;
        imu_payload_acc[2] = acc_y >> 8; imu_payload_acc[3] = acc_y;
        imu_payload_acc[4] = acc_z >> 8; imu_payload_acc[5] = acc_z;

        imu_payload_gyr[0] = gyr_x >> 8; imu_payload_gyr[1] = gyr_x;
        imu_payload_gyr[2] = gyr_y >> 8; imu_payload_gyr[3] = gyr_y;
        imu_payload_gyr[4] = gyr_z >> 8; imu_payload_gyr[5] = gyr_z;

        if (acc_data_av && gyr_data_av)
        {
            commitIMUFrame(imu_payload_acc, imu_payload_gyr);
            acc_data_av = false;
            gyr_data_av = false;
        }

        
        }
}


/* ================= SERIAL THREAD ================= */

void serial_task() {
    uint8_t chunk[SERIAL_CHUNK_SIZE];

    while (true) {
        serial_sem.acquire();

        size_t n = 0;
        while (n < SERIAL_CHUNK_SIZE && ring_read(chunk[n])) {
            n++;
        }

        if (n > 0) {
            Serial.write(chunk, n);
        }
    }
}


/* ================= SETUP ================= */

void setup() {
    Serial.begin(921600);
    delay(2000);
    IMU.begin();

    pinMode(EMG1_ADC, INPUT);
    pinMode(EMG2_ADC, INPUT);
    pinMode(EMG3_ADC, INPUT);
    analogReadResolution(12);

    /*Start threads*/
    emg_thread.start(emg_task);
    imu_thread_sample.start(imu_task_sample);
    serial_thread.start(serial_task);

    emg_ticker.attach_us(emg_isr, EMG_PERIOD_US);
    imu_ticker.attach_us(imu_isr_sample, IMU_SAMPLE_PERIOD_US);
    
}

void loop() {
    delay(1000);
}
