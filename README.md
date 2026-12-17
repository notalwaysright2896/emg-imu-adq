# EMG + IMU gesture classification on Arduino Nano 33 BLE Sense

Firmware and training pipeline from my master's thesis: real-time
classification of five hand/wrist gestures from three surface-EMG channels and
an IMU, running entirely on a Cortex-M4 (nRF52840) under Mbed OS. The predicted
gesture drives two DC motors through a TB6612FNG driver.

Gestures: `paro` (rest), `giro_derecha`, `giro_izquierda`, `extension`, `flexion`.

The firmware was later ported to Zephyr RTOS:
[emg-zephyr](https://github.com/notalwaysright2896/emg-zephyr).

## Repository layout

```
capture/emg_imu_capture/     data-acquisition sketch (EMG at 2 kHz + IMU at ~104 Hz over serial)
training/train_and_export.py feature extraction, SVM vs Random Forest evaluation, export to C
firmware/emg_imu_control/    on-device inference + motor control (Mbed RTOS threads)
```

## Pipeline

1. **Capture.** Three Mbed threads: EMG sampling at 2 kHz from a `Ticker`, IMU
   sampling at ~104 Hz, and a low-priority serial thread draining a ring buffer.
   Frames carry a start-of-frame marker, a frame ID, a timestamp and a CRC-8.
2. **Training (Python).**
   - Filtering: notch at 50 Hz (Q = 30) plus a 4th-order Butterworth band-pass
     from 30 to 800 Hz, as second-order sections identical to the firmware.
   - Rest trimming and an RMS activation filter select the active windows.
   - Windows of 768 samples (384 ms) with a 288-sample step.
   - 72 features: 6 per EMG channel on the normalised window (MAV, STD, RMS,
     WL, range, zero crossings) plus 54 IMU features (MAV, STD, RMS, WL, mean,
     range, slope, energy ratio and six cross-correlations). All are O(N), with
     no FFT or sorting, so they fit the MCU.
   - Evaluation with grouped cross-validation and leave-one-subject-out (LOSO).
   - The final Random Forest (40 trees, depth 15) and its scaler are exported
     to `rf_model.c` / `rf_model.h`.
3. **Firmware.** Same filters and features in C, an RMS activation gate (no
   classification below the threshold), Random Forest inference, and a
   trapezoidal speed ramp with a 500 ms watchdog that stops the motors if
   predictions stop arriving.

## Results

The training script records a reference result of **84.4 % accuracy in
leave-one-subject-out evaluation** for the Random Forest with 72 features
(SVM RBF: 80.5 %).

## Lessons learned on the hardware

The firmware comments document the issues found while bringing it up:

- **The I2C IMU reads broke the sample rate.** Each `IMU.readXxx()` took about
  1 ms on a 100 kHz bus, so the effective sample rate dropped from 2000 Hz to
  about 255 Hz and the filters' passband shifted accordingly. Raising the bus to
  400 kHz and reading the IMU on 1 of every 4 cycles fixed it.
- **Blocking serial output.** USB CDC prints could block for about 10 ms each;
  they are now reduced to one formatted line per window.
- **Python/C parity.** Several feature mismatches between NumPy and C (for
  example the min/max sentinels and normalised STD) were fixed so that on-device
  features match training.
- **Gyroscope overflow in the recordings.** The capture sketch transmits the gyro
  as `int16_t (dps × 1000)`, which wraps above ±32.767 dps. This was found later,
  during the Zephyr port, and affects the training data; it is an open item.

## Notes

- The recordings are not included. The training script expects files named
  `subject_XX_<gesture>.txt` in the folder pointed to by `EMG_DATA_DIR`.
- `firmware/emg_imu_control/rf_model.cpp` is the model that was flashed on the
  Arduino. Running the training script produces a newer model (the one used in
  the Zephyr port).
- Libraries: `Arduino_LSM9DS1` and the Mbed OS core for the Nano 33 BLE.
