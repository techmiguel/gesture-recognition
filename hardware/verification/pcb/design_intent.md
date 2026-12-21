# Design intent

Read by the independent reviewer. Facts the schematic cannot show; keep it short.

- Purpose of the board: wearable/handheld gesture recognizer. ESP32-S3-WROOM-1-N8R8 runs the Conv1D
  model from this repo on MPU-6050 data (100 Hz, I2C 400 kHz); same module and IMU as the devkit
  build the dataset was captured with.
- Supply input (voltage range, source, max current): USB-C 5 V (no PD, 5.1k CC pull-downs) or a 1S
  LiPo (3.0-4.2 V). Power path: Schottky from VBUS and P-MOSFET from the battery into VSYS; AP2112K
  3.3 V LDO (600 mA). MCP73831 charges at ~213 mA (R4 = 4.7k).
- Loads and their currents (motors, relays, LEDs, radios): ESP32-S3 Wi-Fi/BLE peaks ~350-500 mA;
  MPU-6050 ~4 mA; two indicator LEDs ~2 mA.
- External connectors and what plugs into them: J1 USB-C (power, native USB CDC/JTAG for flashing);
  J2 JST PH 2-pin for a 1S LiPo (pin 1 +, pin 2 -; battery leads vary, check before plugging).
- Environment (temperature, humidity, mains, battery, enclosure): indoor, worn or held; LiPo cell
  inside a printed case; no mains.
- Target fab/assembly house and process: JLCPCB, 2 layers 1.6 mm, standard process, top-side SMT.
- Decisions that look wrong but are intentional: antenna end of the module at the board edge with
  no copper on either layer in the 6 mm band below it; the module's ground pad has no thermal vias
  (0.2 mm holes removed); I2C stays on GPIO8/9 to match the firmware; IMU INT wired to GPIO7 though
  the current firmware polls; routing done by an autorouter and needs a human review.
