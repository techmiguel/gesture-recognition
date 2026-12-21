# GR-H1 board: results

**Status: design only.** Not fabricated, not assembled, nothing measured on hardware. The routing
was done by an autorouter and must be reviewed by hand before an order (see the review list).

![front](docs/pcb-front.png)

| | |
|---|---|
| Size | 34 × 54 mm, 2 layers, 1.6 mm, 1.5 mm corner radius |
| MCU | ESP32-S3-WROOM-1-N8R8 (8 MB flash, 8 MB octal PSRAM): same chip configuration as the devkit, so both firmwares and the float32 model (PSRAM tensor arena) run unchanged |
| IMU | MPU-6050 (QFN-24), kept so the dataset and the trained model stay valid |
| Power | USB-C 5 V (5.1 kΩ CC pull-downs, USBLC6-2SC6 ESD) or a 1S LiPo on a JST PH 2-pin; Schottky + P-MOSFET power path; MCP73831 charger (~213 mA); AP2112K 3.3 V LDO (600 mA) |
| User I/O | RESET, BOOT and USER buttons, charge LED (red), user LED (green) |
| Files | `gesture-board.kicad_sch`, `gesture-board.kicad_pcb` (KiCad 9 format, opens in KiCad 9 and 10), `fabrication/`, `docs/` |

## Pin map

| Signal | ESP32-S3 GPIO (module pin) | Note |
|---|---|---|
| I2C SDA / SCL | GPIO8 (12) / GPIO9 (17) | Same as `esp32s3_capture.ino` and `esp32s3_inference.ino`; 4.7 kΩ pull-ups |
| MPU-6050 INT | GPIO7 (7) | Wired but unused: the current firmware polls at 100 Hz |
| USB D- / D+ | GPIO19 (13) / GPIO20 (14) | Native USB (CDC + JTAG), no USB-serial bridge |
| VBAT / 2 | GPIO1 (39), ADC1_CH0 | 100 kΩ / 100 kΩ divider, 100 nF |
| Charge status | GPIO2 (38) | MCP73831 STAT, low while charging, 100 kΩ pull-up |
| User LED | GPIO4 (4) | Active high, 1 kΩ |
| User button | GPIO10 (18) | Active low, 10 kΩ pull-up |
| BOOT / RESET | GPIO0 (27) / EN (3) | EN has 10 kΩ + 1 µF |

GPIO35-37 are taken by the octal PSRAM. The strapping pins GPIO3, GPIO45 and GPIO46 are left
unconnected. MPU-6050 AD0 is tied to GND, so the address is 0x68 as in the firmware.

## How it was verified

All with KiCad 9.0.8 (KiCad 10 could not be installed in the environment the design was made in).

| Check | Result |
|---|---|
| ERC (`kicad-cli sch erc --severity-all`) | 0 errors, 0 real warnings. The 99 warnings left only say the symbol library table is not configured on that machine |
| DRC with schematic parity (`kicad-cli pcb drc --schematic-parity`) | 0 errors, 0 unconnected items, 0 parity issues. 35 `lib_footprint_mismatch` warnings: the footprints were taken from the KiCad 7.0.11 libraries |
| Netlist | The schematic netlist was compared net by net with the intended design (65 nets, 0 differences) |
| kicad-verify 0.8.0, `verify hardware --gate fab` | **PASS**: 47 requirements applicable, 37 VERIFIED, 0 FAILED, 0 NOT_VERIFIABLE, 10 NOT_RUN (the independent review and the human sign-offs, which belong to the `release` gate) |

The `hw-verify` workflow runs the same gate with the official `kicad/kicad:10.0` image on every push.

The PASS above depends on these entries in `verification/pcb/`, which need your review:

- **Six proposed waivers** (`waivers.yaml`), all false positives of kicad-verify 0.8.0 that I checked
  against KiCad's own DRC:
  - PCB-DRILL-001 on the USB-C shell slots: 0.8.0 compares the slot's long side with the pad's short
    side. Already fixed on kicad-verify `main` (CHANGELOG, Unreleased).
  - PCB-SILK-001 on U1 (five keys): U1 is rotated -90°, and 0.8.0 adds the footprint angle to the pad
    angle, which KiCad already stores as absolute. KiCad DRC sees no silk on those pads. **This one
    looks like a new kicad-verify bug** (`checks/board.py`, `board_angle = rot + pad angle`); it is
    not in the changelog.
- **Two disabled requirements** (`requirements.yaml`): ISO-SEP-001 (no hazardous voltage) and
  PCB-HOLE-001 / PCB-KEEPOUT-001 (this revision has no mounting holes).
- **Two footprints approved** (`approved_footprints.txt`) after comparing them with their datasheets:
  ESP32-S3-WROOM-1 (Espressif datasheet Fig. 11-1) and the InvenSense QFN-24 4×4 (MPU-6050 PS rev
  3.4, section 11).

kicad-happy warnings left as they are: no fiducials, no test points, no thermal vias under the module
ground pad, VBAT_SENSE has no declared source.

## Fabrication outputs (`fabrication/`)

- `gerber/` and `gesture-board_gerbers.zip`: copper, mask, paste, silkscreen and outline (Gerber X2),
  PTH and NPTH Excellon drill files, absolute origin.
- `gesture-board_bom_jlcpcb.csv`: JLCPCB format with LCSC codes; every code was looked up on
  LCSC/JLCPCB on 2026-12-20/21.
- `gesture-board_cpl_jlcpcb.csv`: JLCPCB format, footprint origins, absolute coordinates.
  **Rotations are KiCad's and have not been checked in JLCPCB's viewer** (HUM-CPL-001).
- `docs/schematic.pdf`, `docs/assembly-top.pdf` (reference designators on the fab layer: most of
  them do not fit on the silkscreen), `docs/pcb-front.png`, `docs/pcb-back.png`.

## Estimated cost (5 assembled boards, JLCPCB, USD)

Estimate only, nothing was quoted or ordered. Part prices are LCSC's "from" prices seen on
2026-12-20 (the lowest tier), so small quantities will cost somewhat more.

| Item | Estimate |
|---|---|
| PCB, 2 layers, 34 × 54 mm, 5 pcs | 2-5 |
| Assembly setup + stencil + placement | ~12 |
| Extended-part loading fees (5-8 extended parts at ~3 each; the module, MPU-6050, MCP73831, USB-C and JST are confirmed extended) | ~15-24 |
| Parts, per board: MPU-6050 ~18-20, ESP32-S3-WROOM-1-N8R8 ~3.5-4.6, MCP73831 ~0.5, rest ~1.5 | ~24-27 |
| Parts × 5 | ~120-135 |
| **Total, without shipping and taxes** | **~150-175 (~30-35 per board)** |

The MPU-6050 is more than half of the parts cost: LCSC lists it from 17.35 USD (2,571 in stock),
because TDK no longer recommends it for new designs. An ICM-42688-P or BMI270 would cost a few
dollars, but the model would have to be retrained on newly captured data.

## What I could not check, and what to review by hand

1. **Routing quality.** Freerouting 2.1.0 routed everything except the USB pair and the IMU AD0
   pin, which were routed by script. It is electrically complete (DRC clean), not tidy: several
   tracks run on F.Cu under the ESP32 module body (covered by mask, away from the antenna), and there
   are long detours. Worth a manual pass in KiCad before ordering.
2. **Antenna.** The module's antenna end is at the top edge, and the band below it (6 mm, full board
   width) has no copper on either layer. Confirm against the ESP32-S3 hardware design guidelines and
   your enclosure: a hand or a metal case near the antenna will detune it.
3. **Ground plane.** GND pours on both layers with 50 stitching vias. The B.Cu pour is cut by a few
   signal tracks near the IMU and the charger; check the return path under the USB pair.
4. **Decoupling.** C5 (10 µF) and C6 (100 nF) sit next to module pin 2 (3V3), C11/C12 next to the
   MPU-6050 supply pins, C9/C10 on REGOUT/CPOUT per the datasheet. The module's ground pad has no
   thermal vias: I removed the library's 0.2 mm via holes because JLCPCB's standard process drills
   0.3 mm minimum.
5. **Charge current path.** VBUS → MCP73831 → VBAT → J2 uses 0.4 mm tracks (good for ~1 A; the
   charge current is 213 mA). R4 = 4.7 kΩ assumes a cell of at least ~220 mAh: use 10 kΩ (100 mA) for
   smaller cells.
6. **IMU orientation, critical for the model.** The model only works with the sensor mounted as it
   was during capture. The X/Y arrows on the silkscreen follow the MPU-6050 datasheet's top view with
   pin 1 top left (+X right, +Y towards the antenna); **I could not read that figure, so confirm it**,
   and mount the board in the same orientation as the GY-521 module was on the devkit, or recapture.
7. **USB D+ join.** The two D+ pads of the USB-C receptacle are joined by a short track that runs
   under the receptacle body (behind the pad row), so neither line needs a via. It is covered by mask;
   check that you are happy with it. Routed lengths: D+ 37.2 mm, D- 36.7 mm, no vias.
8. **Battery.** JST PH pin 1 is +. LiPo leads come with both polarities: check before plugging in.
   There is no power switch, no fuse or PTC on VBUS and no battery protection on the board (use a cell
   with its own protection PCB). The VBAT divider draws ~21 µA all the time.
9. **LDO dropout.** AP2112K drops up to ~250 mV at 600 mA, so below ~3.6 V on the battery the 3.3 V
   rail can sag during Wi-Fi bursts. With BLE only (the roadmap's next step) this is less of an issue.
10. **Mechanics.** No mounting holes and no enclosure yet; the guide's 30 × 40 mm target became
    34 × 54 mm because of the WROOM module (18 × 25.5 mm) and its antenna keep-out.
11. **CPL rotations and footprint polarity** (HUM-CPL-001, HUM-POL-001): check them in JLCPCB's
    preview before ordering.

## How it was made

The schematic and the placement were generated by script from the KiCad 7.0.11 libraries,
the board was routed with Freerouting 2.1.0, and the result was converted to the KiCad 9 file format.
From now on the KiCad files are the source: edit them in KiCad.
