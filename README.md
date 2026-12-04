# 3DPrinterVision

Local computer vision for a 3D printer camera. The first adapter supports the Elegoo Centauri Carbon 2 and CC2 Control. The project captures evidence for review and has no printer control path.

## Quick Start

1. Install from source with Python 3.11 or later.

   ```sh
   git clone https://github.com/beanbo/3DPrinterVision.git
   cd 3DPrinterVision
   python -m pip install .
   ```

2. With the chamber light on and the plate physically verified empty, capture a reference frame. Replace `CC2_IP` with the LAN address of the printer running CC2 Control.

   ```sh
   python -m printervision collect runs/empty-reference --host CC2_IP --hours 0.02
   ```

   Use one of the JPEGs from `runs/empty-reference/frames/` to create your profile. [Empty-bed references](#empty-bed-references)

3. Run a three-minute check with the calibrated camera.

   ```sh
   python -m printervision collect runs/first-check --host CC2_IP --hours 0.05 --calibration local/calibration
   ```

   Read `detectors.occupancy.status` in `runs/first-check/results.jsonl`. A `candidate` flags visible material. A `clear` decision requires two consecutive full views in the surveyed illuminated idle pose. An `unavailable` decision means the detector needs more evidence.

## Real CC2 camera frames

| Occupied (`candidate`) | Clear (`clear`) |
| --- | --- |
| ![Finished parts and loose filament on the CC2 build plate](docs/images/cc2-occupied.jpg) | ![Empty CC2 build plate in the full inspection pose](docs/images/cc2-clear.jpg) |

These are original frames from the built-in camera before and after the parts were removed from the same print. The bed was moved to the surveyed inspection pose after removal. The image on the right is the second full illuminated view that confirmed clearance.

## Detectors

| Detector | Evidence | When it abstains |
| --- | --- | --- |
| Bed occupancy | Visible material differs from an empty reference registered against the plate perimeter | Poor light, an unverified section of the bed, or an unconfirmed empty view |
| Spaghetti | A local cluster of irregular ridges persists in the same area in two successive frames | An isolated pattern, stale telemetry, or poor visibility |
| Detachment | A foreground region disappears or moves between comparable poses in the same print | View, lighting, or carriage motion obscures the apparent displacement |

All detectors run on CPU with NumPy and Pillow. A `candidate` is a frame to review. For occupancy, `clear` requires two fresh, consecutive illuminated idle views of the entire printable area in the same pose. For the other detectors it means the observed frames showed no matching failure pattern. `unavailable` records the reason for an inconclusive decision. Scores are heuristic.

With a configured empty-bed calibration, both temporal detectors use the plate outline registered in the current frame. The spaghetti detector looks for irregular strands with exposed plate visible between them. The displacement check compares overlapping views of the earlier material and can identify the bare plate where a part previously stood. Each detector abstains if the relevant area cannot be compared.

The displacement check can also follow a coloured piece that slides across its previous footprint or turns in place. It matches both changing edges and checks the bare plate around them. A moving carriage can still allow a comparison when the earlier footprints stay visible at the same plate positions. A covered piece or a local disagreement with the plate alignment can make the result inconclusive.

The current one-minute interval provides a low-load record. Short failures can happen between samples, and normal motion may make successive frames unsuitable for comparison. Confirmed examples and false alarms should be reviewed by print, since adjacent frames share the same conditions. Spaghetti has been observed in a historical failure clip. The displacement comparison has also been checked on filmed post-print removals. Measuring its sensitivity to spontaneous detachment requires labeled failures during printing.

During an illuminated print, occupancy can localize a narrow coloured extrusion or a matte face next to a reflective edge. It compares the feature to the measured empty sheet, including known decorative patterns. When the carriage shades a dark part, two distinct contour patches visible in both images can confirm its location using one of the preceding two continuous samples of the same job. If the plate outline is hidden, the camera can still identify a sufficiently bright or coloured part against calibrated chamber landmarks.

On a partial view, the camera can refine the position of a measured sheet using its visible texture in two dimensions. Separate patches verify the fit. This lets it recognize a narrow pale extrusion and distinguish suspected material from a known marking or the observed front seam. The evidence records the camera coordinates and fit error. The surveyed two-frame inspection determines when the full printable surface is clear.

A part cut off by the frame can still be located when two visible sides contrast with nearby bare plate and the same patch differs from the aligned empty exposure. A shadow that preserves the sheet grain is discounted in this check. For a broad matte part that hides most of the sheet, the detector follows both boundaries through several rows and compares the loss of grain with empty calibration images. These observations can report visible material on a partial view.

Small deposits can also be measured beside a plate legend. With two native empty exposures of the surveyed sheet, the detector aligns visible grain, checks bare patches on three sides and measures the colour and brightness change at the same sensor pixels. This can locate the first priming line while the carriage is moving. Successive verified deposits can be compared at the same sheet coordinates. A heavily shadowed patch with clipped blacks remains inconclusive.

A partial view can distinguish changes in illumination by matching the grain or printed pattern on separate bare visits. The detector predicts sensor pixels from their neighbours under a brightness or colour change and checks them against the same physical location on the sheet. It keeps other visible material when a shadow explains just one of several regions.

The optional `appearance-views.json` in the calibration directory contains a list of camera profiles. Each entry names a primary `file`, a `polygon` in its native 640 × 360 coordinates and one or more distinct bare photographs in `empty_visits` at the same bed position. The program checks registration before using the samples. An optional `material_polygon` identifies the observed coating on which small deposits can also be measured, including exposed margins beside the registration area. These partial profiles carry no clearance authority.

## Run locally

Capture one JPEG per minute for 24 hours, then exit. Supply the printer's LAN address as `--host`. The adapter takes the first JPEG from the camera on port 8080, closes the connection, and reads cached status on port 8081. Run one collector per printer.

```powershell
python -m printervision collect runs/trial --host PRINTER_ADDRESS --calibration local/calibration
```

Analyze an existing capture without contacting the printer. `watch` also processes newly appended rows until the source finishes. Use `replay` for a finished recording or an offline comparison after changing a detector.

```powershell
python -m printervision watch PATH_TO_CAPTURE runs/shadow --calibration local/calibration
python -m printervision replay PATH_TO_CAPTURE runs/replay --calibration local/calibration
```

For detachment, `--detachment-lookback-seconds 180` allows a closer toolhead pose from the last four continuous samples of the same print. The default uses the configured maximum gap (100 seconds). A missing frame, a long gap, or a job change resets the history. The evidence records the selected sample number.

Each run gets its own directory. `results.jsonl` stores frame paths, printer context, decisions, and timing. `status.json` summarizes counts and the latest sample. A capture run stores JPEGs under `frames/`. An analysis of an existing capture uses its original frame paths, resolved against the source directory reported in the status file.

## Empty-bed references

Create `local/calibration/refs.json` and place the corresponding images in that directory. Each reference names an image and lists the visible bed polygon in that image's pixel coordinates.

```json
[
  {"file":"empty-bed.png","polygon":[[36,209],[178,166],[582,183],[326,311],[57,312]],"z_range":[0,45],"full_bed":false}
]
```

Use a visually verified empty reference for each relevant sheet and pose, including the lowered parking position. The polygon follows the visible printable surface in reference-image pixels. Optional `z_range` gives the expected Z interval in millimetres. Telemetry and optical alignment can differ while the bed moves. A strong visual match can still locate visible material during that transition.

A journal photo can lack synchronized height data. The detector compares fixed chamber landmarks and lower side panels across empty camera views. It can localize a tall part even when the plate outline is hidden. In a comparable view it also checks narrow ridges against the original empty camera image to identify a filament strand. This material check also runs during illuminated idle observations. Clearance requires the surveyed full-view sequence below.

When part of the chamber is obscured, the visible side panels provide the pose estimate. A part beside an obstruction needs a distinct visible patch and nearby bare plate. When the gantry appearance changes, fixed back-wall and side-panel features can still identify the camera. Consecutive illuminated idle views of the same job and pose can support a coloured strand after an exposure change if matching material was visible at its location in the preceding view.

An optional `photo-surfaces.json` in the calibration directory uses the same `file` and `polygon` fields as `refs.json`. Use original camera frames showing the visible bare surface of each installed sheet. These appearance samples help distinguish patterned coatings and plate markings from printed parts. On a journal photo the spaghetti detector uses the measured material mask when a plate outline is available.

Set `full_bed` to `true` only for an unobstructed pose whose polygon covers the entire printable footprint, including its corners, inside the frame. Partial and legacy references (the default) can identify a part anywhere they see it. An apparently empty partial view produces `unavailable`. The logged `polygon` and `regions` are in input-image pixels. They show the projected surface and the evidence for the decision.

An `inspection_pose` entry such as `[52.5, 264, 0.5]` binds that reference to measured X, Y and Z in millimetres. The detector uses it only with fresh telemetry, all axes homed and a position within 0.5 mm of the specified pose. Use the actual camera stream to register the printable footprint. An external survey photograph may help locate a flange or fiducial; the saved detector reference is a frame from the printer camera.

For textured plates, a surveyed full view can also list `empty_chroma_samples` from separate, visually verified empty visits to that pose. These original camera frames describe the colour variation of the coating at each pixel. A sample with incompatible geometry or luminance is rejected. The detector still checks luminance changes, local obstructions and connected foreground against the primary reference, and requires two fresh observations.

Before a full view can count as empty, the detector also compares the camera detail at its calibrated resolution, up to 640 × 360 pixels. It aligns the plate texture to the verified empty visits with subpixel precision and checks for thin strands, small chips and nearby fragmented changes. A localized change resets the empty pair. The `native_inspection` evidence records the comparison and the affected region when visible.

## Review

To review a completion photo, use the original camera image and the matching bed calibration.

```powershell
python -m printervision review-photo PHOTO.jpg --calibration local/calibration
```

In this mode, the spaghetti detector looks for irregular strands with repeated gaps showing the plate in neighbouring image windows. A candidate includes the evidence rectangle (`region_px`) in the reported `image_size` and is marked `single completion photo`. An inconclusive view is reported when the plate or nearby exposed surface cannot be identified. For batch review, tag each such source row with `"kind":"completion_photo"` before replay. Live monitoring requires two comparable frames of an active print.

Review the original images or neighboring frames and write human labels in a JSON Lines file. Use `present` or `absent` for the named condition. Use `unknown` when the frame is inconclusive.

```jsonl
{"minute":17,"detector":"spaghetti","truth":"absent"}
{"minute":18,"detector":"detachment","truth":"unknown"}
{"minute":19,"detector":"occupancy","truth":"present"}
```

```powershell
python -m printervision evaluate runs/shadow local/labels.jsonl
```

Evaluation separates correct decisions, false positives, false negatives, and abstentions. Review flagged frames alongside ordinary samples and keep whole prints aside for future validation. Captures, labels, and calibration images stay in the ignored `runs/` and `local/` directories.

## Troy integration

A local Troy deployment uses 3DPrinterVision to check the build plate before voice-triggered starts and send Home Assistant phone alerts. Troy requests two fresh, full idle views before dispatch and sends a notification when the live spaghetti detector flags the current job. The follow-up plan records the measured inspection pose and the remaining validation work. [Follow-up plan](NEXT_STEPS.md) · [Russian translation](NEXT_STEPS.ru.md)

## Development

Run the test suite from a source checkout.

```sh
python -m unittest discover -s tests
```

## License

3DPrinterVision is available under the MIT License. [License text](LICENSE)
