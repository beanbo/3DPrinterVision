# 3DPrinterVision

Local computer vision for a 3D printer camera. The first adapter supports the Elegoo Centauri Carbon 2 and CC2 Control. The project captures evidence for review and has no printer control path.

## Detectors

| Detector | Evidence | When it abstains |
| --- | --- | --- |
| Bed occupancy | A connected region differs from verified empty-bed references | Calibration is missing, the view changes, or the bed is too dark |
| Spaghetti | A dense local cluster of thin, irregular ridges in different directions | The printer is idle, telemetry is stale, or the working area is poorly visible |
| Detachment | A foreground region disappears or moves between comparable frames of the same print | View, bed height, lighting, or toolhead position changes too much |

All detectors run on CPU with NumPy and Pillow. A `candidate` is a frame to review. `clear` means that detector found no matching pattern in the available evidence. `unavailable` records why it could not make a comparison. Scores are heuristic and have no probability interpretation.

The current one-minute interval provides a low-load record. Short failures can happen between samples, and normal motion may make successive frames unsuitable for comparison. Confirmed examples and false alarms should be reviewed by print, since adjacent frames share the same conditions. The first spaghetti prototype has been exercised on a historical failure clip and normal frames. The detachment prototype has synthetic motion checks and still needs labeled physical examples.

## Run locally

Python 3.11 or newer is required. From the project directory:

```powershell
python -m pip install -e .
python -m unittest discover -s tests
```

Capture one JPEG per minute for 24 hours, then exit. Supply the printer's LAN address as `--host`. The adapter takes the first JPEG from the camera on port 8080, closes the connection, and reads cached status on port 8081. Run one collector per printer.

```powershell
python -m printervision collect runs/trial --host PRINTER_ADDRESS --calibration local/calibration
```

Analyze an existing capture without contacting the printer. `watch` also processes newly appended rows until the source finishes. Use `replay` for a finished recording or an offline comparison after changing a detector.

```powershell
python -m printervision watch PATH_TO_CAPTURE runs/shadow --calibration local/calibration
python -m printervision replay PATH_TO_CAPTURE runs/replay --calibration local/calibration
```

Each run gets its own directory. `results.jsonl` stores frame paths, printer context, decisions, and timing. `status.json` summarizes counts and the latest sample. A capture run stores JPEGs under `frames/`. An analysis of an existing capture uses its original frame paths, resolved against the source directory reported in the status file.

## Empty-bed references

Create `local/calibration/refs.json` and place the corresponding images in that directory. Each reference names an image and lists the visible bed polygon in that image's pixel coordinates.

```json
[
  {"file":"empty-bed.png","polygon":[[36,209],[178,166],[582,183],[326,311],[57,312]]}
]
```

Use a visually verified empty plate for each relevant camera, sheet, and bed position. The lowered parking position after a print can need its own reference. Keep the camera and lighting arrangement consistent with your captures. With no calibration, the other two detectors can still run.

## Review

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
