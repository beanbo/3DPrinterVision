# 3DPrinterVision follow-up checks

[Russian translation](NEXT_STEPS.ru.md)

## Release baseline on December 4, 2026

Version 0.1.0 uses the validated detector from commit `b998ac7`. In the recording of print 500, all 49 frames with visible material reported an occupied bed. The three preparation frames were inconclusive. The near edge of the plate remained outside the frame after the parts were removed at Z=80. After print 499, two consecutive full views of the empty plate in the inspection pose confirmed clearance.

## Priorities for the next iteration

1. **Lighting changes in the full inspection view.** Repeat the six digital pairs that show the same shadow on a bare plate and on a plate with a part. All 12 shadowed empty frames and all 12 shadowed occupied frames currently report an occupied bed. In two digital trials, the overall lighting estimate masked evidence of the added material. Check smaller areas inside the shadow and count false-clear, false-occupied, and inconclusive decisions for each case.
2. **Two or three more routine prints with the built-in camera.** Preserve original frames before, during, and after part removal. With the plate physically verified empty, capture two fresh illuminated views at X=52.5, Y=264, Z=0.5 mm. Check when the first thin extrusion becomes visible. Record the time, pose, light state, and detector result.
3. **Glare and dark parts on different sheets.** On a held-out set of 24 digital lighting changes, false-occupied decisions fell from 16 to 8. Compare the current and revised versions on identical inputs, including parts next to glare. Check that the reported rectangle stays on the material.
4. **Spaghetti and spontaneous detachment.** Collect confirmed incidents with before-and-after frames and a print identifier. Measure detection rate, notification delay, false alerts, and periods when the toolhead obscures a part. The built-in camera photo from print 499 contains confirmed spaghetti. Estimating detachment sensitivity still requires a confirmed recording of a part coming loose during a print.
5. **Next-release verification.** Replay the November and December archives, repeat a live occupied-to-clear cycle, and exercise both Troy start routes. Check that the start stays blocked for a part on the bed, incomplete coverage, stale data, and camera failure. After the camera confirms clearance, verify the existing job, sheet, and material checks.

The original frames, annotations, and comparison report are kept in the local `runs/illumination-20261204/` directory. A phone photograph supported a one-time geometry survey. Live observations use the built-in CC2 camera.
