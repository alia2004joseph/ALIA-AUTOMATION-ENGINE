# ALIA Automation Engine Agent Instructions

## Current Product Goal

For `sw_part_builder`, the active goal is a dedicated sketches-only analysis page after PDF/OCR analysis. Reconstruct the model-detected 2D views as clean sketch geometry, preserve their source-relative positions, and include circles and internal linework. Exclude isometric views, including detector predictions that overlap a separately classified isometric region.

Keep OCR dimension values separate from sketch geometry. Dimension and center lines must not be treated as part features. OCR boxes currently suppress recognized annotation regions, but unrecognized dimension-line suppression is not fully reliable.

Do not expand this task into 3D construction or DXF output. Pixel-to-millimeter calibration and dimension association are not complete. Do not claim sketches are dimensionally calibrated until that work is implemented and validated.

## Architecture

- `sw_part_builder/partbuilder/core/` contains UI-neutral drawing and geometry logic.
- `sw_part_builder/partbuilder/services/` orchestrates analysis workflows outside the UI.
- `sw_part_builder/partbuilder/ui/app.py` is the current CustomTkinter adapter. CustomTkinter is temporary; the planned PySide6 migration is later. Do not start that migration prematurely.
- The trained view detector identifies view classes. The raster analyzer provides an additional isometric check because the detector can label isometric views as `detail`.
- Keep reconstructed view geometry and its source-pixel coordinates in structured report data as well as the rendered sketch sheet.

## Development and Tests

Run commands from `sw_part_builder/` using the workspace virtual environment at `../.venv/Scripts/python.exe`.

Focused redraw and drawing tests:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_view_detector.py tests/test_automatic_2d_redraw.py tests/test_drawing_analysis_service.py tests/test_drawing_interpreter.py tests/test_sketch_reconstructor.py -q
```

Do not stage generated datasets, CVAT exports, model checkpoints, or other unrelated untracked files unless explicitly requested. Preserve existing user changes and inspect `git status` before staging or committing.