# Camera-only block perception

Use `.venv-lr061` from `robot_ws`. No robot connection or motor commands are used.

1. Capture: `.venv-lr061\Scripts\python.exe scripts\diagnostics\check_d415_depth.py`
2. Detect: `.venv-lr061\Scripts\python.exe scripts\diagnostics\detect_cube.py data\captures\<capture-folder>`

Capture may require direct device access. Each timestamped folder contains color, aligned metric depth, camera intrinsics and a report. Detection adds `cube_detection.jpg` and `cube_detection.json`.

The yellow rectangle is the initial fixed-camera workspace. Table fitting uses depth there. Foreground candidates are filtered by height and visible footprint. The green rectangle covers the observed depth component, not necessarily the entire object's color silhouette. Camera movement or objects outside this region require reviewing the workspace.

Coordinates are in the color camera frame (right, down, forward), not the robot frame. `partial_depth` means the detected surface is incomplete: position may be biased and visible dimensions are not physical object dimensions. Even normal candidates are geometric hypotheses, not confirmed semantic cube identities. Multiple candidates are marked ambiguous; no candidates means not detected. No output should trigger motion.

Validation: two saved scenes yielded one block candidate with height approximately 30 mm. Fresh capture `d415_20261128T001035Z` yielded a partial top-surface candidate at height 30.9 mm, with only a narrow strip of usable top depth. Width/depth estimates are withheld as reliable measurements. Camera-to-robot calibration and robot joint-map verification remain incomplete.

Next validation: place the block farther from the lower image edge, keep the camera fixed, compare detections across several positions, and capture an empty workspace to assess false positives. Do not infer millimetric absolute accuracy from small plane-fit residuals.

Additional validation: capture d415_20261128T002629Z detected one block (2742 depth points, height 30.0 mm). User then removed the block without moving the camera: d415_20261128T003624Z returned not_detected and zero candidates. This is one positive/negative pair, not broad false-positive validation.

Marker: D415 detected DICT_4X4_50 ID 7 in capture d415_20261128T003706Z. User measured the printed black square as 36 x 36 mm; both active configurations now use 0.036 m. Print templates still specify nominal 40 mm. Existing calib_poses.json was generated for the old size and must be regenerated before collection. Marker is reported firmly attached; planarity still needs confirmation.
