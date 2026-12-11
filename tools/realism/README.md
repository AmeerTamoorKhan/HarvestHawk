# Sim-vs-real gap measurement

Renders HarvestHawk samples that match a set of real, box-labelled drone tiles (crop, growth stage, ground
resolution, altitude, tile size, camera quality) and reports how far apart the two are.

    npm i three@0.160.0                      # here, once (the page loads three from a CDN; the harness serves it locally)
    pip install playwright onnx onnxruntime opencv-python scikit-learn scipy
    export HH_REAL=/path/to/halmtdh          # imgs/<set>/*.png|jpg and masks/<set>/*.txt
    python3 mkspec.py run 24                 # one job per set in configs.py
    python3 harness.py sim_run spec_run.json # headless Chrome; ~2–3 s per 640 px sample on CPU
    python3 evaluate.py sim_run              # report + sim_run/report.json
    python3 calib_q.py sim_raw <set>         # fit blur / sharpening / noise / JPEG on renders made with q = {}

`evaluate.py` reports, per set:
- **head-model detection** — the published YOLO11 head model (trained on real heads) run on real and on simulated tiles
  against their labels: precision, recall, F1. Simulated ears that the real-trained model finds as often as real ones
  are, to that model, the same kind of object.
- **Fréchet distance** of the model's pooled backbone/neck features (PCA-32) and a **linear real-vs-sim classifier**
  on them (50 % = indistinguishable; very strict with few images).
- **pixel statistics** in units of the real set's image-to-image spread (σ): colour of ear cores, leaves, soil;
  ear–background contrast; shadow and soil fractions; label box size, aspect and count; sharpness, gradient, noise, spectrum.

Labels: the PLEN `masks/*.txt` files are boxes written as `(x1 + x2/2, y1 + y2/2, x2, y2)` (normalised), not YOLO
`(cx, cy, w, h)`; `decode.py` converts them. Train on them only after converting.
