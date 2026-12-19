<p align="center"><img src="docs/logo.svg" width="120" alt="HarvestHawk logo"></p>

# HarvestHawk

A browser-based simulator for cereal plot trials, built to produce labelled drone imagery for training ear (spike) detectors. The detectors can then feed yield prediction.

It simulates wheat, barley, rye and triticale plot by plant, using a daily process model. Phenology, water, nitrogen, disease, weeds, lodging and heat stress drive how every plant looks in 3D. A simulated drone flies survey missions over the trial and exports RGB images with pixel-exact ear masks, plus per-plot ground truth.

![Trial overview](docs/overview.jpg)

## Auto-segment your crop photos (no manual annotation)

1. **Simulator → Match my real images:** add the drone photos you want segmented and pick the crop. If they have no altitude in their metadata, enter the camera and flight altitude (or mm/px). *Altitude measured from* can be ground, top of the crop, or Auto (checked against the photos).
2. Click **Auto-segment my images**. It runs these steps:
   - starts your Colab GPU if the helper is installed
   - matches the simulation to the photos
   - generates matched training images with exact ear masks
   - picks the model and every training setting from the data and the GPU
   - trains, then segments your photos
3. **Train & segment → Download masks (.zip)**.

What Auto-segment chooses:

| Setting | Choice |
|---|---|
| Model | YOLO26-L on GPUs with ≥ 20 GB, YOLO26-M on a T4, Lite U-Net in the browser without a GPU |
| Batch | from GPU memory (8–32); halves itself on out-of-memory |
| Epochs | 40 / 30 / 20 by dataset size (≤ 1 500 / ≤ 3 000 / more), with early stopping |
| Training images | 1 500 per flight altitude (2 000–4 000) with a GPU, 600 without |
| Working scale | median ear ≈ 32 px for YOLO, ≈ 10 px for the U-Net, after resampling everything to one ear-plane resolution |
| Augmentation | 50 %; scale jitter ±20 % (±35 % when the resolution was estimated from the images) |
| Validation | 10 % (15 % under 1 000 images) |
| Ground resolution when segmenting | always automatic, with the same altitude reading as matching |

Every manual control is still there: *Analyse & match only*, *Generate training data only*, the advanced sections in Train & segment, and *Manual simulator (expert)*.

## Features

- **Plot trial.** 1–48 plots (default 4 × 5 at 3 × 1.5 m). The trial can be:
  - a randomised *diverse* design: 6 crops × nitrogen, fungicide, seed rate, sowing date, variety, PGR, herbicide and irrigation
  - an N × fungicide factorial for a single crop
- **Plant-level growth.** Each plot runs its own season simulation under shared, calendar-matched weather. Each plant gets its own vigour, emergence and tillering.
  - Development is thermal-time BBCH with vernalisation and photoperiod.
  - Water balance follows FAO-56 (single Kc).
  - Nitrogen nutrition is tracked as an N index.
  - Also modelled:
    - foliar disease, Fusarium head blight and BYDV
    - weeds, including blackgrass as hard negatives
    - lodging after storms
    - heat and frost at sensitive stages
  - Yield is built from ears/m² × grains per ear × thousand-grain weight.
- **Crop morphology.** Each crop has its own spike geometry:
  - wheat: awnless
  - 2-row and 6-row barley: long awns, nodding at ripeness
  - rye: long, thin spike
  - triticale: broad, awned spike

  Leaves die back from the tip, and lesions, bleached spikelets and lodged patches are drawn. Everything sways in a wind field.
- **Drone.** The drone has a landing pad and manual flight (WASD / R F / Q E). It holds height above the canopy automatically.
  - Lawnmower survey missions take altitude, speed, front/side overlap, FOV and gimbal settings.
  - Fast capture mode skips the flight animation.
  - A season campaign flies a survey every N days.
- **Match to your real images.** Upload the drone images you will test on and pick their crop. HarvestHawk then:
  - renders that crop through the season and estimates the growth stage (BBCH) of each photo, using robust cues (visible ears, yellowing, bare soil) and nearest-match image statistics
  - matches lighting (sunny or overcast), exposure, and canopy, ear and soil colour balance
  - finds the ground resolution of every photo: from its metadata (DJI RelativeAltitude + calibrated or 35 mm-equivalent focal length), else from the camera and altitude or mm/px you enter (you are asked when a photo has no altitude), else estimated from the image content against renders of the matched crop at 0.25–8 mm/px (canopy texture spectrum + ear-ridge scale; about ±25 %)
  - optionally runs **your own head-segmentation model** (YOLO-seg as ONNX, in the browser; `tools/export_head_model.py` or exported by the Colab server from Google Drive) on the photos, measures head length, width, shape, colour, texture and density at the ear plane, adjusts the simulated heads until the simulator's own masks measure the same, paints them with a texture atlas of your real heads, and reports how many simulated heads your model finds
  - a head model can be **published with the site** (`tools/publish_head_model.py`): visitors' browsers load it in the background and use it for matching, and to label their real photos for in-browser training; on a GPU, YOLO training starts from it
  - groups your photos by flight altitude and flies one simulated survey per altitude: real sensor frame and FOV, real altitude (1.5–15 m in the simulator, else the same resolution at the ears), random native-resolution windows of the frame, and the blur, noise and JPEG quality measured on that group's photos; Train & segment resamples every image (simulated and real) to one common resolution at the ears (`gsd_canopy_mm`), so models trained on mixed altitudes see ears at one size
  - rebuilds the trial as all-matched-crop plots with varied treatments and sowing dates, then sets a survey campaign over the estimated stage window

  A side-by-side image and a statistics table show how close the match is.
- **Train & segment tab (in the browser, no install).** Trains a CPU-friendly instance-segmentation model on the captured data or a dataset .zip. The model is a small U-Net (about 30–500 k parameters, under 2 MB) built with TensorFlow.js on WebGPU, WebGL or CPU (auto-selected; a warning shows on CPU). Training runs in a background Web Worker, so the page stays responsive. The working scale is picked so ears are about 10 px, crops get scale jitter and blur. Testing reuses the model's own scale and thresholds; the ground resolution of each real photo comes from its DJI metadata, else the value decided when matching, else the training flight plan.
- **Remote GPU (Google Colab).** Full guide for using your own Colab account: Docs tab → "Set up your own Colab GPU" (also linked from the Remote GPU panel). From the site: install the helper once (`uv tool install google-colab-cli`, `colab sessions`, then `python3 tools/hh_gpu.py install --site <your HarvestHawk URL>`), then use **Start Colab GPU → Train on remote GPU → Release GPU** in Train & segment. From a terminal with Google's Colab CLI (`uv tool install google-colab-cli`): `python3 tools/hh_gpu.py up --site <your HarvestHawk URL>` provisions a Colab GPU, starts the server and opens HarvestHawk already connected; `hh_gpu.py down` releases it. Alternatively, open `tools/colab_gpu.ipynb` in Colab on a GPU runtime, Run all, and open the link it prints. Nothing to type: each runtime gets a random access key that reaches the site automatically (the public tunnel still requires it). The app uploads the dataset, trains on the GPU (`tools/gpu_server.py`) and loads the model when done.
- **YOLO26-seg (state of the art).** Choose *Model → YOLO26* (or *HarvestHawk (fine-tune)* to start from the published head model) in Train & segment to train Ultralytics YOLO26-seg (Nano/Small/Medium/Large/Extra large) on the remote GPU (`tools/train_yolo.py`). Ultralytics is AGPL-3.0.
- **Robust GPU sessions.** Connect, disconnect, reload, stop or restart training at any time. The GPU server keeps the 3 best runs per model kind (a stopped run keeps its best epoch); finished runs are also copied into the browser (OPFS, with ONNX for YOLO), so testing still works with no GPU. Test always uses a trained model: the running training's best-so-far if it beats every kept run, else the best kept run, else the model kept in this browser — never the untrained pretrained model.
- **Status light.** The dot next to the title turns from red to green once the scene and background models have loaded.
- **Same settings for training and testing.** The model file carries its scale, ear size and thresholds; testing applies them automatically. The ground resolution of the real photos is automatic too: DJI metadata, else the value decided when matching (same above-ground / above-crop reading), else the training flight plan.
- **Python trainer (`tools/train_torch.py`).** Trains the identical network with PyTorch on a GPU in minutes (NVIDIA via CUDA, or the Apple-silicon GPU via MPS on a Mac, picked automatically): `pip install torch pillow numpy scipy onnx` then `python tools/train_torch.py harvesthawk_dataset.zip --epochs 30`. It writes `harvesthawk_model_torch.zip` (load it in Train & segment → Load model) and `ear_unet.onnx` for onnxruntime deployment.
  - It predicts two maps, ear foreground and ear boundary. Instances are decoded bottom-up: (ear − boundary) cores, then connected components grown back over the ear map.
  - Training uses augmentation, ear-centred crops, a cosine learning-rate schedule and best-checkpoint selection.
  - A live chart shows loss plus validation pixel IoU, instance F1 (IoU ≥ 0.5), panoptic quality and count MAE.
  - **Test on real images**, optionally with ground-truth masks (palette semantic or instance). It reports pixel IoU, Dice, precision, recall, F1, PQ, and count MAE, RMSE and R², with overlays per image.
  - Test images are rescaled to the training ground resolution.
  - Downloadable outputs:
    - predictions in your mask format, plus a CSV
    - the model (TF.js), with a guide to convert it to Keras/ONNX for onnxruntime on CPU
  - Saved models can be loaded again, and a CPU benchmark is included.
- **Docs tab.** Searchable documentation of every option, the crop model (with parameter and phenology tables generated from the code), dataset format, metrics and limits.
- **Dataset export (.zip)**, per image:
  - `images/`: RGB PNG, optionally tiled into 640 or 512 px patches (`_patch_r_c`)
  - Ear masks are annotator-style: the smooth outline of each ear (a hull around its spikelets), rendered at 2× supersampling with per-pixel majority vote so edges line up with the anti-aliased RGB. Occluded parts are not labelled, except gaps under thin occluders (culms, awns, leaf edges; ≤ 6 mm by default), which are closed within the ear's own outline; specks under 4 px are dropped.
  - `masks/`: semantic RGB masks. Wheat `#F7C703`, barley `#EC7172`, rye `#E043D9`, triticale `#08EF3B`.
  - `instances/`: 24-bit instance IDs, where `plot = (id >> 18) - 1`
  - `meta/`: drone pose, camera intrinsics, ground sampling distance and weather
  - `annotations_coco.json`: COCO boxes and uncompressed RLE, each tagged with its plot
  - `plots.csv`: per-plot ground truth per survey date (BBCH, ears/m², height, stresses, projected and final yield)
  - `images.csv` (flight log), `trial_design.json`, `label_classes.json`
- **Performance.**
  - Full detail is used only for plots that are close to and visible from the camera. Further plots get a lighter, still fully geometric version (no image-based stand-ins in normal use).
  - Shadows update on demand and plot meshes are frustum-culled.
  - Renders at native display resolution (up to 2×); optional adaptive resolution never drops below 80 %.
  - Plots shown in a captured image are always rendered at full detail.

![Drone patches](docs/drone_patches.jpg)

## Run locally

The app is one static HTML file. three.js r160, JSZip and TensorFlow.js 4.22 (loaded when the Train & segment tab opens) come from a CDN.

```bash
python3 build.py                 # src/*.js + src/index.template.html -> dist/index.html
python3 -m http.server -d dist 8080
# open http://localhost:8080
```

## Deploy (Cloudflare)

`wrangler.jsonc` deploys `dist/` as static assets on a Cloudflare Worker named `harvesthawk`.

- **Workers Builds (Git-connected).** Leave the build command empty and set the deploy command to `npx wrangler deploy`. Every push to `main` then redeploys.
- **Manual deploy.** Run `npx wrangler deploy` from the repo root.
- **Cloudflare Pages (alternative).** No framework preset, no build command, output directory `dist`.

`dist/_headers` marks `index.html` as `no-cache`, so new versions show up without a hard refresh.

## Project layout

```
src/sim.js               crop process model (pure JS, also runs in Node)
src/app.js               renderer, trial, drone, mission planner, dataset export, image matching (ES module)
src/train.js             Train & segment UI, data loading, test metrics (ES module)
src/worker.js            training worker: TF.js model, training loop, inference, export
src/seg_common.js        decoding + metrics shared by page and worker
src/docs.js              documentation tab
src/index.template.html  UI shell and styles
build.py                 inlines src into dist/index.html
dist/index.html          deployable build
```

`src/sim.js` runs headless for quick checks:

```bash
node -e "const S=require('./src/sim.js'); const W=S.seasonWeather({}); const r=S.simulate({crop:'winter_wheat'},W); console.log(r.days.at(-1).yield)"
```

## Notes and limits

- Model parameters come from the literature and are calibrated to Danish and southern Swedish conditions. They are not fitted to a particular trial, so recalibrate stage dates and yields against local data before quantitative use.
- The masks are exact, but the plant appearance is stylised. To close the sim-to-real gap, mix in real annotated drone imagery when training, or use domain randomisation and adaptation.
- Coordinates are in metres: x east, y up, z south, with the field centred at the origin.
