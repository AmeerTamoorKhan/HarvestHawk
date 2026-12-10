// HarvestHawk — documentation tab. Every control in the app is described here; crop tables are generated from the model.
(() => {
  const S = window.CropSim;
  const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  // [name, range / default, description]
  const SECTIONS = [
    { id: 'start', title: 'Workflow at a glance', text: `
<ol class="flow">
<li><b>Match</b> — in <i>Simulator → Match my real images</i>, upload a few of the drone images you want to test on, pick their crop and their ground resolution, and click <i>Analyse &amp; match</i>. The trial, date window, light, colours and camera are set to resemble your field.</li>
<li><b>Collect</b> — fly a survey (<i>Drone &amp; mission → Fly survey</i>) or a whole campaign over several dates (<i>Fly matched campaign</i>). Every photo is stored with exact ear masks.</li>
<li><b>Train</b> — open <i>Train &amp; test</i>, click <i>Use this session's captures</i> (or load a dataset .zip), then <i>Train</i>. A small CPU-friendly segmentation network learns to find ears; validation scores update after each epoch.</li>
<li><b>Test</b> — upload your real images (and, if you have them, their masks with the same file names). Ears are segmented and counted; with masks you also get accuracy scores.</li>
<li><b>Export</b> — download the model (TensorFlow.js, convertible to ONNX for CPU devices) and the predictions in the same mask format as your labels.</li>
</ol>
<p>Tip: download your dataset .zip regularly — captured images live in browser memory and disappear when the page is closed.</p>` },
    { id: 'match', title: 'Simulator · Match my real images', rows: [
      ['Crop in the images', 'Winter wheat, spring wheat, winter barley (6-row), spring barley (2-row), winter rye, winter triticale', 'Crop model used for the matched trial. All plots become this crop. Choose the closest type; 2-row vs 6-row barley and winter vs spring types differ in ear shape, tillering and timing.'],
      ['Drop images / choose files', 'JPEG or PNG, any size, several at once', 'Real images you will test the model on. Only simple image statistics are computed in the browser; nothing is uploaded anywhere. Remove an image with its × button.'],
      ['Flight altitude / ground resolution', 'automatic · camera & altitude · value · default automatic', 'Ground size of one pixel in your photos — the most important number to get right, because it sets how many pixels an ear covers. Automatic: read per photo from its metadata (DJI XMP RelativeAltitude with CalibratedFocalLength, else the EXIF 35 mm-equivalent focal length, else a known camera model). Photos without altitude are flagged when you upload them so you can enter the camera &amp; altitude or the mm/px instead; if you don’t, the resolution is estimated from the images: the matched crop is rendered at a ladder of resolutions (0.25–8 mm/px) at the estimated growth stage, and your photo is compared at native resolution on two cues — the width of ear-like structures (distance transform) and the shape of the canopy texture’s radial power spectrum. The estimate is at canopy level and converted to ground level at the flight altitude used for the simulated survey (10 m unless known). The result, its source and an uncertainty factor are shown; Train & test uses the same per-image value for photos without metadata.'],
      ['Your head model (YOLO-seg, ONNX)', 'optional · kept in this browser', 'Your own head/ear segmentation model (any Ultralytics YOLO-seg) runs in the browser with ONNX Runtime Web (WebGPU when available, else WebAssembly — then expect a few seconds per tile). Load the .onnx made by tools/export_head_model.py, or click “Get from remote GPU”: the Colab server exports the .pt you set in the notebook (cell 2b, e.g. on Google Drive) or uploaded in Train & test. When matching, up to 16 native-resolution tiles of your photos are segmented; for every head the length (along its long axis), width (area ÷ length), length/width, colour and texture contrast are measured in mm at the ear plane, plus visible heads per m². The same is measured on the simulator’s own ear masks in renders at the same ear-plane resolution, and over three passes the simulator is adjusted to agree: head width and length scale, culm/ear lean (from length/width), seed rate (from visible density) and head colour. The most confident complete heads (up to 128) are straightened along their axis into a texture atlas that paints the simulated heads (as a colour ratio, so ripening still changes the colour). Finally your model is run on the simulation: the share of simulated heads it finds is shown as a realism score.'],
      ['Published head model', 'optional · tools/publish_head_model.py', 'A head model can be published with the site (dist/models/heads.json + parts under 25 MiB). Every visitor’s browser then downloads it in the background after the page has loaded, keeps it, and downloads again only when a new version is published; a model the user loaded themselves is never replaced. Licence and credit from the manifest are shown next to it.'],
      ['Model: HarvestHawk (fine-tune)', 'Train & test → Model', 'Fine-tunes the pretrained head model (YOLO11m-seg, trained on real wheat heads) on your simulated data on the remote GPU. Testing always uses a model you trained (or loaded in step 5) — never the pretrained model as is.'],
      ['Which model Test uses', 'Train & test → step 4', 'With the GPU connected: the best model of the selected kind — the running training’s best-so-far weights if they beat every kept run, else the best kept run (the GPU keeps the 3 best per kind; stopping a run keeps its best epoch). Without the GPU: the last trained model kept in this browser (YOLO runs locally from its ONNX). With nothing trained, Test asks you to train first.'],
      ['Real photos labelled by the head model', 'Train & test → step 1', 'Adds tiles of the photos from Match my real images, labelled by the head model (confidence ≥ 0.5), to the browser training data, resampled to the same ear-plane resolution as the simulated images. Missed heads count as background, so keep the simulated data as the bulk. On a connected GPU, YOLO training starts from the head model by default instead.'],
      ['Flights per altitude (automatic)', 'one simulated survey per real flight altitude', 'Photos are grouped by flight altitude, frame size and ear-plane resolution (within 12–15 %). Each group gets its own simulated flight: the drone camera becomes the real sensor frame (same pixel size and FOV) at the real altitude (the simulator flies 1.5–15 m; outside that range it keeps the same resolution at the ears), and every capture renders random windows of that frame at native resolution, so off-centre views keep the real perspective. Blur, sensor noise and JPEG quality are measured on the group’s photos (blur by fitting the fall-off of the power spectrum against a render at the same resolution, noise with Immerkær’s estimator minus the render’s own, JPEG quality from the quantisation tables) and applied to every simulated photo of that flight. “Fly matched campaign” flies the season campaign once per group; file names carry the altitude (…_a3p0_…) and meta/ records the group and quality. In Train & test all images are resampled to one common resolution at the ears (meta camera.gsd_canopy_mm) and test photos are scaled the same way, so a model trained on mixed altitudes sees ears at one size.'],
      ['Sowing spread between plots', '0–20 days · default ±6', 'Random sowing-date offset per plot in the matched trial. Larger values mix neighbouring growth stages in one survey, which makes the trained model more tolerant of stage differences.'],
      ['Analyse & match', '—', 'Renders the chosen crop on a reference plot at 22 growth stages, compares each of your photos with those renders and estimates its BBCH stage. Clear cues gate the search first: visible bright ear-like spots ⇒ heading or later; strong yellowing ⇒ ripening; lots of bare soil ⇒ early growth. Then sets lighting (sunny or overcast from shadow contrast), exposure, canopy / ear / soil colour balance, ground resolution, patch size (if your images are 512 or 640 px squares), a matched trial design and a campaign window spanning your stages ±4 BBCH.'],
      ['Reset calibration', '—', 'Removes the colour, exposure and lighting corrections (keeps the trial and dates).'],
      ['Comparison image and table', '—', 'Left: your first image. Right: the simulation at the matched stage and ground resolution. The table compares fractions of ear-like bright spots, green cover, yellow/ripe tissue, pale tissue, bare soil and deep shadow. Large gaps mean the domain gap is still big — consider adding a few real labelled images to training.'],
      ['Fly matched campaign', '—', 'Runs a fast survey of the whole trial on every date in the campaign window (see Drone & mission). Use it to generate the training set in one click.']] },
    { id: 'trial', title: 'Simulator · Trial layout', rows: [
      ['Design', 'Diverse · Matched to my images · single-crop N × fungicide factorials', 'Diverse: six crops shuffled over the plots with random nitrogen (0–240 kg/ha scaled per crop), fungicide programme (0–4 sprays), seed rate (0.6–1.45×), sowing shift, variety traits, PGR, herbicide, insecticide, irrigation and soil water capacity. Matched: one crop, realistic management with natural variation. Factorials: one crop, nitrogen 0–240 across columns, fungicide programme across rows.'],
      ['Rows / Columns', '1–6 × 1–8 · default 4 × 5 = 20 plots', 'Plot grid. Rows run east–west (x axis); plots are numbered P01… row by row.'],
      ['Plot length / width', '1.5–6 m / 1–3 m · default 3 × 1.5 m', 'Plot size. Paths are 0.5 m between columns and 1.0 m between rows. Crop rows (12.5 cm apart) run along the plot length.'],
      ['Design seed / Randomise treatments', '1–999', 'Random seed for the treatment assignment. Same seed ⇒ same trial.'],
      ['Plot list', '—', 'Colour = label class (wheat, barley, rye, triticale). Shows crop, total N, number of fungicide sprays, irrigation and the current BBCH stage. Click a plot (here or in the 3D view) to select it.']] },
    { id: 'plot', title: 'Simulator · Selected plot', text: '<p>Changes apply to the selected plot only and re-run its season simulation.</p>', rows: [
      ['Crop', 'six crop types', 'Changes the crop of this plot (resets its seed rate to the crop default).'],
      ['Seed rate', '120–600 seeds/m²', 'Seeds sown. Establishment (55–95 %) depends on seedbed moisture and temperature. More plants ⇒ fewer tillers per plant (density compensation) and fewer grains per ear.'],
      ['Sowing date shift', '−30…+30 days', 'Offset from the crop default sowing date (winter crops mid-September, spring crops 1 April).'],
      ['Variety height', '0.75–1.25×', 'Scales potential plant height (straw length). Taller crops lodge more easily.'],
      ['Disease resistance', '0–1', 'Lower = more susceptible to leaf disease (Septoria/rust-type) and Fusarium head blight.'],
      ['Lodging resistance', '0–1', 'Stem strength. Lower values lodge at weaker storms.'],
      ['Earliness', '−2…+2', 'Speeds up (+) or slows (−) development by ~6 % per step.'],
      ['Soil mineral N', '0–150 kg/ha', 'Nitrogen available in the soil at the start; mineralisation adds more with temperature.'],
      ['N at tillering / stem elongation / flag leaf', '0–150 kg/ha each', 'Fertiliser splits applied when the crop reaches BBCH 22–25, 30–31 and 37–39 (winter crops: spring application). About 72 % is recovered by the crop, less in dry soil.'],
      ['Fungicide T1 / T2 / T3', 'on/off', 'Sprays at BBCH 32, 39 (flag leaf, the most valuable) and 63 (ear spray, reduces Fusarium). Each protects ~90 % (T3 75 %) with ~24-day decay.'],
      ['Herbicide early / spring', 'on/off', 'Early post-emergence kills ~93 % of weeds; spring (BBCH 25) ~90 % of survivors.'],
      ['Weed pressure', '0–400 plants/m²', 'Weed seedbank. Surviving weeds reduce tillering and yield (rectangular hyperbola). Rendered as broadleaf rosettes and blackgrass with purple heads (hard negatives: they look a bit like ears but are never labelled).'],
      ['Aphid insecticide', 'on/off', 'Cuts BYDV (barley yellow dwarf virus) infection by 85 %. BYDV shows as yellow, stunted patches.'],
      ['Growth regulator BBCH 31', 'on/off', 'Shortens straw ~7.5 % and lowers lodging risk.'],
      ['Irrigation', 'rain-fed / automatic', 'Automatic irrigation applies 25 mm whenever soil water depletion exceeds 55 % of the available water (BBCH 30–85).'],
      ['Soil water capacity', '0.5–1.5×', 'Scales the soil\'s available water. Lower values make drought stress appear sooner.']] },
    { id: 'drone', title: 'Simulator · Drone & mission', rows: [
      ['Take off / Land / Return to pad', '—', 'Manual flight starts with Take off (climbs to 2 m). Land descends where the drone is (onto the pad if above it). Return to pad flies home at ≥3 m and lands.'],
      ['Manual keys', 'W A S D · R F · Q E · Shift', 'Forward/left/back/right, climb/descend, rotate. Shift doubles speed. The drone always keeps 45 cm above the canopy.'],
      ['Survey altitude', '1.5–15 m', 'Height above ground for missions. With the field of view and capture width it sets the ground resolution (shown live as “Ground res.”).'],
      ['Speed', '0.5–8 m/s', 'Flight speed between photos.'],
      ['Front / side overlap', '0–90 %', 'Overlap between consecutive photos along a line / between lines. 0 % gives the fewest, non-overlapping photos; 60–80 % is typical for mapping.'],
      ['Camera horizontal FOV', '10–90°', 'Field of view across the image width. Narrow FOV + higher altitude ≈ near-orthographic views like crops of a high-resolution drone photo.'],
      ['Gimbal pitch', '−90…−30°', '−90 = straight down (nadir). Oblique angles show ears side-on.'],
      ['Survey area', 'whole trial / selected plot', 'Area covered by the lawnmower path (yellow line in the 3D view).'],
      ['Fast capture', 'on/off', 'Skips the flight animation: the drone jumps from photo to photo. Use for large datasets.'],
      ['Fly survey / Abort', '—', 'Takes off, flies the path, stops at each waypoint to take a photo, returns and lands. Abort finishes the current photo and returns home.'],
      ['Season campaign: From / To / Interval', 'dates · 1–21 days', 'Flies a fast survey on every date in the window at the chosen interval, so the dataset covers several growth stages.']] },
    { id: 'dataset', title: 'Simulator · Dataset', rows: [
      ['Capture resolution', '640–2560 px wide (4:3)', 'Photo size. Higher resolution = finer ground resolution at the same altitude, but slower capture and bigger files.'],
      ['Split into patches', 'full frames · 640 · 512', 'Cuts each photo into square patches named <code>…_patch_row_col</code>, matching your existing data layout.'],
      ['Min. visible ear area', '0–300 px', 'Ears with fewer visible pixels (mostly hidden or cut at the edge) are left out of the masks and annotations.'],
      ['Include awns in ear masks', 'off by default', 'Whether barley/triticale/rye awns are part of the ear label. Keep it consistent with how your real images are labelled.'],
      ['Mask supersampling', '1–4× · default 2×', 'Ear IDs are rendered at this multiple of the capture size and reduced by per-pixel majority vote, so mask edges sit where the anti-aliased ear edge is in the RGB image instead of stair-stepping. Ears are labelled by their smooth outline (a hull around the spikelets), not spikelet by spikelet, like a human annotation.'],
      ['Close thin occluders across ears up to', '0–20 mm · default 6 mm', 'A culm, awn or leaf edge crossing an ear would split its mask into fragments. Gaps narrower than this (converted to pixels from the ground resolution) are closed, but only inside the ear’s own full outline. Wider occluders (leaf blades) still cut the ear. Pieces under 4 px are dropped. 0 = strictly visible pixels.'],
      ['Random time of day per photo', 'on/off', 'Picks 8–17 h for each photo: varies sun angle and shadows (domain randomisation).'],
      ['Show drone camera feed', 'on/off', 'Picture-in-picture of what the drone camera sees while flying.'],
      ['Capture one photo now', '—', 'Takes a single photo from the current drone pose.'],
      ['Where captures are kept', 'this computer', 'Every capture is written to the browser’s private storage on disk as it is taken, so surveys of thousands of images do not run the tab out of memory, and the captures are still there after a reload or a crash (the status line says how many were restored). They stay on this computer until you press Clear.'],
      ['Download dataset (.zip) / Clear', '—', 'The zip is written to disk piece by piece (uncompressed Zip64; the PNGs are already compressed), so multi-GB datasets download fine. Clear deletes all stored captures. See “Dataset format” below.']] },
    { id: 'weather', title: 'Simulator · Season & weather (whole field)', rows: [
      ['Climate', 'Taastrup DK · Alnarp SE · Uppsala SE · Central Germany · Pannonian', 'Monthly normals (temperature, rainfall, wet-day frequency, reference evapotranspiration, diurnal range, wind) used to generate daily weather.'],
      ['Harvest year', '2018–2032', 'Calendar year of harvest (affects dates and day length only).'],
      ['Weather & field seed', '1–99', 'Random seed for the daily weather and for plant positions. Same seed ⇒ identical field.'],
      ['Soil', 'sandy · loam · clay loam', 'Water-holding capacity (85 / 155 / 180 mm per m of roots) and soil colour.'],
      ['Temperature offset', '−4…+5 °C', 'Added to every day: faster development, more evapotranspiration, more heat stress.'],
      ['Rainfall', '0–2×', 'Scales daily rain amounts.'],
      ['Mean wind', '0.5–12 m/s', 'Average wind; also sets how much plants sway and lean.'],
      ['Cloudiness bias', '−0.5…+0.5', 'Shifts daily cloud cover: affects light, shadows and evapotranspiration.'],
      ['Heat wave (+ start, duration, intensity)', 'up to 14 days, +3…+14 °C', 'Extra warmth with no rain. Around flowering it cuts grains per ear; during grain fill it lowers grain weight and speeds senescence.'],
      ['Drought spell (+ from, to)', 'dates', 'No rain in the window. Effects depend on soil and stage (fewer tillers, shorter plants, fewer/lighter grains, rolled grey-green leaves).'],
      ['Storm event (+ date, gusts)', '12–34 m/s', 'Strong wind with heavy rain; tall, N-rich, unregulated crops lodge.']] },
    { id: 'scene', title: 'Simulator · Scene and views', rows: [
      ['Time of day', '4–21 h', 'Sun position (computed from latitude and date).'],
      ['Wind motion', '0–2.5×', 'Visual sway amplitude only (does not change the crop model).'],
      ['Culm & ear lean (from heading)', '0–2× · default 1', 'From heading on (BBCH 45–65), culms lean under the ear’s weight and wind as in real plots: most 10–35° from vertical, about a third 40–75°, and border rows bend outward over the path; ears nod further on leaning culms. Seen from a drone, many ears are then side-on instead of tip-first. 0 = upright culms; raise it for windy or heavy-eared crops. Affects the image only, not the crop model.'],
      ['Show rain', 'on/off', 'Rain streaks on rainy days.'],
      ['Shadows', 'on/off', 'Sun shadows. Captured photos always use high-resolution shadows when this is on.'],
      ['Render quality', 'Performance · Balanced · Maximum', 'Presets for the two detail radii below.'],
      ['Full-detail radius', '2–30 m', 'Plots closer than this and in view are drawn with full plant detail. Photos always use full detail for every visible plot.'],
      ['Medium-detail radius', '5–60+ m', 'Plots within this distance use lighter (still 3D) plants; beyond it a flat stand-in.'],
      ['Adaptive resolution', 'off by default', 'Lowers render resolution (never below 80 %) when the frame rate drops below 35 fps.'],
      ['Orbit / Chase drone / Drone camera', '—', 'Free camera (drag, scroll; click a plot to select it) · camera following the drone · the drone camera itself.'],
      ['Timeline', 'Play / ‹ › / stage buttons', 'Moves the date for the whole field; stage buttons jump to stages of the selected plot. Space plays the season (Orbit view).'],
      ['Charts', '—', 'Season of the selected plot: BBCH, mean temperature and rain, water stress (Ks), N index, leaf disease, projected yield. Triangles mark treatments; blue ticks mark capture dates. Click to jump to a date.'],
      ['Readout (top left)', '—', 'Selected plot: date, crop and treatments, BBCH stage, canopy height, plants/m², shoots or ears/m², grains per ear, thousand-grain weight, projected yield, and stress bars (water, N, disease, lodging, weeds).'],
      ['Readout (top right)', '—', 'Weather of the day and drone telemetry (mode, altitude, speed, battery, ground resolution, photos taken).']] },
    { id: 'train', title: 'Train & test · Data', rows: [
      ["Use this session's captures", '—', 'Uses the photos captured in the Simulator during this visit.'],
      ['Load dataset .zip', 'HarvestHawk dataset zip', 'Reads <code>images/</code>, <code>instances/</code> and <code>meta/</code> from a downloaded dataset, so you can train later or combine sessions.'],
      ['Label class', 'wheat · barley · rye · triticale', 'Colour used when writing predicted semantic masks.'],
      ['Validation share', '5–40 % · default 15 %', 'Images held out to measure progress after every epoch (never trained on).'],
      ['Pick working scale automatically', 'on/off · default on', 'Measures the median ear size in the first few images at full resolution and sets the working scale so the median ear is about 10 px (square root of its pixel area; roughly 7 px wide). Below about 6 px the model cannot separate ears; much larger only slows training. The status line shows the resulting median ear size.'],
      ['Working scale', '0.25–1× · auto', 'Images are resized by this factor before training and testing. Smaller = faster, but very small ears get harder to separate. Set by the automatic option above unless you untick it.']] },
    { id: 'model', title: 'Train & test · Model and training', text: `<p>The model is a small U-Net (≈30–500 k parameters, under 2 MB), built from standard 3 × 3 convolutions by default or depthwise-separable ones. It predicts two maps per pixel: <b>ear</b> (foreground) and <b>ear boundary</b>. Instances are recovered bottom-up: pixels that are ear but not boundary form cores; each connected core is one ear and is grown back over the ear map. This decoding is cheap on a CPU and separates touching ears. The network is fully convolutional, so it trains on crops and runs on whole images of any size.</p><p>Loss = binary cross-entropy + soft Dice on the ear map, plus 0.5 × boundary cross-entropy (boundary pixels weighted 4×). Optimiser: Adam with cosine learning-rate decay. The weights with the best validation (F1 + IoU) are kept.</p>`, rows: [
      ['Model', 'Lite U-Net · YOLO26-seg', '<b>Lite U-Net</b>: about 0.1 M parameters, built for CPUs and edge devices; trains in this browser or on the remote GPU and tests in this browser. <b>YOLO26-seg</b> (Ultralytics, 2026): a state-of-the-art real-time instance-segmentation network, pretrained on COCO and fine-tuned on your HarvestHawk data. It trains and tests on the remote GPU. The dataset is converted to YOLO polygons at a scale where the median ear is about 16 px (the network’s finest stride is 8 px), with up to 1 000 ears per image. Training uses Ultralytics augmentation (mosaic, flips, 90° rotations, scale and colour jitter), so the step cap, crop size and ear-centred crops apply only to the U-Net. The result, <code>harvesthawk_model_yolo.zip</code>, holds <code>best.pt</code>, <code>best.onnx</code> (CPU/edge deployment) and its settings. Licence: AGPL-3.0, or an Ultralytics Enterprise licence for closed-source use.'],
      ['Size', 'Nano · Small · Medium · default Small', 'n ≈ 3 M parameters (fastest), s ≈ 11 M (best balance), m ≈ 25 M (most accurate, slower). Default 60 epochs; training stops early when validation mask mAP stops improving. The chart shows mask mAP50 (blue) and mask mAP50-95 (gold).'],
      ['Architecture', 'conv · sep · default conv', 'Standard conv: 3 × 3 convolutions, about 2–3× faster to train in the browser (TF.js backpropagates through separable convolutions slowly) and the same layout the Python trainer uses. Separable: depthwise-separable convolutions, about 3× fewer parameters and slightly faster CPU inference, but slower to train.'],
      ['Crop size', '128–384 px · default 256', 'Size of random training crops.'],
      ['Model width', '8–32 base filters · default 16', 'Network capacity. 16 ≈ 70 k parameters; 24 ≈ 150 k; 32 ≈ 260 k. Wider = more accurate but slower on CPU.'],
      ['Epochs', '1–100 · default 20', 'Passes over the training set (each epoch draws about as many crops as fit in the training images, up to the step cap below).'],
      ['Max. steps per epoch', '20–600 · default 150', 'Caps the steps in one epoch, so large datasets (e.g. 1 000+ images) do not make each epoch take hours. Total work = epochs × steps × batch. Random crops are drawn from all images, so a capped epoch still sees the whole dataset over time. The status line shows ms per step and the time left.'],
      ['Batch size', '2–16 · default 8', 'Crops per training step. Lower it if the browser runs out of GPU memory.'],
      ['Learning rate', '1e-4–1e-2 · default 2e-3', 'Starting step size (decays to zero by the last epoch).'],
      ['Augmentation strength', '0–100 % · default 60 %', 'Random brightness, contrast, saturation, gamma, colour tint, noise and slight blur (motion / focus), plus flips and 90° rotations on every crop. Higher = more robust to real-camera differences.'],
      ['Scale jitter', '0–100 % · default ±50 %', 'Each crop is zoomed in or out at random by up to this factor (log-uniform), so the model learns ears over a range of sizes. This is the main protection against a wrong ground-resolution setting on real images. 0 = off.'],
      ['Ear-centred crops', '0–100 % · default 70 %', 'Share of crops centred on an ear, so the model sees enough positives.'],
      ['Start from scratch', 'on/off', 'On: new model. Off: continue training the current (or loaded) model, e.g. fine-tune on new data.'],
      ['Backend', 'auto · webgpu · webgl · cpu · default auto', 'Auto tries WebGPU (fastest; recent Chrome/Edge), then WebGL (graphics card), then CPU. The active backend is shown at the top of the page; on CPU a warning appears, because training is 10–50× slower (hours instead of minutes). Training always runs in a background worker, so the page stays responsive; the first step can take a few seconds while the GPU programs compile. For large datasets, the Python trainer (Model export below) is the fastest option.'],
      ['Train / Stop', '—', 'Stop keeps the best weights found so far; they are loaded and ready for testing (remote YOLO stops at the end of the current epoch).'],
      ['Validation examples', 'after every epoch', 'Under the chart: the two validation images with the most ears, each as the image, the predicted ears (one colour each, yellow outlines), the ground truth (green) and a heat map of ear probability (U-Net) or detection confidence (YOLO). Shows at a glance whether the model finds ears, merges neighbours or fires on leaves.'],
      ['Use the best model so far for testing', 'during remote training', 'Downloads the best weights so far from the GPU (YOLO: loads them on the GPU for testing) without stopping training, so you can test real images in step 4 while it keeps improving. The final model replaces it when training finishes.'],
      ['Remote GPU (Google Colab)', 'Gateway V3 · invite beta', 'Train using your own Google account and Colab compute allowance. Register the outbound helper once, then start and release GPUs directly from the website. Datasets and models are transferred in verified chunks through private Cloudflare storage. The finished model loads automatically when possible. See the <a href="#doc-gpu">Colab connection guide</a> for setup, limits and troubleshooting.'],
      ['Chart', '—', 'Orange: training loss (scaled). Blue: validation pixel IoU. Green: validation instance F1. Gold: panoptic quality.']] },
    { id: 'gpu', title: 'Train & test · Connect your own Colab GPU (Gateway V3)', text: `
<p><a href="#train">← Return to Train &amp; test</a></p>
<p>Use your own Google account and Colab compute allowance to train HarvestHawk models. The recommended Cloud control mode connects your computer and Colab to Cloudflare using outbound HTTPS. No temporary tunnels, browser localhost permissions or repeated notebook setup are needed. GPU access is currently invite-only.</p>
<h3>1 · Before you begin</h3>
<ul>
<li>Request an individual researcher access code from the HarvestHawk administrator. Do not request or share administrator tokens.</li>
<li>Have Git, Python 3 (3.10 or later), an OS credential store supported by Python keyring, and a Google account with access to a Colab GPU under a plan that permits the workflow.</li>
<li>macOS is the tested platform. Linux and Windows foreground operation is experimental and depends on a working Colab CLI and keyring; macOS alone currently supports automatic login startup.</li>
</ul>
<h3>2 · Install and authenticate the Colab CLI (once)</h3>
<p>Install <a href="https://docs.astral.sh/uv/" target="_blank" rel="noopener">uv</a> if necessary, then run these commands in Terminal (see the <a href="https://github.com/googlecolab/google-colab-cli" target="_blank" rel="noopener">official Colab CLI instructions</a> for installation alternatives and platform requirements):</p>
<pre><code>uv tool install google-colab-cli
colab version
colab sessions</code></pre>
<p>Complete Google's sign-in process if prompted, using your own account. The last command should list your sessions without allocating a new GPU. Google authentication stays in the CLI; never paste a Google password into HarvestHawk.</p>
<h3>3 · Download the HarvestHawk helper (once)</h3>
<pre><code>git clone --branch gpu-connectivity-v2 https://github.com/AmeerTamoorKhan/HarvestHawk.git
cd HarvestHawk
python3 -m pip install keyring</code></pre>
<p>If the repository is already downloaded, open that folder and update the <code>gpu-connectivity-v2</code> branch instead. On Windows, use the appropriate Python launcher (e.g. <code>py -3</code>) if <code>python3</code> is unavailable. You may need to configure a secure keyring backend on Linux. Do not run V2 and V3 provisioning helpers concurrently; release any previous managed GPU first.</p>
<h3>4 · Register your computer (once)</h3>
<ol class="flow">
<li>Open <a href="#train">Train &amp; test</a> and expand <b>GPU account &amp; device setup</b> in Remote GPU.</li>
<li>Select <b>Cloud control (recommended)</b>. Paste the complete researcher access code (UUID, dot, and secret), then click <b>Sign in / authorize</b>.</li>
<li>Click <b>Generate one-time device code</b> and copy that separate code. It expires in 15 minutes.</li>
<li>In the HarvestHawk folder in Terminal run <code>python3 tools/hh_cloud_helper.py setup</code>. Paste the one-time device code at the hidden prompt.</li>
<li>Run <code>python3 tools/hh_cloud_helper.py serve</code>. Keep this process running on your computer. The website should report that the GPU helper is online.</li>
</ol>
<p>The researcher access code authenticates the website; the device code enrolls your computer; the helper stores its own credential in your operating system's keyring. Never share these credentials. Use only a trusted browser. One device is supported per invitation.</p>
<h3>5 · Start training (every session)</h3>
<ol class="flow">
<li>Open <a href="#train">Train &amp; test</a>, load your captures or dataset ZIP and configure your model.</li>
<li>Choose an available GPU (T4, L4, A100 or H100, depending on your Google account), then click <b>Start Colab GPU</b>.</li>
<li>Wait for the GPU online status and a recent heartbeat. Provisioning and pairing happen automatically. Do not repeatedly click Start or allocate another runtime while provisioning.</li>
<li>Click <b>Train on GPU (gateway)</b>. Follow the training progress, then test the completed model and save its ZIP before replacing the job or letting the session expire.</li>
<li>Click <b>Release GPU</b> and verify termination when finished. Closing the browser alone does not release the runtime.</li>
</ol>
<h3>6 · Optional macOS automatic startup</h3>
<p>After confirming the helper works, release the GPU, stop the foreground helper with Ctrl+C, and run:</p>
<pre><code>python3 tools/hh_cloud_helper.py install</code></pre>
<p>The login service starts the helper automatically on your Mac. If Keychain or CLI sign-in needs interaction, use the foreground helper. Keep your computer online for provisioning and verified release.</p>
<h3>7 · Troubleshooting</h3>
<ul>
<li><b>Invalid researcher access code:</b> use the complete individual access code, not the device code or administrator token.</li>
<li><b>Device code expired:</b> generate a new one if the device has not enrolled. If a device is already registered, contact the administrator before replacing it.</li>
<li><b>GPU helper offline:</b> start <code>python3 tools/hh_cloud_helper.py serve</code> if not already running, and check internet access and <code>colab sessions</code>. macOS login-service log: <code>~/Library/Logs/harvesthawk-gateway-v3.log</code>. Do not start a second helper if one is already running.</li>
<li><b>Requesting GPU / installing dependencies:</b> provisioning can take time and depends on Google availability. Wait for the online heartbeat. If provisioning fails, read the status message; confirm release before retrying.</li>
<li><b>Google Colab HTTP 503:</b> the Google backend could not allocate the requested GPU. Try a different accelerator or retry later. The error may also indicate an account entitlement issue. A failed allocation does not lock HarvestHawk for the day.</li>
<li><b>Recovered runtime, agent offline:</b> release the managed runtime before starting another. Reconnect managed GPU restores a known session; it does not restart a dead Colab agent.</li>
<li><b>Large datasets:</b> captures stream as ZIP64 in verified 4 MiB chunks through private R2 to Colab disk, without constructing a full ZIP in browser memory. The gateway accepts up to 8 GiB and 50,000 archive members. To resume, use the same unchanged dataset and capture order. Interrupted uploads started with the old capture ZIP format must be stopped before starting the new stream. Colab RAM, disk and model preprocessing can still limit training; U-Net currently loads decoded images into RAM.</li>
<li><b>Training interruption:</b> a browser interruption does not necessarily stop training if the Colab agent remains alive. Runtime replacement and checkpoint resume are not yet supported.</li>
</ul>
<h3>8 · Usage and storage limits</h3>
<p>No HarvestHawk daily GPU-start limit: start and release GPUs as needed, subject to your own Colab plan and GPU availability. Current invite beta storage and job limits: three jobs per session, 8 GiB dataset ZIP, 512 MiB model, and 24-hour session artifact retention. These are HarvestHawk limits; Google separately controls GPU availability, session duration and compute units. The researcher uses their own Colab allocation; the site operator pays for Cloudflare storage and gateway usage. Download models and datasets you want to keep.</p>
<p>Legacy local helper and manual notebook modes are retained for administrator-managed recovery, not normal researcher onboarding. Do not ask for or share administrator credentials. <a href="#train">Return to Train &amp; test →</a></p>
` },
    { id: 'gpu-legacy', title: 'Legacy GPU setup (archived)', text: `
<p><b>Archived instructions for the original tunnel-based interface only.</b> Do not use these commands for Gateway V3 on harvest-hawk.atkhan.info. <a href="#doc-gpu">Use the current guide instead.</a></p>
<p>Anyone with a Google account can train HarvestHawk models on their own Colab GPU. Training runs on Google's machine and uses that account's Colab plan and compute units. Your data, settings, progress chart and the finished model stay in this page. You choose your own password. It protects your GPU server and is never stored in this site or its code.</p>
<h3>Option A · Start the GPU from this page (macOS or Linux, recommended)</h3>
<p><b>One-time setup</b>, in Terminal:</p>
<ol class="flow">
<li>Install <a href="https://docs.astral.sh/uv/" target="_blank" rel="noopener">uv</a> if you do not have it: <code>curl -LsSf https://astral.sh/uv/install.sh | sh</code>, then open a new Terminal window.</li>
<li>Install Google's Colab CLI: <code>uv tool install google-colab-cli</code></li>
<li>Sign in once: <code>colab sessions</code>. Open the link it prints, sign in with the Google account whose Colab plan you want to use, allow access and paste the code back.</li>
<li>Download HarvestHawk to your home folder (not a synced cloud folder): <code>git clone https://github.com/AmeerTamoorKhan/HarvestHawk ~/HarvestHawk</code></li>
<li>Install the helper: <code>cd ~/HarvestHawk && python3 tools/hh_gpu.py install</code>. On macOS it runs in the background and starts at login. On Linux, run <code>python3 tools/hh_gpu.py agent</code> instead, for example as a systemd user service. If you use HarvestHawk at another address, add <code>--site https://that-address</code>.</li>
</ol>
<p><b>Every time you train</b>, in Chrome:</p>
<ol class="flow">
<li>Open Train &amp; test and load your data (step 1). The Remote GPU panel should say <i>GPU helper ready on this computer</i>.</li>
<li>Pick a GPU. T4 uses the fewest compute units; L4 is a good default on Colab Pro; A100/H100 cost much more and are rarely needed for this small model.</li>
<li>Click <b>Start Colab GPU</b>. It takes 1–3 minutes. Allow local-network access if Chrome asks. The panel shows the GPU name when connected.</li>
<li>Click <b>Train on remote GPU</b>. Progress appears in step 3 and the finished model loads automatically.</li>
<li>Test in step 4, save in step 5, then click <b>Release GPU</b> so you stop using compute units.</li>
</ol>
<h3>Option B · Colab notebook (any computer, including Windows)</h3>
<ol class="flow">
<li>Open <a href="https://colab.research.google.com/github/AmeerTamoorKhan/HarvestHawk/blob/main/tools/colab_gpu.ipynb" target="_blank" rel="noopener">the HarvestHawk Colab notebook</a> while signed in to your Google account.</li>
<li>Runtime → Change runtime type → GPU.</li>
<li>Runtime → Run all. The last cell prints a link. Keep the tab open.</li>
<li>Open the link: HarvestHawk connects to the GPU by itself. Then <b>Train on remote GPU</b>.</li>
</ol>
<h3>Troubleshooting</h3>
<ul>
<li><b>“GPU helper not found”</b> — the helper is not running: repeat <code>python3 tools/hh_gpu.py install</code>. Log: <code>~/Library/Logs/harvesthawk-gpu.log</code> (macOS).</li>
<li><b>“Waiting for the tunnel” for minutes</b> — usually your computer has cached the fresh trycloudflare address as missing. The helper detects this and relays the connection itself (it looks the address up over DNS-over-HTTPS); “Connected (through the helper)” then shows. If it still fails, wait a minute and click <b>Reconnect</b>.</li>
<li><b>“Colab needs you to sign in” / “not available to the background helper”</b> — the helper cannot use the macOS Keychain where the Colab CLI keeps its sign-in. Run once in Terminal: <code>cd ~/HarvestHawk && python3 tools/hh_gpu.py login</code> (allow Keychain access if asked), then click <b>Start Colab GPU</b>.</li>
<li><b>“Colab did not provide an L4 within 4 minutes”</b> — no L4 free for your account right now; the helper then starts a T4 automatically. Choose T4 directly to skip the wait.</li>
<li><b>Wrong GPU type</b> — an already running session is reused. Click <b>Release GPU</b>, choose the GPU, then <b>Start Colab GPU</b>.</li>
<li><b>“CUDA out of memory”</b> — YOLO keeps all ear masks of a batch on the GPU; if memory runs out it restarts automatically with half the batch size. You can also lower <i>Batch size</i> or use YOLO26-seg size n.</li>
<li><b>Long training runs</b> — while the GPU is up, the helper keeps the Colab kernel active (Colab reclaims idle runtimes) and replaces the web tunnel if it drops; the page follows the job to the new address by itself and keeps retrying for 15 minutes. Keep the Mac awake (System Settings → Battery/Energy → prevent sleeping) during long runs, because the helper runs on it.</li>
<li><b>Session ended</b> — Colab still ends runtimes at its plan’s maximum session length or when no GPU time is left; the run in progress is then lost. Click <b>Start Colab GPU</b> again.</li>
<li><b>Update HarvestHawk</b> — <code>cd ~/HarvestHawk && git pull && python3 tools/hh_gpu.py install</code>.</li>
<li><b>Remove everything</b> — <code>python3 tools/hh_gpu.py uninstall</code>, then delete <code>~/HarvestHawk</code>.</li>
<li>Only Chrome or Edge can reach the helper from this site, and the claude.ai preview of HarvestHawk cannot. Use the deployed site.</li>
</ul>` },
    { id: 'post', title: 'Train & test · Decoding and testing', rows: [
      ['Ear threshold / Confidence threshold', '0.05–0.9 · U-Net 0.5 · YOLO 0.25', 'U-Net: probability above which a pixel counts as ear. YOLO: minimum detection confidence. Lower = more recall, more false positives.'],
      ['Boundary threshold', '0.1–0.9 · default 0.5', 'Boundary probability above which a pixel splits ears. Lower = more splitting of touching ears.'],
      ['Min. ear size', '1–60 px · default 6', 'Instances smaller than this (at working scale) are dropped.'],
      ['Test images', 'JPEG/PNG', 'Your real photos.'],
      ['Ground-truth masks (optional)', 'PNG, same file name as the image', 'Either semantic masks in the label colours (e.g. your <code>masks/</code> with #F7C703 for wheat) or instance masks (each ear a unique colour). Without masks you still get predictions and counts.'],
      ['Ground resolution of these images', 'automatic · camera & altitude · value · default automatic', 'The only test setting that can legitimately differ from training. Automatic: for each photo, the altitude and focal length are read from its metadata (DJI RelativeAltitude + CalibratedFocalLength, EXIF 35 mm-equivalent focal length, or a known camera model) and turned into mm/px; photos without metadata use the value found for them in Simulator → Match my real images (entered or estimated), then that run’s median, and only then the training flight plan’s resolution. Camera &amp; altitude: one camera preset and altitude above the crop for all images (mm/px per metre: Mavic 3/3E/3M 0.267, Phantom 4 RTK 0.274, Mavic 3T and M30 wide 0.36, Zenmuse P1 35 mm 0.125, P1 24 mm 0.182, Mini 3/4 Pro 0.37). Value: a fixed mm/px, or the value matched in the Simulator. Each result caption shows the resolution used and where it came from.'],
      ['Everything else', 'from the model', 'Testing reuses the training pipeline exactly: the model’s working scale (corrected by test ÷ training resolution so ears have the same size in pixels), its ear-size target and its decoding thresholds. These are stored in the model file and applied automatically; there is nothing to set separately.'],
      ['Run test', 'always available with images', 'Uses the best model available at that moment: during a remote run, the newest best-so-far weights (fetched automatically); after a remote run, the finished model; during training in this browser, its current weights; otherwise the trained or loaded model. The status line says which one was used.'],
      ['Advanced: decoding thresholds', 'set by the model', 'For experiments only: ear / confidence threshold, boundary threshold (U-Net) and minimum ear size. <i>Reset to the model’s values</i> restores them.'],
      ['Run test / Download predictions', '—', 'Predictions zip: <code>masks/</code> (label colour on black, like your labels), <code>instances/</code> (24-bit ids), <code>predictions.csv</code> (counts, timings and scores per image) and the model settings.']] },
    { id: 'export', title: 'Train & test · Model export', rows: [
      ['Download model', '.zip', 'TensorFlow.js <code>model.json</code> + <code>weights.bin</code>, <code>harvesthawk_model.json</code> (scale, training resolution, thresholds) and <code>README_inference.md</code> with commands to convert to Keras and ONNX for CPU deployment (onnxruntime).'],
      ['Load model', '.zip', 'Loads a previously downloaded model and its settings, e.g. to test new images or continue training. Also loads <code>harvesthawk_model_torch.zip</code> from the Python trainer.'],
      ['Python trainer', '<code>tools/train_torch.py</code>', 'Trains the identical network with PyTorch on a GPU (CUDA or Apple silicon) or a multi-core CPU, typically minutes instead of hours. <code>pip install torch pillow numpy scipy onnx</code>, then <code>python tools/train_torch.py harvesthawk_dataset.zip --epochs 30</code>. Options: <code>--width --epochs --steps --batch --crop --lr --aug --scale-jit --scale</code> (0 = auto) <code>--device</code>. On a GPU, training batches (crops, zoom, flips, colour jitter, blur) are built directly in GPU memory and CUDA uses float16 mixed precision, so the GPU is not left waiting for the CPU; <code>--loader cpu</code> and <code>--no-amp</code> switch these off. Writes <code>harvesthawk_model_torch.zip</code> (load it here; its outputs match PyTorch to within 1e-6) and <code>ear_unet.onnx</code> for CPU/edge deployment with onnxruntime (input NCHW RGB in [0,1], height and width divisible by 8).'],
      ['CPU benchmark', '—', 'Times one 512 × 512 inference on the TF.js CPU backend (pessimistic; native ONNX Runtime is several times faster).']] },
    { id: 'metrics', title: 'Metric definitions', rows: [
      ['Pixel IoU', '0–100 %', 'Overlap of predicted and true ear pixels: TP / (TP + FP + FN).'],
      ['Dice', '0–100 %', '2·TP / (2·TP + FP + FN) on pixels.'],
      ['Precision / Recall / F1', 'instances', 'A predicted ear is correct if its IoU with a true ear is ≥ 0.5 (at most one match each). Precision = correct / predicted; recall = correct / true; F1 = harmonic mean.'],
      ['PQ (panoptic quality)', '0–100 %', 'Mean IoU of matched ears × F1-like recognition quality; one number combining detection and mask quality.'],
      ['Count MAE / RMSE / R²', 'ears per image', 'Errors of predicted vs true ear counts across images. Counts are what feeds yield estimation (ears/m² = count ÷ image ground area).']] },
    { id: 'format', title: 'Dataset format', text: `<table><tr><th>Path</th><th>Contents</th></tr>
<tr><td><code>images/*.png</code></td><td>RGB photos (or patches).</td></tr>
<tr><td><code>masks/*.png</code></td><td>Semantic masks, RGB: ear pixels in the class colour (wheat #F7C703, barley #EC7172, rye #E043D9, triticale #08EF3B) on black — the same palette as <code>label_classes.json</code>.</td></tr>
<tr><td><code>instances/*.png</code></td><td>Instance ids, 24-bit: id = R + 256·G + 65536·B (0 = background). Plot index = (id &gt;&gt; 18) − 1.</td></tr>
<tr><td><code>meta/*.json</code></td><td>Date, mission, waypoint, drone pose, camera intrinsics (fx, fy, cx, cy), field of view, ground resolution, weather, ears in image, plots in view.</td></tr>
<tr><td><code>annotations_coco.json</code></td><td>COCO: categories, images, annotations with bbox, area, plot and uncompressed column-major RLE masks.</td></tr>
<tr><td><code>plots.csv</code></td><td>Per plot and survey date: crop, treatments, BBCH, height, plants/m², ears/m², grains per ear, TGW, N index, water stress, disease, FHB, lodging, weeds, projected and final yield (t/ha).</td></tr>
<tr><td><code>images.csv</code></td><td>Flight log: file, date, position, yaw, ground resolution, ears, plots in view.</td></tr>
<tr><td><code>trial_design.json</code>, <code>label_classes.json</code>, <code>README.txt</code></td><td>Trial layout and all settings; class palette; notes.</td></tr></table>
<p>Coordinates are metres, x east, y up, z south, field centred at the origin. Occluded parts of ears are not labelled.</p>` },
    { id: 'cropmodel', title: 'Crop model', text: `
<p><b>Phenology.</b> Development units accumulate daily as mean temperature (base 0 °C, capped at 26 °C, reduced above 30 °C). Between BBCH 20 and 50 they are multiplied by a photoperiod factor (day length) and, for winter crops, a vernalisation factor (days at −1…10 °C, saturating at ~50 days). BBCH is interpolated from crop-specific stage tables (below), calibrated so winter wheat in Denmark heads in early June and is ripe in early–mid August. Drought and heat speed up grain filling.</p>
<p><b>Water.</b> FAO-56 single crop coefficient bucket: Kc 0.4 → 1.15 (stem elongation to milk) → 0.25 at harvest; rooting depth 0.1 → 1.0 m; stress coefficient Ks falls linearly once depletion exceeds 55 % of available water.</p>
<p><b>Nitrogen.</b> Supply = soil mineral N + mineralisation + recovered fertiliser (72 %, less when dry). N index = supply ÷ crop demand to date (demand curve rising to the crop total by BBCH 75). It controls tillering, tiller survival, height, leaf colour, grains per ear and disease and lodging susceptibility.</p>
<p><b>Canopy.</b> Plants establish from seeds; tillers appear during BBCH 21–29 and the weakest abort during stem elongation (they yellow and disappear). Each plant has its own vigour (soil-variability field), emergence offset, lean and tiller count; each shoot its own phase lag. Leaves die back from the tip, lower leaves first; N deficiency, drought, heat and disease accelerate it.</p>
<p><b>Stresses.</b> Leaf disease grows logistically on rainy, mild days, reduced by resistance and fungicide protection. Fusarium head blight builds with rain at flowering (bleached spikelets). BYDV infection depends on warm aphid days before stem elongation. Weeds follow a rectangular-hyperbola yield loss. Lodging risk combines height, N index, ear density, grain load, variety, PGR and disease, triggered by gusts &gt;11 m/s with rain after BBCH 45. Heat &gt;30 °C around flowering cuts grains per ear; &gt;32 °C during grain fill cuts grain weight; frost at heading cuts grain set.</p>
<p><b>Yield.</b> ears/m² × grains per ear × thousand-grain weight, minus weed and lodging losses.</p>` },
    { id: 'crops', title: 'Crop parameters (from the model)', gen: 'crops' },
    { id: 'render', title: 'Rendering notes', text: `<p>Every shoot is real 3D geometry (instanced): stems, leaf blades with curvature, twist and per-leaf senescence/lesion shading, crop-specific ears built from spikelets with awns, swollen boots before heading, weeds. Plants sway in a wind field. Plots near the camera use full detail; farther plots use lighter geometry. Masks are rendered with the same geometry and wind state as the photo, so labels match pixels exactly, including occlusion by leaves and other ears.</p>` },
    { id: 'keys', title: 'Keyboard shortcuts', rows: [
      ['Space', 'Orbit view', 'Play / pause the season.'],
      ['W A S D, R F, Q E, Shift', 'Manual flight', 'Move, climb/descend, rotate, faster.'],
      ['Arrow keys', 'Manual flight', 'Climb/descend (↑/↓) and rotate (←/→).']] },
    { id: 'limits', title: 'Limits and good practice', text: `<ul>
<li>Model parameters come from the literature and are calibrated for Danish / southern Swedish conditions, not fitted to a specific trial.</li>
<li>Masks are exact but plants are stylised. Expect a domain gap: use <i>Match my real images</i>, keep augmentation on, and if possible fine-tune with a few labelled real images (load them as a dataset zip with the same folder layout).</li>
<li>Get the ground resolution right — a 2× scale error changes ear size by 2× and hurts accuracy more than colour differences.</li>
<li>Browser training is limited by the graphics card; for large datasets, export the data and train the same architecture in Python.</li>
</ul>` },
    { id: 'refs', title: 'References', text: `<ul>
<li>Allen et al. (1998) FAO Irrigation and Drainage Paper 56 — crop evapotranspiration and crop coefficients.</li>
<li>Meier (2018) BBCH growth stages of mono- and dicotyledonous plants, Julius Kühn-Institut.</li>
<li>AHDB Wheat and Barley growth guides; AHDB lodging guidance.</li>
<li>Cousens (1985) A simple model relating yield loss to weed density.</li>
<li>Ronneberger et al. (2015) U-Net; Howard et al. (2017) MobileNets (depthwise-separable convolutions); Kirillov et al. (2019) Panoptic quality.</li></ul>` }
  ];
  function cropTables() {
    const keys = Object.keys(S.CROPS); const C = S.CROPS;
    const rows = [['Label class', k => C[k].cls], ['Type', k => C[k].winter ? 'winter' : 'spring'], ['Default sowing', k => new Date(Date.UTC(2025, C[k].sow[0] - 1, C[k].sow[1])).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' })], ['Seed rate (seeds/m²)', k => C[k].seedRate], ['Potential height (m)', k => C[k].Hpot], ['Max tillers per plant', k => C[k].tillPot], ['Tiller survival', k => C[k].tillSurv], ['Crop N demand (kg/ha)', k => C[k].Ntot], ['Potential grains per ear', k => C[k].gpsPot], ['Potential TGW (g)', k => C[k].tgwPot], ['Ear length × width (cm)', k => `${(C[k].spike.len * 100).toFixed(1)} × ${(C[k].spike.w * 100).toFixed(1)}`], ['Spikelets per ear', k => C[k].spike.n], ['Awn length (cm)', k => (C[k].spike.awn * 100).toFixed(0)], ['Leaf length × width (cm)', k => `${(C[k].leaf.len * 100).toFixed(0)} × ${(C[k].leaf.w * 100).toFixed(1)}`], ['FHB susceptibility', k => C[k].fhbSus], ['Lodging resistance', k => C[k].lodgeRes]];
    let h = '<div class="scroll"><table><tr><th>Parameter</th>' + keys.map(k => `<th>${esc(C[k].name)}</th>`).join('') + '</tr>' + rows.map(([n, f]) => `<tr><td>${esc(n)}</td>${keys.map(k => `<td>${esc(f(k))}</td>`).join('')}</tr>`).join('') + '</table></div>';
    const bb = [10, 21, 30, 39, 51, 61, 71, 85, 92];
    h += '<h3>Development units (°Cd from sowing) to reach each stage</h3><div class="scroll"><table><tr><th>BBCH</th>' + keys.map(k => `<th>${esc(C[k].name)}</th>`).join('') + '</tr>' + bb.map(b => `<tr><td>${b} · ${esc(S.bbchText(b))}</td>${keys.map(k => { const st = C[k].stages.find(s => s[0] >= b); return `<td>${st ? st[1] : '–'}</td>`; }).join('')}</tr>`).join('') + '</table></div>';
    h += '<p class="note">Between BBCH 20 and 50 the units are multiplied by photoperiod and vernalisation factors, so calendar dates depend on climate and sowing date.</p>';
    return h;
  }
  function render() {
    const host = document.getElementById('docBody'), nav = document.getElementById('docNav');
    host.innerHTML = SECTIONS.map(s => `<section class="doc" id="doc-${s.id}"><h2>${esc(s.title)}</h2>${s.text || ''}${s.rows ? `<table class="opts"><thead><tr><th>Option</th><th>Range / default</th><th>What it does</th></tr></thead><tbody>${s.rows.map(r => `<tr><td><b>${esc(r[0])}</b></td><td>${esc(r[1])}</td><td>${r[2]}</td></tr>`).join('')}</tbody></table>` : ''}${s.gen === 'crops' ? cropTables() : ''}</section>`).join('');
    nav.innerHTML = SECTIONS.map(s => `<a href="#doc-${s.id}">${esc(s.title.replace(/^.*· /, ''))}</a>`).join('');
    // Hash navigation is routed by app.js; repeated clicks also clear any filter.
    nav.querySelectorAll('a').forEach(a => a.onclick = (e) => {
      if(location.hash===a.getAttribute('href') && window.HH?.setTab){e.preventDefault();window.HH.setTab('docs',a.getAttribute('href').slice(1));}
    });
    const q = document.getElementById('docSearch');
    q.oninput = () => { const t = q.value.trim().toLowerCase(); document.querySelectorAll('section.doc').forEach(sec => { const title = !t || sec.querySelector('h2').textContent.toLowerCase().includes(t); let any = title; sec.querySelectorAll('table.opts tbody tr').forEach(tr => { const hit = title || tr.textContent.toLowerCase().includes(t); tr.hidden = !hit; if (hit) any = true; }); if (!any && sec.textContent.toLowerCase().includes(t)) any = true; sec.hidden = !any; }); };
  }
  render();
})();
