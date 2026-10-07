# 8 · Beyond single frames: sequences, event streams and other sensors (literature review)

> **Answers:** can a lander do better than one image at a time, given that it flies a known trajectory? What would event cameras add, and are there better sensors than a camera for elevation (radar, lidar, single-photon)? What can we still do in this hackathon, and what belongs in the pitch?
> **Read if:** you work on the concept / pitch, or want to extend the pipeline beyond single frames.
> **Status:** 2026-10-07. Literature review plus a few numbers measured on `release_v4` (train/val `index.csv`). No model has been trained on any of this yet.

## TL;DR

1. **The sequence intuition is right, and it is the standard answer in the field.** At 19 km a camera pair on the lander has a baseline of ~2 m and sees no parallax at all. Along a trajectory the baseline is kilometres, so *motion stereo* (structure from motion with known poses) gives real 3D: about 1–4 px of parallax for 100–300 m of relief between our overlapping frames. JPL has done this for landing since 2000, and its Mars-rotorcraft mapping fuses it over time with a per-cell Kalman filter.
2. **Stereo and shading complement each other.** Stereo gives absolute, low-frequency relief but is noisy at the 116 m slope baseline of our label (σ_h ≈ 20–30 m per view vs. 14 m needed for 7°). Shading (photoclinometry, which our relighting already does) gives fine slopes but no absolute scale. Planetary mapping combines both (multi-image shape-from-shading). That is the physically clean story for a sequence-based concept.
3. **Event cameras fit the sequence idea well**, but not for the usual reason. At 19 km the ground moves only ~10–30 px/s on the sensor, so the µs timing does not matter. What matters: **HDR** (low sun = black shadows next to bright slopes), **sparsity** (events fire on shadow edges and rims, which is where the hazards are) and **EMVS**, a well-known method that turns events plus *known camera poses* into semi-dense depth. That is exactly our "known trajectory" setting.
4. **Camera-for-elevation is less odd than it looks, at this altitude.** Active sensors measure elevation directly, but only up close. Flash lidar (ALHAT) works from ~1 km. Radar at 19 km has a beam footprint of 250–550 m, coarser than our 58 m pixels. Real landers use a **relay**: camera at altitude for coarse site selection (our task), then lidar near the ground (Chang'e-3: camera on approach, laser 3D imaging while hovering at ~100 m). The neuromorphic angle for the active stage is **single-photon (SPAD) lidar**, which is event-native (one timestamped event per photon) and already paired with SNNs in 2025–26 papers.
5. **Doable now:** our data already contains multi-view sets. **98.7 % of val frames share >50 % of their ground with at least one other val frame** (median: 5 such frames, under different suns). A geo-registered **fusion of per-frame predictions** can be tested on val in a few hours, without retraining. *Pitch:* a two-stage sensor concept, plus Akida 2 / TENNs for native spatio-temporal processing.

---

## 0. Where we stand, and what the data allows

**Current pipeline** ([1](1_task_and_data.md), [6](6_results.md)): one 256×256 intensity crop → 16×16 landability grid, Akida v1, stateless. No temporal information and no events.

**What `release_v4` contains** (measured, `train/` and `val/index.csv`):

- Frames are **not** descent sequences. Consecutive frame IDs are ~80–120 km apart, randomly placed in the tiles.
- But each frame carries `center_lat_deg`, `center_lon_deg`, `altitude_km`, `gsd_m_px`, sun angles and `pass_side`, so frames can be **geo-registered**.
- Frames overlap a lot (the organizers' README already notes this, as a leakage risk):

| split | frames | frame width | other frames with >50 % shared ground (median, p10–p90) | frames with ≥ 1 such partner | sun-elevation spread within a set (median) |
|---|---|---|---|---|---|
| train | 1,493 | 30.0 km | 4 (2–6) | 99.6 % | 11.1° |
| val | 386 | 29.9 km | 5 (2–7) | 98.7 % | 11.6° |

  Morning and evening passes mix, so partners are often lit from **opposite azimuths**.
- **Camera geometry:** $f = H/\text{GSD} \approx 19\,000/58 \approx 330$ px for a 512 px frame, i.e. a **~76° field of view**. A ground point near the frame edge is seen ~37° off nadir. Overlapping frames therefore have **real parallax**, not just a shift.
- `slope.npy` and `clear.npy` are 16×16 per crop (cell level), not per pixel. We have no dense elevation target in the release. SLDEM2015 itself is public if we ever want to render our own sequences.

---

## 1. Using the known trajectory: geometry from motion

### 1.1 Why it works (and how well)

Two nadir views at altitude $H$, separated by a baseline $B$, with GSD $g$ (so $f = H/g$ in pixels). A point at height $h$ above the reference plane shifts by an extra

$$
\delta d \;\approx\; \frac{f\,B\,h}{H^{2}} \;=\; \frac{B\,h}{H\,g}\quad\text{pixels}
$$

and, with a matching precision $\sigma_d$, the height precision is

$$
\sigma_h \;\approx\; \sigma_d\,\frac{H\,g}{B}.
$$

With $H = 19$ km, $g = 58$ m, $\sigma_d = 0.25$ px (the value JPL uses for its rotorcraft maps, [Schoppmann 2021]):

| baseline $B$ | $\delta d$ at $h=100$ m | $\delta d$ at $h=300$ m | $\sigma_h$ per pair |
|---|---|---|---|
| 5 km | 0.45 px | 1.4 px | 55 m |
| 10 km | 0.91 px | 2.7 px | 28 m |
| 15 km (≈ half a frame) | 1.4 px | 4.1 px | 18 m |
| *lander stereo pair, 2 m* | *0.0001 px* | *0.0005 px* | *useless* |

Compare this with what the label needs: a 7° slope over the 116 m baseline means

$$
\Delta h = 116\ \text{m}\cdot\tan 7^\circ \approx 14\ \text{m}.
$$

So at 19 km, **one stereo pair resolves crater rims and walls (hundreds of metres of relief), but not the 7° threshold itself**. Averaging $N$ views ($\sigma_h/\sqrt N$) and lower altitudes close the gap quickly, because at a fixed $B/H$, $\sigma_h \propto H\,g \propto H^2$. With $B/H = 0.3$: about 13 m at 5 km, 5 m at 2 km and 1.3 m at 500 m altitude.

**Consequence for the concept:** geometry from motion and shading-based slope are complementary. That combination is exactly what planetary mapping uses (section 1.3).

### 1.2 Prior art: motion stereo for landing

- **Johnson, Cheng & Matthies (2000), JPL.** *Machine Vision for Autonomous Small Body Navigation.* Feature tracking → 6-DoF motion → rectification → dense SAD stereo **between consecutive monocular descent images** → elevation map → slope and roughness hazard rules. The founding reference for "one camera plus motion is a stereo rig."
- **Schoppmann et al. (2021), JPL/ETH.** *Multi-Resolution Elevation Mapping and Safe Landing Site Detection* (Mars rotorcraft). VIO poses → dense stereo between frames → range images → **Laplacian-pyramid map with a per-cell Kalman update**:
  $$h_p \leftarrow \frac{h_p\,\sigma_i^2 + h_i\,\sigma_p^2}{\sigma_p^2+\sigma_i^2}.$$
  The landing site detector checks slope (coarse level), then roughness (fine level), then *map confidence*. This is the template for "fuse over the trajectory, decide with uncertainty."
- **Mars 2020 LVS + Safe Target Selection (Johnson et al.).** The *prior* hazard map comes from orbit (slope > 15°, relief); onboard, the camera does **map-relative localisation** (3.2 km → ~40 m error) and picks a safe target. Here the known trajectory/map is used for *where am I*, not *what is the terrain*.
- **Chang'e-3 (2013).** Coarse-to-fine **relay**: optical camera on approach for obstacles > ~1 m, then hovering at ~100 m with a laser 3D imager (30°×30°, 50×50 m footprint, ~4 cm accuracy after calibration) for obstacles > 20 cm [Mi et al. 2022].
- **SLIM (JAXA, 2024).** Image-based obstacle detection with the navigation camera at **~50 m**, run twice. Crater matching against orbital imagery for localisation.

### 1.3 Stereo + shading: multi-image shape-from-shading

- Kirk/USGS and TUM groups (Heipke et al.), *multi-image shape-from-shading*. Images of the same ground under different illumination and view are inverted jointly for heights and albedo.
- **Ames Stereo Pipeline** (Alexandrov & Beyer). Production tool: stereo DEM as the low-frequency prior, multi-view SfS to refine it; used for lunar south-pole DEMs.
- **Chen, Gläser, Willner, Oberst (2024)**, *ELunarDTMNet*. A CNN that takes an image **plus a coarse DTM** and outputs a high-resolution lunar DTM (≈2 m RMSE at 1.5 m resolution). It beats SfS across solar incidence angles. Learned shading-to-height is mature.

**Link to us:** our relighting ([5](5_relighting.md)) is already single-image photoclinometry. A sequence lets the *geometry* (parallax) fix what photoclinometry cannot: absolute relief scale, albedo vs. slope ambiguity and low-frequency drift. Section 6.8 of the relighting doc ("relief scale not pinned down") is exactly that gap.

### 1.4 Learning from video without depth labels

- **Monodepth2** (Godard et al., ICCV 2019) and **ManyDepth** (Watson et al., CVPR 2021). Self-supervised depth from monocular video: the network predicts depth, the known (or estimated) pose warps frame $t$ into frame $t{+}1$, and the photometric error is the loss. ManyDepth also feeds **several frames at test time** (a cost volume). On the Moon this works only along *one* descent: across passes the sun changes and the photometric loss breaks. The analogy is the warping trick, with poses given by the trajectory.
- **Tomita, Skinner & Ho (2021)**, *Bayesian Deep Learning for Segmentation for Autonomous Safe Planetary Landing*. A safety map **plus an uncertainty map** (MC-dropout), with uncertain pixels filtered out before selecting a site. This is the natural per-frame output for any temporal fusion: you fuse beliefs, not hard labels.

### 1.5 The cheap version: fuse hazard beliefs in a ground-fixed grid

No 3D reconstruction is needed for a first gain. Each frame's prediction $p_t(c)$ for ground cell $c$ is accumulated in log-odds (the occupancy-grid update of Moravec & Elfes):

$$
L(c) \;=\; \sum_{t \,:\, c \in \text{view}_t} w_t(c)\,\log\frac{p_t(c)}{1-p_t(c)}, \qquad \hat p(c) = \sigma\big(L(c)\big),
$$

with weights $w_t$ that can encode view quality (distance from the frame centre, which the 250 m clearance buffer makes important, sun elevation, model uncertainty). This runs **off-chip on the host** in microseconds, keeps the Akida model unchanged and uses the trajectory exactly as a real lander would: it knows where each frame looks. It is also testable today (section 5A).

---

## 2. Event streams

### 2.1 What an event camera would see in our scenario

A pixel fires when its log-brightness changes by a threshold $C$:

$$
\big|\log I(\mathbf x,t) - \log I(\mathbf x,t_{\text{last}})\big| \ge C .
$$

During a nadir descent with a static sun, brightness changes only because the scene **moves across the sensor**. To first order, $\partial_t \log I \approx -\nabla \log I \cdot \dot{\mathbf x}$, and for horizontal velocity $v$ the image motion is

$$
\dot{\mathbf x} \;=\; \frac{f\,v}{Z}, \qquad \frac{\delta \dot x}{\dot x} \approx \frac{h}{H}.
$$

Two consequences:

- **The motion field encodes depth.** Relief of $h$ changes the local flow by $h/H$ (1.6 % for a 300 m rim at 19 km). With known $v$ and $f$, estimating flow from events is estimating $Z$. This is the contrast-maximisation view of depth (Gallego et al. 2018).
- **It is slow at altitude.** With $f \approx 330$ px and $v = 0.5$–$1.7$ km/s: **9–30 px/s**. The µs timing of an event camera buys nothing here. What it does buy:
  - **HDR (~120 dB).** Low sun means black shadows beside bright sun-facing slopes. Our p99 normalisation and the AKD1000's 8-bit input are exactly where that range gets clipped (cf. relighting section 6.5, "overexposed regions stay overexposed").
  - **Sparsity.** Events fire on shadow boundaries, rims and albedo edges, i.e. on hazard evidence, and not on flat, uniform mare. That suits Akida's "zeros are free" execution.
  - **Native continuous multi-view.** The stream is a dense sequence of tiny baselines, which EMVS (below) integrates into depth.
- **Near the ground the timing does matter:** time-to-contact / divergence for the terminal phase.

### 2.2 Prior art

**Depth from events with known poses (closest to our idea)**
- **EMVS** (Rebecq, Gallego, Mueggler, Scaramuzza; BMVC 2016, IJCV 2018). *Event-based Multi-View Stereo: 3D reconstruction with an event camera in real time.* Events are back-projected as rays into a disparity-space volume using the **known camera trajectory**. Ray density peaks are the 3D edges. Semi-dense depth, CPU real time, no frames needed. *This is the textbook method for "known trajectory + events → elevation".*
- **Contrast maximisation** (Gallego, Rebecq, Scaramuzza; CVPR 2018). One framework for motion, depth and optical flow: warp events along a candidate motion/depth and maximise the sharpness of the resulting image.
- Learned depth from events: Zhu et al. (CVPR 2019, unsupervised flow + depth + ego-motion); Hidalgo-Carrió, Gehrig, Scaramuzza (3DV 2020, dense monocular depth from events).

**Events for landing (ESA ACT, Adelaide)**
- **Sikorski, Chin et al. (CVPRW AI4Space 2021).** *Event-based spacecraft landing using time-to-contact.*
- **McLeod, Chin et al. (ECCVW 2022).** *Globally optimal event-based divergence estimation for ventral landing.*
- **Azzalini, Blazquez, Hadjiivanov, Meoni, Izzo (ESA-GNC 2023).** *Generating a synthetic event-based vision dataset for navigation and landing.* 500 optimal lunar descent trajectories, PANGU renders → video-to-event emulator, with **motion-field ground truth**. The closest existing dataset to "event-based lunar descent"; worth checking availability for the pitch.
- **Izzo et al. (2022).** *Neuromorphic computing and sensing in space* (review): landing, TTC and radiation resilience of event sensors.

**Neuromorphic end-to-end precedents**
- **Paredes-Vallés et al. (Science Robotics 2024).** *Fully neuromorphic vision and control for autonomous drone flight.* Event camera → SNN optical flow on Loihi → control. Proof that an event-to-SNN-to-flow pipeline flies.
- **Rathinam, Lecomte, Reelsen, Lenz, von Arnim et al. (2026, arXiv:2604.04117).** Spacecraft pose from event cameras **on Akida** (our `tutorial/`; fortiss co-authors). It shows how events become Akida input: E2F, 2D histograms, LNES as dense frames.

**Flight heritage**
- **Falcon Neuro (USAFA/Western Sydney, ISS since 2022).** The first event sensors in orbit, including a **nadir camera** (73×55 km field, 320 m/px). The follow-up Falcon ODIN carries Prophesee Gen4 (1280×720).

**Not applicable but tempting:** EventPS (CVPR 2024) does photometric stereo with a *moving light* and an event camera. Our sun is static during a descent, so there are no illumination-change events. The multi-pass overlap in our dataset (different suns) is the frame-based analogue.

### 2.3 Caveat for any hackathon demo

Simulating events (v2e / ESIM / ICNS) from **one rendered frame translated in the image plane** gives events with **no parallax**. They are just $\operatorname{sign}(\nabla\log I\cdot\mathbf v)$, a directional log-gradient of the same image. That is still a fair test of *input representation and sun robustness*, but it is **not** evidence that events recover elevation. That needs re-rendering along a trajectory from the DEM (SLDEM2015 + Blender/CORTO, as the organizers did), or the ESA ACT dataset.

---

## 3. Other sensors: is there something better than a camera?

### 3.1 Comparison

| sensor | measures | useful from | resolution at 19 km | needs sun | event / SNN-native | heritage |
|---|---|---|---|---|---|---|
| **frame camera** (ours) | radiance → relief via shading / motion | orbit → touchdown | 58 m/px (our data) | yes | no (dense) | everywhere (LVS, SLIM, Chang'e) |
| **event camera** | log-radiance changes | orbit → touchdown | same optics | yes | **yes** | ISS (Falcon Neuro) |
| **flash lidar** | range image (3D directly) | ~1 km (ALHAT goal; 1.2 km tested) | n/a at 19 km; 14–82 cm/px at 1 km | **no** | no (dense ToF) | ALHAT tests; Chang'e 3D imager at ~100 m |
| **SPAD / Geiger-mode lidar** | photon time-of-flight | short-mid range (power-limited) | n/a at 19 km | **no** | **yes**: each photon is a timestamped event | lab / airborne; SNN demos 2025–26 |
| **Doppler lidar (NDL)** | velocity + range, 3 beams | km | not imaging | no | no | Intuitive Machines IM-1 (2024) |
| **mm-wave radar** | range, Doppler | ≫ 19 km | beam footprint 250–550 m (see below) | **no** | via spike encoding (SNN-FFT) | altimeters/velocimeters (Apollo, MSL); imaging only in studies |
| **stereo pair on lander** | disparity | < ~100 m | none (baseline 2 m) | yes | (event stereo exists) | rovers, not landers at altitude |

### 3.2 Radar: why it is not the elevation sensor at altitude (and when it is)

Angular resolution is diffraction-limited, $\theta \approx \lambda/D$. With a 30 cm aperture:

$$
\text{footprint} \approx \frac{\lambda}{D}\,H = \begin{cases} 545\ \text{m} & \text{Ka band, 35 GHz}\\ 247\ \text{m} & \text{W band, 77 GHz}\end{cases}\qquad (H = 19\ \text{km}),
$$

which is 4–10× coarser than our 58 m pixels, while *range* resolution $c/2\mathcal B$ is excellent (15 cm at 1 GHz bandwidth). The way out is **synthetic aperture**, i.e. using the **known trajectory** to synthesise a long antenna. That is your intuition in radar form. But SAR needs a **side-looking** geometry: nadir-looking SAR has left/right ambiguity and poor ground-range resolution right under the lander. Elevation needs InSAR (two antennas or repeat passes). Radar's real selling point is **no sun needed**, i.e. polar sites and permanently shadowed regions (Artemis south pole), where every optical method fails.

- **Foessel & Whittaker (iSAIRAS 2001).** *MMW-scanning radar for descent guidance and landing safeguard.* A descent terrain model from mm-wave radar; they note the beam width and range resolution limits themselves.
- **Neuromorphic radar:** there is no commercial "radar DVS", but radar processing as SNNs is active, and **at TUM**: **López-Randulfe, Duswald, Bing, Knoll (Frontiers in Neurorobotics 2021)**, *Spiking neural network for Fourier transform and object detection for automotive radar* (77 GHz FMCW, FFT + CFAR done by spiking neurons with analytically set weights). Level-crossing / delta encoding of the radar IF signal gives an event stream.

### 3.3 Lidar, and why SPAD lidar is the neuromorphic-native active sensor

Lidar is the industry answer for **fine** hazard detection: ALHAT's hazard detection mode runs from ~1 km to touchdown at 30 Hz, aiming at 30 cm rocks. Its weakness is range (power ∝ $R^2$ to $R^4$), mass and power, so it does not do *our* task at 19 km.

**Single-photon (Geiger-mode SPAD) lidar** outputs *one timestamped event per detected photon*, the active-sensor twin of an event camera:
- **Vicente Sola, Aquilina, Kirkland, Lyons (Communications Engineering 2026).** *Single photon event-driven 3D imaging (SPEDI).* A spiking CNN reconstructs depth **directly from photon arrival times**, asynchronously, with a first depth estimate after ~4,000 photons.
- **Lin, Bruschini, Charbon (EPFL, 2025).** *Transporter*: a SPAD imager with **on-chip spike encoders** feeding an SNN instead of TDC histograms.
- **Rodríguez-Martínez & Pérez del Pulgar (2025).** *Fast vision in the dark: a case for single-photon imaging in planetary navigation.* Passive SPAD imaging for extreme lunar lighting (polar, dawn/dusk).

### 3.4 Verdict on "camera for elevation is unintuitive"

- **At 19 km and ~1 km cells, the passive camera is the right primary sensor.** Nothing active resolves 58 m from there at lander mass and power. Elevation from a camera is indirect, but the motion (parallax) and shading routes are physically grounded, and a sequence makes the parallax route available.
- **Close to the ground, elevation sensors win.** The honest concept is a **relay**, as on Chang'e-3: camera (frames + events) for coarse site selection at altitude, then SPAD lidar, event-native and SNN-processable, for fine HDA below ~1 km. Radar is the backup where there is no sun.

---

## 4. A framing point for the pitch (be ready for this question)

Our label comes from **SLDEM2015 at 59 m**, an *orbital* DEM. For hazards at this scale, a real mission would already have the map from orbit (Mars 2020 did exactly that: orbital hazard map + onboard localisation). The value of onboard sensing at this scale is therefore:
- (a) independence from a prior map (new sites, map errors, poorly imaged polar terrain);
- (b) the **first stage of a relay** that continues to scales orbital data cannot resolve (SLIM at 50 m, Chang'e at 100 m);
- (c) doing it at ~1 W on neuromorphic hardware.

A sequence-based concept strengthens (a) and (b). It is the same pipeline, refined continuously as the lander descends and the GSD shrinks.

---

## 5. What we can do with it, ranked by effort

### A. Multi-frame fusion on val (hours, no retraining): **recommended now**
1. For each val crop, compute ground coordinates of its 16×16 cells from `center_lat/lon`, quadrant, GSD (nadir, roll 0 in val; the parallax of a few px is ≪ the 16 px cell).
2. Run `big_relight` on all val crops (we have the predictions path in `evaluate.py`).
3. Fuse into a ground grid with the log-odds rule of 1.5. Weight by distance to the frame edge (the 250 m clearance buffer makes edge cells unreliable) and optionally by sun elevation.
4. Score AUC per original cell after fusion vs. single frame, on plain val *and* in the robustness evaluation (rotated val, lighting sweep).

*Expected:* a gain mainly on edge cells and low-sun frames, plus an uncertainty map for free. *Story:* "what one frame cannot see, the trajectory sees."

### B. Early fusion on Akida v1 (a day, retraining)
The v1 `InputConvolutional` layer accepts **1 or 3 channels**. Options:
- (i) three registered frames of the same ground (warped onto the current view) as RGB-like channels;
- (ii) intensity + ON + OFF event histograms.

Both are v1-compatible with no skip connections and give the network multi-view or event evidence inside the chip.

### C. Event representation of the existing data (half a day; robustness test only)
Generate pseudo-events by translating frames in v2e/ESIM, or directly as thresholded $\nabla\log I\cdot\mathbf v$ (section 2.3). Train on 2DHist/LNES inputs as in the tutorial and run the lighting sweep from `stress.py`. Hypothesis: the log-domain edge representation is less sensitive to sun elevation than p99-normalised intensity. **Not** an elevation claim.

### D. Pitch / future work
- Two-stage relay: camera + event camera at altitude (this model, temporally fused), then SPAD lidar + SNN near the ground. Radar as the no-sun backup for polar sites.
- **Akida 2 / TENNs-PLEIADES** (BrainChip 2024): temporal convolution kernels for event streams, fully supported on Akida 2.0 IP. This is the native way to process sequences on-chip, which v1 cannot do.
- EMVS-style depth from events along the trajectory, fused with the shading-based hazard network (geometry + photometry).

### Open question for the organizers
Is the test `index.csv` (with lat/lon/altitude) available to participants, and would **host-side fusion across overlapping test frames** count as a legitimate part of the system (it is what a real lander would do), or must every output come from a single crop on the chip? **Do not use A on test without asking.**

---

## References

**Motion stereo, mapping, landing systems**
- Johnson, Cheng, Matthies (2000). *Machine Vision for Autonomous Small Body Navigation.* IEEE Aerospace Conf. [pdf](https://robotics.jpl.nasa.gov/media/documents/aejAEROCONF2000.pdf)
- Schoppmann et al. (2021). *Multi-Resolution Elevation Mapping and Safe Landing Site Detection with Applications to Planetary Rotorcraft.* IROS / [arXiv:2111.06271](https://arxiv.org/abs/2111.06271)
- Johnson et al. (2021). *Mars 2020 Lander Vision System / Safe Target Selection* (LSIC talk). [pdf](https://lsic.jhuapl.edu/uploadedDocs/presentations/764-1.09_Johnson_20210302_LuNaMaps_LVS_v0.pdf)
- Mi et al. (2022). *Fast Positioning Model and Systematic Error Calibration of Chang'E-3 Obstacle Avoidance Lidar for Soft Landing.* Sensors 22(19):7366. [link](https://www.mdpi.com/1424-8220/22/19/7366)
- JAXA (2024). *SLIM landing results* (press material). [pdf](https://global.jaxa.jp/press/2024/01/file/jaxa_doc01_20240125_e.pdf)
- Roback, Bulyshev, Amzajerdian, Reisse (2010). *Helicopter flight test of 3-D imaging flash lidar technology for safe, autonomous, and precise planetary landing* (ALHAT). [NTRS](https://ntrs.nasa.gov/api/citations/20130013472/downloads/20130013472.pdf)
- Tomita, Skinner, Ho (2021). *Bayesian Deep Learning for Segmentation for Autonomous Safe Planetary Landing.* [arXiv:2102.10545](https://arxiv.org/abs/2102.10545)

**Shading + stereo, learned DTMs**
- Kirk et al. / Heipke et al. *Multi-image shape-from-shading for planetary topography.* [USGS](https://pubs.usgs.gov/publication/70028343), [ISPRS](https://www.isprs.org/proceedings/XXXV/congress/comm4/papers/458.pdf)
- Ames Stereo Pipeline (Alexandrov, Beyer et al.): stereo + multi-view SfS. [docs](https://stereopipeline.readthedocs.io/)
- Chen, Gläser, Willner, Oberst (2024). *High-fidelity lunar topographic reconstruction … using deep learning* (ELunarDTMNet). [arXiv:2601.09468](https://www.arxiv.org/pdf/2601.09468)
- Godard et al. (ICCV 2019), *Monodepth2*; Watson et al. (CVPR 2021), *ManyDepth*: self-supervised depth from video.

**Event cameras**
- Rebecq, Gallego, Mueggler, Scaramuzza (2018). *EMVS: Event-Based Multi-View Stereo.* IJCV. [pdf](https://research-collection.ethz.ch/bitstream/handle/20.500.11850/211919/2/s11263-017-1050-6.pdf)
- Gallego, Rebecq, Scaramuzza (2018). *A Unifying Contrast Maximization Framework for Event Cameras.* CVPR. [arXiv:1804.01306](https://arxiv.org/abs/1804.01306)
- Azzalini, Blazquez, Hadjiivanov, Meoni, Izzo (2023). *On the Generation of a Synthetic Event-Based Vision Dataset for Navigation and Landing.* ESA-GNC. [arXiv:2308.00394](https://arxiv.org/abs/2308.00394); [ESA ACT project](https://esa.int/gsp/ACT/projects/eventful_landings)
- Sikorski et al. (2021). *Event-Based Spacecraft Landing Using Time-To-Contact.* CVPRW AI4Space. [CVF](https://openaccess.thecvf.com/content/CVPR2021W/AI4Space/html/Sikorski_Event-Based_Spacecraft_Landing_Using_Time-To-Contact_CVPRW_2021_paper.html)
- McLeod et al. (2022). *Globally Optimal Event-Based Divergence Estimation for Ventral Landing.* ECCVW. [arXiv:2209.13168](https://arxiv.org/abs/2209.13168)
- Izzo, Hadjiivanov, Dold, Meoni, Blazquez (2022). *Neuromorphic Computing and Sensing in Space.* [arXiv:2212.05236](https://arxiv.org/abs/2212.05236)
- Paredes-Vallés et al. (2024). *Fully neuromorphic vision and control for autonomous drone flight.* Science Robotics. [arXiv:2303.08778](https://arxiv.org/abs/2303.08778)
- Rathinam, Lecomte, Reelsen, Lenz, von Arnim, Aouada (2026). *Efficient Onboard Spacecraft Pose Estimation with Event Cameras and Neuromorphic Hardware.* arXiv:2604.04117 (in `tutorial/`)
- Yu et al. (2024). *EventPS: Real-Time Photometric Stereo Using an Event Camera.* CVPR. [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Yu_EventPS_Real-Time_Photometric_Stereo_Using_an_Event_Camera_CVPR_2024_paper.html)
- McHarg et al. (2024). *Falcon Neuro space-based observations of lightning using event-based sensors.* Frontiers in Remote Sensing. [pdf](https://www.frontiersin.org/journals/remote-sensing/articles/10.3389/frsen.2024.1436898/pdf)
- Muglikar et al. (2021). *ESL: Event-based Structured Light.* 3DV. [pdf](https://rpg.ifi.uzh.ch/docs/3DV21_Muglikar_ESL.pdf)

**Radar, lidar, single-photon**
- Foessel, Whittaker (2001). *MMW-Scanning Radar for Descent Guidance and Landing Safeguard.* iSAIRAS. [CMU RI](https://ri.cmu.edu/?p=8248)
- López-Randulfe, Duswald, Bing, Knoll (2021). *Spiking Neural Network for Fourier Transform and Object Detection for Automotive Radar.* Frontiers in Neurorobotics. [link](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2021.688344/full)
- Vicente Sola, Aquilina, Kirkland, Lyons (2026). *Single photon event-driven 3D imaging.* Communications Engineering 5:2. [pdf](https://strathprints.strath.ac.uk/95067/7/Vicente-Sola-etal-CE-2025-Single-photon-event-driven-3D-imaging.pdf)
- Lin, Bruschini, Charbon (2025). *Transporter: A 128×4 SPAD Imager with On-chip Encoder for Spiking Neural Network-based Processing.* [arXiv:2511.05241](https://arxiv.org/abs/2511.05241)
- Rodríguez-Martínez, Pérez del Pulgar (2025). *Fast Vision in the Dark: A Case for Single-Photon Imaging in Planetary Navigation.* [arXiv:2510.10597](https://arxiv.org/abs/2510.10597)
- NASA Navigation Doppler Lidar on IM-1. [NTRS](https://ntrs.nasa.gov/citations/20250008015)

**Neuromorphic hardware**
- BrainChip (2024). *TENNs-PLEIADES: Building Temporal Kernels with Orthogonal Polynomials* (Akida 2.0). [white paper](https://brainchip.com/white-papers-case-studies/tenns-pleiades-building-temporal-kernels-with-orthogonal-polynomials/)
