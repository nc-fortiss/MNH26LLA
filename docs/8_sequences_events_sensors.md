# 8 · Beyond single frames: the known orbit, event streams and other sensors (concept and literature review)

> **Answers:** our model judges one image at a time, but a spacecraft in a steady orbit knows its own trajectory and sees the same ground many times. What could it gain from that, from event cameras, or from sensors other than a camera? Which of these advantages only appear later, during the descent?
> **Read if:** you work on the concept or the pitch, or want to extend the pipeline beyond single frames.
> **Status:** 2026-10-08. Literature review plus a few numbers measured on `release_v4` (`index.csv`). No model has been trained on any of this.

## Summary

1. **Setting.** The task is hazard detection from a **steady low orbit** (~19 km above the terrain,
   nadir camera, ~58 m per pixel). The spacecraft's trajectory is known precisely, so every image can
   be placed on the ground, and the same terrain is seen repeatedly: within one pass from slightly
   different positions, and on later passes under a different sun.
2. **Geometry along one pass.** Two images taken seconds apart along the orbit form a stereo pair
   with a baseline of kilometres. That gives 1–4 px of parallax for crater rims and walls, enough to
   see large relief directly, but not the 7° slope threshold of our labels with a single pair.
3. **Lighting across passes is the stronger orbital advantage.** Passes days or weeks apart see the
   same ground under a different sun elevation and often from the opposite side. That allows
   **photometric stereo** and multi-image shape-from-shading, which recover slopes far better than
   one image. A descent can't do this: its sun doesn't move.
4. **The cheapest gain:** fuse the per-image predictions of all passes in one ground-fixed map. Our
   data already contains such repeat coverage: 98.7 % of the val frames share more than half of
   their ground with at least one other val frame, typically under a sun ~12° different.
5. **Event cameras** bring high dynamic range and sparse output in orbit, but their speed advantage
   is wasted: the ground moves only ~28 px/s across the sensor. Their timing (time to contact,
   divergence) only pays off during the **descent**.
6. **Other sensors from orbit:** laser altimeters measure height directly but only along sparse
   profiles; **synthetic aperture radar** is a natural orbital sensor (side-looking, uses the known
   orbit, works without sunlight in permanently shadowed regions). Imaging lidar and close-range
   radar only beat the camera near the ground, i.e. during the descent.

---

## 1. What the data offers (measured on `release_v4`)

- Every frame carries `center_lat_deg`, `center_lon_deg`, `altitude_km`, `gsd_m_px`, the sun angles
  and `pass_side`, so frames can be **placed on the ground**.
- Frames are not consecutive images of one pass: consecutive frame IDs are ~80–120 km apart. But
  frames of different passes **overlap a lot**:

| split | frames | frame width | other frames sharing > 50 % of the ground (median, p10–p90) | frames with ≥ 1 such partner | sun-elevation spread within a set (median) |
|---|---|---|---|---|---|
| train | 1,493 | 30.0 km | 4 (2–6) | 99.6 % | 11.1° |
| val | 386 | 29.9 km | 5 (2–7) | 98.7 % | 11.6° |

  Morning and evening passes mix, so partners are often lit from **opposite sides**.
- **Camera geometry:** f = H / GSD ≈ 19,000 m / 58 m ≈ 330 px for a 512 px frame, a **~76° field of
  view**. A point near the frame edge is seen ~37° off nadir, so overlapping frames show real
  parallax, not just a shift. (This assumes the renderer used a perspective camera, which the
  organizers' description suggests but doesn't state.)
- Labels exist per 16×16-pixel cell only; there is no dense elevation target in the release.

**Orbit numbers** (circular orbit 19.4 km above the mean radius): orbital speed 1.67 km/s, ground
speed 1.65 km/s, period 110 minutes. Between two orbits the Moon turns by ~1°, which moves the
ground track by ~31 km at the equator, about one frame width (less at higher latitudes). The sun
elevation at a given site changes by ~12° per day, so large lighting differences come from passes
days to weeks apart, as in the dataset's overlapping frames.

## 2. Geometry along one pass (motion stereo)

Two nadir images from altitude H, taken a baseline B apart along the track, with ground sampling g
(so f = H/g in pixels). A point at height h above the reference plane shifts by an extra

$$
\delta d \;\approx\; \frac{f\,B\,h}{H^{2}} \;=\; \frac{B\,h}{H\,g}\quad\text{pixels},
\qquad
\sigma_h \;\approx\; \sigma_d\,\frac{H\,g}{B}
$$

for a matching precision σ_d. With H = 19 km, g = 58 m, σ_d = 0.25 px:

| baseline B (time apart at 1.65 km/s) | δd at h = 100 m | δd at h = 300 m | σ_h per pair |
|---|---|---|---|
| 5 km (3 s) | 0.45 px | 1.4 px | 55 m |
| 10 km (6 s) | 0.91 px | 2.7 px | 28 m |
| 15 km (9 s, half a frame) | 1.4 px | 4.1 px | 18 m |

A 7° slope over the label's 116 m baseline is a height step of only 116 m · tan 7° ≈ 14 m. **One
along-track pair resolves crater rims and walls (hundreds of metres of relief), not the slope
threshold itself.** Averaging N pairs improves σ_h by √N; a lower orbit helps too, because at a
fixed B/H the error scales with the pixel size, i.e. with H (13 m at 5 km altitude, 5 m at 2 km).

**Prior art.** Johnson, Cheng & Matthies (2000) turned one moving camera into a stereo rig for
small-body navigation (feature tracking → motion → dense stereo → elevation → hazards). Schoppmann et
al. (2021) fuse such stereo over time with a per-cell Kalman filter and decide from slope, roughness
and *map confidence*: the template for "fuse along the trajectory, decide with uncertainty".

## 3. Lighting across passes (photometric stereo)

A single image only constrains the slope **along the sun direction** (the basis of our relighting,
[5_relighting.md](5_relighting.md)). Two or more images of the same ground under different suns,
ideally from different azimuths, constrain the **full surface normal**: that is photometric stereo
(Woodham 1980), and with a reflectance model and an elevation prior, multi-image shape-from-shading
(Kirk et al.; Lohse & Heipke; the Ames Stereo Pipeline uses it for lunar polar elevation models).

- In orbit this comes for free: the spacecraft revisits the site anyway, and the sun moves ~12° per
  day. Our dataset's overlapping frames are exactly such pairs (median 11.6° sun difference, often
  opposite sides).
- It also resolves what limits single-image methods: **albedo vs slope** (an albedo change looks
  the same under every sun, a slope doesn't) and the unknown relief scale
  ([5_relighting.md](5_relighting.md), sections 6.8–6.9).
- Learned versions exist: Chen et al. (ELunarDTMNet) predict lunar elevation from an image plus a
  coarse elevation model, robust across illumination.
- **A descent can't do this:** within minutes the sun doesn't move. Photometric stereo is an
  orbital advantage.

## 4. Fusing predictions over passes (cheapest gain)

No 3D reconstruction is needed for a first gain. Each image's prediction p_t(c) for a ground cell c
is accumulated in log-odds, as in occupancy-grid mapping (Moravec & Elfes):

$$
L(c) \;=\; \sum_{t \,:\, c \in \text{view}_t} w_t(c)\,\log\frac{p_t(c)}{1-p_t(c)}, \qquad \hat p(c) = \sigma\big(L(c)\big),
$$

with weights w_t for view quality (distance from the frame edge, sun elevation, model
uncertainty). It runs on the host in microseconds, keeps the Akida model unchanged, and uses the
known orbit exactly as an orbiter mapping a landing region would. Tomita, Skinner & Ho (2021) show
the matching per-image output: a safety map plus an uncertainty map, so beliefs are fused, not hard
labels.

## 5. Event cameras

A pixel fires an event when its log-brightness changes by a threshold C:
|log I(x,t) − log I(x,t_last)| ≥ C. With a static sun, brightness changes only because the ground
moves across the sensor, and relief h changes the local image motion by h/H (1.6 % for a 300 m
rim at 19 km): event motion encodes depth (Gallego et al. 2018, contrast maximization).

**In orbit:**
- Image motion is only **~28 px/s** (f ≈ 330 px, ground speed 1.65 km/s, 19 km). The microsecond
  timing of an event camera buys nothing here.
- What it does buy: **high dynamic range** (~120 dB; at low sun, black shadows sit next to bright
  slopes, exactly where our 8-bit, p99-normalized input clips) and **sparsity** (events fire on
  shadow edges and rims, i.e. on hazard evidence; flat mare stays silent, which suits Akida's
  event-driven execution).
- With the known orbit as camera poses, **EMVS** (Rebecq et al. 2018) turns events into
  semi-dense depth along the track: the event-based version of section 2.
- Flight heritage exists: Falcon Neuro carries event sensors on the ISS, including a nadir camera.

**During the descent** the timing advantage appears: time to contact and divergence for the
terminal phase (Sikorski et al. 2021; McLeod et al. 2022), and an event-based lunar landing dataset
with motion ground truth exists (Azzalini et al. 2023, ESA ACT). An end-to-end neuromorphic chain
(event camera → SNN optical flow → control) has flown a drone (Paredes-Vallés et al. 2024).

**Caveat for experiments:** simulating events by shifting one rendered image gives no parallax: the
events are just a directional gradient of the same image. That tests the input representation and
lighting robustness, not depth recovery.

## 6. Other sensors

| sensor | measures | from orbit (~19 km) | during descent | needs sun | event / spiking native |
|---|---|---|---|---|---|
| **frame camera** (this project) | radiance → relief via shading and motion | **yes**: 58 m per pixel, stereo along the track, photometric stereo across passes | yes, resolution improves as it descends | yes | no |
| **event camera** | log-radiance changes | HDR and sparsity; speed unused | **yes**: time to contact, divergence | yes | **yes** |
| **laser altimeter** (LOLA-type) | range along a few beams | direct height, but sparse profiles (LOLA: 5 spots, ~57 m apart along track, km-wide gaps across) | altimetry, velocity (Doppler lidar) | **no** | no |
| **imaging / flash lidar** | range image | no (power ∝ range² to range⁴) | **yes**, from ~1 km (ALHAT) to ~100 m (Chang'e-3) | **no** | no |
| **single-photon (SPAD) lidar** | photon time of flight, one event per photon | profiles only (photon-counting altimetry) | promising for close range | **no** | **yes** |
| **synthetic aperture radar** | backscatter, range | **yes**: side-looking, uses the known orbit as a synthetic antenna; works in permanent shadow (Mini-RF on LRO) | no (nadir geometry is ambiguous) | **no** | via spike encoding |

- **Real-aperture radar** at 19 km has a beam footprint of 250–550 m (30 cm antenna, 35–77 GHz),
  far coarser than our 58 m pixels. **SAR** solves this by moving along a known trajectory, which
  makes it a natural orbital sensor, and it is the only one here that sees into permanently
  shadowed regions, where every optical method fails.
- Spiking processing of radar exists (López-Randulfe et al. 2021, FFT and detection with spiking
  neurons on automotive radar); single-photon lidar is event-native and has been paired with
  spiking networks (Vicente Sola et al.; Lin, Bruschini, Charbon).

**Verdict:** from orbit, the passive camera is the right primary sensor: it resolves tens of metres
at low mass and power, and the known orbit adds stereo and multi-sun information on top. SAR
complements it where there is no sun. Active ranging sensors win only close to the ground, which
makes the realistic chain a **relay**: orbital camera (+ SAR) for site selection, then lidar and an
event camera for the final hazard check during the descent (as on Chang'e-3: camera on approach,
laser 3D imaging while hovering at ~100 m).

## 7. Framing for the pitch

Our labels come from an **orbital** elevation model (SLDEM2015, from LOLA and Kaguya). For a
well-mapped body, hazard maps at this scale already exist. The value of onboard detection from orbit
is therefore:
- **uncharted bodies and stale maps:** a spacecraft can select sites itself, without a
  ground-in-the-loop mapping campaign;
- **speed and autonomy:** a site decision within one pass, at ~1 W;
- **a first stage** that later stages refine during the descent.

## 8. What could be done with the existing data, by effort

**A. Multi-pass fusion on val (hours, no retraining).** Place each val crop's 16×16 cells on the
ground (frame centre, quadrant, GSD; roll 0 in val), run the model on all crops, fuse with the
log-odds rule of section 4 (weights: distance to the frame edge, sun elevation), and score the fused
map against the labels. Expected: gains on edge cells and low-sun images, plus an uncertainty map.

**B. Early fusion on Akida v1 (a day, retraining).** The v1 input layer accepts 3 channels: feed
two or three registered passes of the same ground under different suns as channels, a learned
form of photometric stereo inside the chip.

**C. Event representation (half a day, robustness only).** Thresholded log-gradient "events" as
input, scored on the lighting sweep: tests whether the log-domain representation is less
sensitive to sun elevation. Not an elevation claim (section 5, caveat).

**D. Concept and future work.** The orbital relay (camera + SAR, then lidar + event camera in
descent); Akida 2 with temporal kernels (TENNs) for event streams; EMVS along the orbit fused with
the shading-based network.

## References

**Motion stereo, mapping, landing systems**
- Johnson, Cheng, Matthies (2000). *Machine Vision for Autonomous Small Body Navigation.* IEEE Aerospace Conf. [pdf](https://robotics.jpl.nasa.gov/media/documents/aejAEROCONF2000.pdf)
- Schoppmann et al. (2021). *Multi-Resolution Elevation Mapping and Safe Landing Site Detection with Applications to Planetary Rotorcraft.* IROS / [arXiv:2111.06271](https://arxiv.org/abs/2111.06271)
- Mi et al. (2022). *Fast Positioning Model and Systematic Error Calibration of Chang'E-3 Obstacle Avoidance Lidar for Soft Landing.* Sensors 22(19):7366. [link](https://www.mdpi.com/1424-8220/22/19/7366)
- Roback, Bulyshev, Amzajerdian, Reisse (2010). *Helicopter flight test of 3-D imaging flash lidar technology for safe, autonomous, and precise planetary landing* (ALHAT). [NTRS](https://ntrs.nasa.gov/api/citations/20130013472/downloads/20130013472.pdf)
- Tomita, Skinner, Ho (2021). *Bayesian Deep Learning for Segmentation for Autonomous Safe Planetary Landing.* [arXiv:2102.10545](https://arxiv.org/abs/2102.10545)
- Moravec, Elfes (1985). *High resolution maps from wide angle sonar.* IEEE ICRA (occupancy grids).

**Shading, photometric stereo, learned elevation models**
- Woodham (1980). *Photometric method for determining surface orientation from multiple images.* Optical Engineering 19(1).
- Kirk et al. / Lohse & Heipke. *Multi-image shape-from-shading for planetary topography.* [USGS](https://pubs.usgs.gov/publication/70028343), [ISPRS](https://www.isprs.org/proceedings/XXXV/congress/comm4/papers/458.pdf)
- Ames Stereo Pipeline (Alexandrov, Beyer et al.): stereo + multi-view shape-from-shading. [docs](https://stereopipeline.readthedocs.io/)
- Chen, Gläser, Willner, Oberst. *High-fidelity lunar topographic reconstruction … using deep learning* (ELunarDTMNet). [arXiv:2601.09468](https://www.arxiv.org/pdf/2601.09468)

**Orbital sensors**
- Smith et al. (2010). *Initial observations from the Lunar Orbiter Laser Altimeter (LOLA).* Geophysical Research Letters 37.
- Nozette et al. (2010). *The Lunar Reconnaissance Orbiter Miniature Radio Frequency (Mini-RF) Technology Demonstration.* Space Science Reviews 150.

**Event cameras**
- Rebecq, Gallego, Mueggler, Scaramuzza (2018). *EMVS: Event-Based Multi-View Stereo.* IJCV. [pdf](https://research-collection.ethz.ch/bitstream/handle/20.500.11850/211919/2/s11263-017-1050-6.pdf)
- Gallego, Rebecq, Scaramuzza (2018). *A Unifying Contrast Maximization Framework for Event Cameras.* CVPR. [arXiv:1804.01306](https://arxiv.org/abs/1804.01306)
- Azzalini, Blazquez, Hadjiivanov, Meoni, Izzo (2023). *On the Generation of a Synthetic Event-Based Vision Dataset for Navigation and Landing.* ESA-GNC. [arXiv:2308.00394](https://arxiv.org/abs/2308.00394)
- Sikorski et al. (2021). *Event-Based Spacecraft Landing Using Time-To-Contact.* CVPRW AI4Space. [CVF](https://openaccess.thecvf.com/content/CVPR2021W/AI4Space/html/Sikorski_Event-Based_Spacecraft_Landing_Using_Time-To-Contact_CVPRW_2021_paper.html)
- McLeod et al. (2022). *Globally Optimal Event-Based Divergence Estimation for Ventral Landing.* ECCVW. [arXiv:2209.13168](https://arxiv.org/abs/2209.13168)
- Izzo, Hadjiivanov, Dold, Meoni, Blazquez (2022). *Neuromorphic Computing and Sensing in Space.* [arXiv:2212.05236](https://arxiv.org/abs/2212.05236)
- Paredes-Vallés et al. (2024). *Fully neuromorphic vision and control for autonomous drone flight.* Science Robotics. [arXiv:2303.08778](https://arxiv.org/abs/2303.08778)
- Rathinam, Lecomte, Reelsen, Lenz, von Arnim, Aouada. *Efficient Onboard Spacecraft Pose Estimation with Event Cameras and Neuromorphic Hardware.* arXiv:2604.04117 (in `tutorial/`)
- McHarg et al. (2024). *Falcon Neuro space-based observations of lightning using event-based sensors.* Frontiers in Remote Sensing. [pdf](https://www.frontiersin.org/journals/remote-sensing/articles/10.3389/frsen.2024.1436898/pdf)

**Radar, lidar, single-photon**
- López-Randulfe, Duswald, Bing, Knoll (2021). *Spiking Neural Network for Fourier Transform and Object Detection for Automotive Radar.* Frontiers in Neurorobotics. [link](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2021.688344/full)
- Vicente Sola, Aquilina, Kirkland, Lyons. *Single photon event-driven 3D imaging.* Communications Engineering. [pdf](https://strathprints.strath.ac.uk/95067/7/Vicente-Sola-etal-CE-2025-Single-photon-event-driven-3D-imaging.pdf)
- Lin, Bruschini, Charbon (2025). *Transporter: A 128×4 SPAD Imager with On-chip Encoder for Spiking Neural Network-based Processing.* [arXiv:2511.05241](https://arxiv.org/abs/2511.05241)

**Neuromorphic hardware**
- BrainChip (2024). *TENNs-PLEIADES: Building Temporal Kernels with Orthogonal Polynomials* (Akida 2.0). [white paper](https://brainchip.com/white-papers-case-studies/tenns-pleiades-building-temporal-kernels-with-orthogonal-polynomials/)
