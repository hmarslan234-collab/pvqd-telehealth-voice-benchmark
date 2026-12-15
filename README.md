# PVQD Telehealth Voice Benchmark

Code, result tables and figures for the study **"Speech Foundation Models Versus AVQI for Dysphonia Severity: A Cross-Site Smartphone and Telehealth Benchmark"** (Ramzan HA, Ramzan S, Kalsoom T, Adnan M, et al., 2026; manuscript submitted to the *Journal of Voice*).

The benchmark asks three questions about automatic estimation of CAPE-V overall dysphonia severity:

1. Do speech foundation-model estimates agree with an expert panel more closely than the Acoustic Voice Quality Index (AVQI-3), cepstral peak prominence (CPPS) and a single expert?
2. Do the gains hold on an unseen clinical site, and does the input (whole recording or CAPE-V sentences) matter?
3. Do severity scores stay calibrated on noisy, smartphone, telephone and telehealth audio?

![Study framework](figures/fig1_framework.png)

## Main findings

| Finding | Evidence (values in `results/`) |
|---|---|
| On clean recordings, foundation-model embeddings estimate severity more accurately than AVQI-3 | Random 5×5 CV: HuBERT-Large (whole) r = 0.932, MAE = 6.9; AVQI-3 r = 0.813, MAE = 10.9 |
| Against a fair reference (mean of the other two experts), models agree with the panel more closely than a single expert | MAE 9.4 (WavLM-Large, sentences) vs 13.2 (single expert); 95 % CI of the difference excludes 0 for all three raters |
| Random splits overstate the gains; a fixed clinical index does not move | Leave-one-site-out: foundation models drop to r = 0.85–0.88; AVQI-3 stays at r = 0.807 |
| Whole recordings carry site information through differing task protocols | For 5 of 5 feature sets, whole recordings identify the site more easily and lose more on an unseen site than sentences |
| AVQI-3 and CPPS keep their ranking but lose their calibration under noise and reverberation | Unseen site, 20 dB noise: AVQI-3 bias +22.4 CAPE-V points; WavLM-Large −0.5 |
| WavLM-Large is the most robust model | Lower MAE than AVQI-3 in all 8 conditions (paired bootstrap, p < 0.05); telehealth chain MAE 11.8 vs 21.4 |
| Experts disagree most on near-normal voices | Inter-rater ICC(2,1) = 0.32 at site SJ vs 0.74–0.75 at the other sites |

## Data

The study uses the **Perceptual Voice Qualities Database (PVQD)**, version 4 (Walden PR, Mendeley Data, 2022, doi:[10.17632/9dz247gnyb.4](https://doi.org/10.17632/9dz247gnyb.4)), licensed CC BY 4.0. It holds 296 recordings, each with sustained vowels and the six CAPE-V sentences, rated by three experienced clinicians on CAPE-V and GRBAS in two sessions (a fourth rater rated 49 files).

The audio is **not** redistributed here. Download the dataset with **Download All** on its Mendeley Data page and place the zip in `pvqd_benchmark/raw/`.

Two data notes handled by the code:

* The rating sheets list `ST1001` and `ST2004`, while the audio files are `SJ1001` and `SJ2004`; every other recording from that site uses `SJ`, so the sheet entries are mapped to `SJ`.
* Site PT was recorded at 25 kHz and every other site at 44.1 kHz. All audio is converted to the same rates (16 kHz and 22.05 kHz) before any feature is computed.

## Installation

Python 3.10 or later. `ffmpeg` with `libopus` is needed for the two codec conditions (preinstalled on Google Colab).

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended for steps 6 and 10b (a Colab T4 is sufficient); every other step runs on CPU.

## Running the pipeline

All outputs go to the folder named by the environment variable `PVQD_ROOT` (default `./pvqd_benchmark`).

```bash
export PVQD_ROOT=$PWD/pvqd_benchmark        # holds raw/ with the PVQD zip
python scripts/01_inventory.py               # extract, list audio and rating sheets
python scripts/02_labels_reliability.py      # labels, rater reliability, matching, site check
python scripts/03_standardize_audio.py       # mono 16 kHz and 22.05 kHz copies
python scripts/04_task_map.py                # locate /a/, /i/ and the CAPE-V sentences
python scripts/05_clinical_measures.py       # AVQI-3, CPPS, HNR, jitter, shimmer (Praat)
python scripts/06_embeddings.py              # WavLM-Base+, WavLM-Large, HuBERT-Large, Whisper-small (GPU)
python scripts/07_egemaps.py                 # eGeMAPSv02 functionals
python scripts/08_main_experiment.py         # clean CV and leave-one-site-out results
python scripts/09_site_probe.py              # site decodability, per-site rater agreement
python scripts/10a_degradations.py           # 8 recording conditions (CPU, multi-core)
python scripts/10b_degraded_eval.py          # train clean, test degraded (GPU for embeddings)
python scripts/11_statistics.py              # fair human comparison, conformal, paired tests, Bland-Altman
python scripts/12_figures.py                 # Figures 2-6
python scripts/13_fig1_framework.py          # Figure 1 (framework, SVG + 1000-dpi PNG)
```

Figure 1 is written as SVG; the PNG copy is rendered with Playwright and Chromium (`pip install playwright && playwright install chromium`). Without Playwright the script still writes the SVG.

On Google Colab, mount Drive, set `os.environ["PVQD_ROOT"] = "/content/drive/MyDrive/pvqd_benchmark"`, and run each script with `!python scripts/<name>.py`. Every step that processes files saves its progress and skips finished work when it is run again.

Measured run times on Colab (T4 GPU, 2 CPU cores): step 6 about 9 minutes; step 10a about 30–45 minutes per condition; step 10b about 40 minutes of embedding plus a few minutes of evaluation; the other steps take seconds to a few minutes.

## Methods in brief

* **Reference standard:** CAPE-V overall severity, mean of raters 1–3 over both sessions. Human benchmark: each rater against the mean of the other two.
* **Task mapping:** a stretch of at least 1 s with a low median MFCC flux is a sustained vowel; F2 > 1900 Hz with F1 < 450 Hz labels it /i/; vowel runs longer than 5.5 s are split where F2 jumps by more than 600 Hz. Thresholds were set on files checked by listening.
* **AVQI v03.01:** voiced connected speech plus the middle ≤ 3 s of /a/, combined as `(4.152 − 0.177·CPPS − 0.006·HNR − 0.037·Shim + 0.941·ShdB + 0.01·Slope + 0.093·Tilt) × 2.8902`, computed with Parselmouth at 22.05 kHz.
* **Learned models:** ridge regression on eGeMAPS or on the mean and SD of one hidden layer; the layer and ridge penalty are chosen inside each training fold.
* **Protocols:** speaker-disjoint 5×5 cross-validation stratified by site and severity quartile, and leave-one-site-out.
* **Degradations:** pink noise (20 and 10 dB SNR), reverberation (RT60 0.5 s), a parametric smartphone microphone response, a narrowband telephone line, Opus at 12 kbit/s, and a combined telehealth chain. Seeds are fixed per file and condition.
* **Statistics:** Pearson and Spearman correlation, MAE, Lin's CCC, bias, Bland–Altman limits of agreement, ICC(2,1), split-conformal 90 % intervals, and paired bootstrap tests (2000 resamples).

## Repository contents

```
scripts/     pipeline (common.py and praat_measures.py hold shared code)
results/     values reported in the manuscript
figures/     Figures 1-6 of the manuscript (Figure 1 also as SVG)
```

`results/` holds the summary tables reported in the paper: `summary_clean.csv` (clean CV and leave-one-site-out), `deg_summary_loso.csv` and `deg_summary_cv.csv` (all conditions), `statistics_tables.csv` (fair human comparison, conformal coverage), `paired_tests_vs_avqi3.csv`, `bland_altman_loso.csv`, `site_probe.csv`, `reliability_and_sites.csv`, `avqi_shift_by_condition.csv` and `rater_reliability.json`. Running the pipeline writes the full per-recording predictions behind these tables to `$PVQD_ROOT/results/`.

## Limitations

The smartphone microphone condition is a parametric filter, not a measured device response, and the noise and room conditions are simulated. Task boundaries for degraded audio come from the clean recordings, which separates the effect of degradation from segmentation errors. PVQD has one recording per speaker and five sites of unequal size, so per-site results for small sites have wide uncertainty.

## Citation

If you use this code or the benchmark settings, please cite the article and the database:

* Ramzan HA, Ramzan S, Kalsoom T, Adnan M, et al. Speech foundation models versus AVQI for dysphonia severity: a cross-site smartphone and telehealth benchmark. *Journal of Voice* (submitted), 2026.
* Walden PR. Perceptual Voice Qualities Database (PVQD). Mendeley Data; 2022. Version 4. doi:10.17632/9dz247gnyb.4

## License

Code: MIT License (see `LICENSE`). Result tables and figures: CC BY 4.0. The PVQD audio and ratings remain under their own CC BY 4.0 license and must be obtained from Mendeley Data.
