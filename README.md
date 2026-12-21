# gammasbi: gamma rays × galaxies, inferred by simulation

This project measures the cross-correlation between the unresolved gamma-ray background seen by Fermi-LAT and the distribution of galaxies. From it, it infers, by simulation-based inference (SBI), both the cosmology and the population of gamma-ray sources.

The six inferred parameters, θ = (Ω_m, σ₈, log₁₀ M_min, α, b_g, A_fg):

- **Ω_m, σ₈**: the cosmology.
- **M_min, α**: the population of gamma-ray sources. Each halo of mass M > M_min emits L = (M / M_min)^α.
- **b_g**: the galaxy bias.
- **A_fg**: the amplitude of the galactic foreground, a nuisance parameter.

The code relies entirely on dedicated libraries:

- **CCL**: cosmology, halos, Limber spectra.
- **GLASS**: lognormal fields in shells.
- **healpy**: HEALPix sphere.
- **NaMaster**: spectra on the masked sky.
- **sbi**: neural posterior estimation.

## Layout

```
gammasbi/              the library
  config.py            all the constants (grids, prior, instrument)
  cosmo.py             cosmology (CCL), h units
  halos.py             halo mass function and bias (CCL, Tinker 2008/2010)
  theory.py            mu(theta): gamma kernel, Limber spectra, Poisson term
  sky.py               the simulated sky: GLASS shells, discrete sources, galaxies
  instrument.py        Fermi-LAT: bands, PSF, exposure, foreground, photons
  analysis.py          masks, delta maps, noise, NaMaster spectra, pixel distribution
  summaries.py         the full simulator theta -> summaries
  models.py            the compression network
  inference.py         NPE (sbi), variants, evaluation tools
  logging_utils.py     the log of the scripts: console and a file next to their outputs
scripts/
  generate.py          simulations in parallel, in resumable chunks
  train.py             training of the posteriors
  evaluate.py          information, calibration, contours
  latent.py            probes of the latent space, misspecification
notebooks/
  01_simulator.ipynb   one simulation step by step, and its validation against mu(theta)
  02_sbi.ipynb         reading the results of the SBI
tests/
  test_pipeline.py     consistency tests (pytest, ~20 s)
```

## Installation

```bash
conda env create -f environment.yml
conda activate gammasbi
pip install -e .
pytest tests/
```

Install everything from conda-forge, PyTorch included. On macOS, mixing the pip `torch` with the conda-forge libraries loads two copies of libomp ("OMP: Error #15"). On its first call, `healpy.pixwin` downloads a small file: an internet connection is therefore needed.

## Usage

```bash
python scripts/generate.py --n 10000 --out data/train --workers 16
python scripts/generate.py --n 1000  --out data/test  --workers 16 --seed 1
python scripts/generate.py --n 200   --out data/fid        --workers 16 --seed 2 --fixed
python scripts/generate.py --n 200   --out data/fid_bubble --workers 16 --seed 3 --fixed --fg bubble
python scripts/generate.py --n 200   --out data/fid_bright --workers 16 --seed 4 --fixed --fg bright_ps
python scripts/train.py --variant all
python scripts/evaluate.py
python scripts/latent.py
```

Each script logs its progress (date, level and source of each message) to the console and to a file next
to its outputs: `<out>.log` for `generate.py` (e.g. `data/train.log`), `results/<script>.log` for the others.

Then open `notebooks/02_sbi.ipynb`.

Cost measured on 1 core in the development environment:

- about 2 s of preparation per θ (CCL and GLASS);
- about 1.4 s for the sky, plus about 1 s for the instrument and the spectra;
- in total, about 5 s per simulation.

Of the order of 10⁴ simulations are needed, to be spread over all the cores. Training takes a few minutes on CPU.

For a single simulation:

```python
from gammasbi.summaries import Forward
from gammasbi.config import THETA_FID
out = Forward()(THETA_FID, seed=0)        # out["cl"] (21, 16), out["pdf"] (4, 6), out["aux"] (3,)
```

## The pipeline, and the choices that matter

**1. Theory (`theory.py`).** The gamma-ray background is treated as a biased tracer of matter.

- Its kernel is dI/dz, the intensity received per unit redshift.
- Its bias b_γ(z) is the mean of b(M) weighted by the flux.
- The 2-halo term is a Limber spectrum (`ccl.angular_cl`).
- The Poisson term of the sources is ∫dV n F² / I², flat in ℓ.

P(k) is linear, from Eisenstein & Hu; the halos follow Tinker 2008/2010.

**2. Sky (`sky.py`).** The sky uses two redshift grids.

- *Matter shells* (~200 Mpc/h). In each one, GLASS draws two correlated lognormal fields, one for the gamma-ray emitters and one for the galaxies, with spectra b² C_ℓ. Thinner, these shells would become too contrasted near us for a linear bias to make sense. One edge falls exactly on the boundary between the galaxy bins.
- *Flux sub-shells* (10 % of the distance each). The Poisson term is dominated by the nearby sources, whose flux varies quickly with distance. With only 4 slices, it would be underestimated by a factor of ~2; the sub-shells reproduce it to 1 %.
- *One field per tracer*, rather than 1 + b δ truncated at 0. The truncation is frequent for massive halos (b ≈ 3 to 6) and distorts their clustering by 5 to 15 %.
- *Discrete sources.* The rare halos, which carry the Poisson term, are drawn exactly by a Poisson process. The abundant and faint halos are drawn in their Gaussian limit, with the same mean and the same variance.

**3. Instrument (`instrument.py`).**

- 4 energy bands from 1 to 100 GeV; the photons follow an E^-2.3 spectrum.
- Energy-dependent PSF: θ₆₈ ≈ 0.8° at 1 GeV, 0.1° above 30 GeV.
- Anisotropic exposure.
- Galactic foreground: a known template, multiplied by a random part in ℓ⁻³.
- The 1500 brightest sources are "detected" (the equivalent of 4FGL), then masked.

**4. Analysis (`analysis.py`).**

- Mask |b| > 30° for all the maps. The gamma-ray maps also have a 1.5° hole around each resolved source; the galaxy maps do not.
- Why two masks: the resolved sources are in overdense regions. Masking these regions in the galaxy maps would lower their clustering by 3 to 11 %.
- The δ maps are normalised by their mean inside the mask.
- The foreground template is fitted, then subtracted.
- The photon and galaxy noise is estimated from the counts, then removed from the auto-spectra.
- This gives 21 NaMaster spectra per simulation, plus the distribution of the gamma-ray pixels.

**5. Inference (`inference.py`).** An MLP compresses the summaries into 16 numbers, then a Neural Spline Flow models p(θ | these 16 numbers). Both are trained together (NPE / VMIM). Four variants, with the same network, isolate two contributions: that of the galaxies (`joint` − `fermi`) and that of the information beyond the C_ℓ (`_pdf` − without).

**6. Evaluation (`scripts/`).**

- Bound on the mutual information, and paired gains between variants.
- Contraction, coverage, ranks (as in SBC), TARP.
- Linear probes of the latent space.
- Misspecification detection by Mahalanobis distance, on two out-of-model variants: foreground lobes ("bubble") and sources missed by the mask ("bright_ps").

## What has been checked

The tests (`pytest tests/`) check five things:

- the bands and the PSF are correctly normalised;
- the 21 theoretical spectra are finite;
- the Poisson term realised by the sub-shells equals the continuous calculation to within 2 %, with and without resolved sources;
- the simulated spectra equal the theory computed on the shells of the simulator to within 5 %, and this theory equals the continuous μ(θ) to within 3 %;
- the simulator is reproducible: the same θ and the same seed give the same summaries, galactic foreground included.

Notebook 01 compares the 21 measured spectra (masks, noise, NaMaster) with μ(θ). With a uniform foreground, the agreement is good. With the real foreground, γ×γ is contaminated at ℓ ≲ 70, while γ×galaxies is not.

## Known limitations

- **Approximate instrument.** Gaussian PSF instead of the King functions of the IRFs; analytical exposure instead of `gtexpcube2`; parametric foreground instead of `gll_iem`; simulated catalogue instead of 4FGL.
- **Simplified physics.**
  - A single population of sources, with a single spectrum.
  - Linear P(k), without a 1-halo term.
  - Limber.
  - Top-hat galaxy n(z).
- **Small deviations of the simulator.**
  - A deficit of about 2 % at the largest angles (ℓ < 40), probably related to the lognormal transformation at ℓ = 0, 1. This is an unverified hypothesis.
  - A slight excess, of about 1σ of the mean per band, on γ×γ of band 1, unexplained.
  - Both are small compared with cosmic variance.
- **Misspecification detection.** The "bubble" and "bright_ps" variants are not detected in the latent space, even with the 10⁴ training simulations: at the threshold of 5 % false alarms, the alarm rate over the 200 observations at the fiducial point is 0 % for "bubble" and 0 to 1 % for "bright_ps" across the 4 variants (0 % for the in-model "standard" observations: the threshold is the 95th percentile of the distance over the training simulations, whose θ spans the whole prior, whereas these observations all share the fiducial θ, near the centre of the prior). Yet they bias the posterior: averaged over 20 observations, its mean moves by +0.7 to +1.2 σ on A_fg for "bubble", and by +1.2 to +2.2 σ on Ω_m without the galaxies and +1.3 to +1.9 σ on A_fg with the galaxies for "bright_ps" (σ: standard deviation of the posterior), against at most 0.5 σ for "standard".

## Next steps

- **NRE variant** with `swyft`, to compare with NPE.
- **Network on the HEALPix maps themselves** (convolutions on the sphere, DeepSphere-style) instead of the summaries.
- **Real Fermi products** (IRFs, exposure, `gll_iem`, 4FGL-DR4) and a real galaxy catalogue.
- **Sequential NPE**, to concentrate the simulations near the observation.

## References

- CCL: Chisari et al. 2019, ApJS 242, 2
- GLASS: Tessore et al. 2023, OJAp 6, 11
- NaMaster: Alonso et al. 2019, MNRAS 484, 4127
- sbi: Tejero-Cantero et al. 2020, JOSS 5, 2505
- Neural Spline Flows: Durkan et al. 2019
- VMIM compression: Jeffrey, Alsing & Lanusse 2021, MNRAS 501, 954
- TARP: Lemos et al. 2023, ICML
- Halos: Tinker et al. 2008, ApJ 688, 709; Tinker et al. 2010, ApJ 724, 878
- Gamma-ray × galaxy cross-correlation: Xia et al. 2015, ApJS 217, 15; Ammazzalorso et al. 2020, PRL 124, 101102
