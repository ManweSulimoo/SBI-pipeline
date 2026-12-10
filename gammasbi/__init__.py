"""
gammasbi -- Cross-correlation of gamma rays (Fermi-LAT) x galaxies, inferred by simulation (SBI).

Full pipeline:
    theta -> cosmo / halos (CCL) -> sky (GLASS: lognormal shells, discrete sources)
          -> instrument (Fermi: bands, PSF, exposure, foreground, resolved sources)
          -> analysis (masks, delta maps, NaMaster spectra) -> summaries
          -> inference (NPE, sbi library)
The analytical prediction mu(theta) of the spectra is in theory.
"""
__version__ = "1.0"
