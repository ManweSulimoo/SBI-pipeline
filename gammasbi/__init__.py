"""
gammasbi -- Corrélation croisée rayons gamma (Fermi-LAT) x galaxies, inférée par simulation (SBI).

Chaîne complète :
    theta -> cosmo / halos (CCL) -> sky (GLASS : couches lognormales, sources discrètes)
          -> instrument (Fermi : bandes, PSF, exposition, avant-plan, sources résolues)
          -> analysis (masques, cartes delta, spectres NaMaster) -> summaries
          -> inference (NPE, bibliothèque sbi)
La prédiction analytique mu(theta) des spectres est dans theory.
"""
__version__ = "1.0"
