# gammasbi : rayons gamma × galaxies, inférés par simulation

Ce projet mesure la corrélation croisée entre le fond gamma non résolu vu par Fermi-LAT et la distribution des galaxies. Il en infère, par inférence par simulation (SBI), à la fois la cosmologie et la population de sources gamma.

Les six paramètres inférés, θ = (Ω_m, σ₈, log₁₀ M_min, α, b_g, A_fg) :

- **Ω_m, σ₈** : la cosmologie.
- **M_min, α** : la population de sources gamma. Chaque halo de masse M > M_min émet L = (M / M_min)^α.
- **b_g** : le biais des galaxies.
- **A_fg** : l'amplitude de l'avant-plan galactique, un paramètre de nuisance.

Le code s'appuie entièrement sur des bibliothèques dédiées :

- **CCL** : cosmologie, halos, spectres de Limber.
- **GLASS** : champs lognormaux en couches.
- **healpy** : sphère HEALPix.
- **NaMaster** : spectres sur ciel masqué.
- **sbi** : estimation neuronale du posterior.

## Arborescence

```
gammasbi/              la bibliothèque
  config.py            toutes les constantes (grilles, prior, instrument)
  cosmo.py             cosmologie (CCL), unités h
  halos.py             fonction de masse et biais des halos (CCL, Tinker 2008/2010)
  theory.py            mu(theta) : noyau gamma, spectres de Limber, terme de Poisson
  sky.py               le ciel simulé : couches GLASS, sources discrètes, galaxies
  instrument.py        Fermi-LAT : bandes, PSF, exposition, avant-plan, photons
  analysis.py          masques, cartes delta, bruit, spectres NaMaster, distribution des pixels
  summaries.py         le simulateur complet theta -> résumés
  models.py            le réseau de compression
  inference.py         NPE (sbi), variantes, outils d'évaluation
scripts/
  generate.py          simulations en parallèle, par morceaux reprenables
  train.py             entraînement des posteriors
  evaluate.py          information, calibration, contours
  latent.py            sondes du latent, mauvaise spécification
notebooks/
  01_simulateur.ipynb  une simulation pas à pas, et sa validation contre mu(theta)
  02_sbi.ipynb         lecture des résultats de la SBI
tests/
  test_pipeline.py     tests de cohérence (pytest, ~20 s)
```

## Installation

```bash
conda env create -f environment.yml
conda activate gammasbi
pip install -e .
pytest tests/
```

Installez tout depuis conda-forge, PyTorch compris. Sur macOS, mélanger le `torch` de pip avec les bibliothèques de conda-forge charge deux copies de libomp (« OMP: Error #15 »). Au premier appel, `healpy.pixwin` télécharge un petit fichier : il faut donc être connecté.

## Utilisation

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

Ensuite, ouvrez `notebooks/02_sbi.ipynb`.

Coût mesuré sur 1 cœur dans l'environnement de développement :

- environ 2 s de préparation par θ (CCL et GLASS) ;
- environ 1,4 s pour le ciel, plus environ 1 s pour l'instrument et les spectres ;
- au total, environ 5 s par simulation.

Il faut compter de l'ordre de 10⁴ simulations, à répartir sur tous les cœurs. L'entraînement prend quelques minutes sur CPU.

Pour une seule simulation :

```python
from gammasbi.summaries import Forward
from gammasbi.config import THETA_FID
out = Forward()(THETA_FID, seed=0)        # out["cl"] (21, 16), out["pdf"] (4, 6), out["aux"] (3,)
```

## La chaîne, et les choix qui comptent

**1. Théorie (`theory.py`).** Le fond gamma est traité comme un traceur biaisé de la matière.

- Son noyau est dI/dz, l'intensité reçue par unité de redshift.
- Son biais b_γ(z) est la moyenne de b(M) pondérée par le flux.
- Le terme 2-halo est un spectre de Limber (`ccl.angular_cl`).
- Le terme de Poisson des sources vaut ∫dV n F² / I², plat en ℓ.

P(k) est linéaire, d'Eisenstein & Hu ; les halos suivent Tinker 2008/2010.

**2. Ciel (`sky.py`).** Le ciel utilise deux grilles en redshift.

- *Couches de matière* (~200 Mpc/h). Dans chacune, GLASS tire deux champs lognormaux corrélés, un pour les émetteurs gamma et un pour les galaxies, de spectres b² C_ℓ. Plus fines, ces couches deviendraient trop contrastées près de nous pour qu'un biais linéaire ait un sens. Un bord tombe exactement à la frontière des bins de galaxies.
- *Sous-couches de flux* (10 % de la distance chacune). Le terme de Poisson est dominé par les sources proches, dont le flux varie vite avec la distance. Avec seulement 4 tranches, il serait sous-estimé d'un facteur ~2 ; les sous-couches le reproduisent à 1 %.
- *Un champ par traceur*, plutôt que 1 + b δ tronqué à 0. La troncature est fréquente pour les halos massifs (b ≈ 3 à 6) et fausse leur agrégation de 5 à 15 %.
- *Sources discrètes.* Les halos rares, qui portent le terme de Poisson, sont tirés exactement par un processus de Poisson. Les halos abondants et faibles sont tirés dans leur limite gaussienne, avec la même moyenne et la même variance.

**3. Instrument (`instrument.py`).**

- 4 bandes d'énergie de 1 à 100 GeV ; les photons suivent un spectre E^-2.3.
- PSF dépendant de l'énergie : θ₆₈ ≈ 0,8° à 1 GeV, 0,1° au-delà de 30 GeV.
- Exposition anisotrope.
- Avant-plan galactique : un gabarit connu, multiplié par une partie aléatoire en ℓ⁻³.
- Les 1500 sources les plus brillantes sont « détectées » (l'équivalent de 4FGL), puis masquées.

**4. Analyse (`analysis.py`).**

- Masque |b| > 30° pour toutes les cartes. Les cartes gamma ont en plus un trou de 1,5° autour de chaque source résolue ; les cartes de galaxies n'en ont pas.
- Pourquoi deux masques : les sources résolues sont dans des régions surdenses. Masquer ces régions dans les cartes de galaxies baisserait leur agrégation de 3 à 11 %.
- Les cartes δ sont normalisées par leur moyenne dans le masque.
- Le gabarit d'avant-plan est ajusté puis soustrait.
- Le bruit de photons et de galaxies est estimé sur les comptages, puis retiré des auto-spectres.
- On obtient ainsi 21 spectres NaMaster par simulation, plus la distribution des pixels gamma.

**5. Inférence (`inference.py`).** Un MLP compresse les résumés en 16 nombres, puis un Neural Spline Flow modélise p(θ | ces 16 nombres). Les deux sont entraînés ensemble (NPE / VMIM). Quatre variantes, avec le même réseau, isolent deux apports : celui des galaxies (`joint` − `fermi`) et celui de l'information au-delà des C_ℓ (`_pdf` − sans).

**6. Évaluation (`scripts/`).**

- Borne de l'information mutuelle et gains appariés entre variantes.
- Contraction, couverture, rangs (comme en SBC), TARP.
- Sondes linéaires du latent.
- Détection de mauvaise spécification par distance de Mahalanobis, sur deux variantes hors modèle : des lobes d'avant-plan (« bubble ») et des sources oubliées par le masque (« bright_ps »).

## Ce qui a été vérifié

Les tests (`pytest tests/`) vérifient quatre choses :

- les bandes et la PSF sont bien normalisées ;
- les 21 spectres théoriques sont finis ;
- le terme de Poisson réalisé par les sous-couches égale le calcul continu à 2 % près, avec et sans sources résolues ;
- les spectres simulés égalent la théorie calculée sur les couches du simulateur à 5 % près, et cette théorie égale μ(θ) continu à 3 % près.

Le notebook 01 compare les 21 spectres mesurés (masques, bruit, NaMaster) à μ(θ). Avec un avant-plan uniforme, l'accord est bon. Avec l'avant-plan réel, γ×γ est contaminé à ℓ ≲ 70, tandis que γ×galaxies ne l'est pas.

## Limites connues

- **Instrument approché.** PSF gaussienne au lieu des fonctions de King des IRF ; exposition analytique au lieu de `gtexpcube2` ; avant-plan paramétrique au lieu de `gll_iem` ; catalogue simulé au lieu de 4FGL.
- **Physique simplifiée.**
  - Une seule population de sources, avec un seul spectre.
  - P(k) linéaire, sans terme 1-halo.
  - Limber.
  - n(z) des galaxies en créneau.
- **Petits écarts du simulateur.**
  - Un déficit d'environ 2 % aux plus grands angles (ℓ < 40), probablement lié à la transformation lognormale aux ℓ = 0, 1. C'est une hypothèse non vérifiée.
  - Un léger excès, d'environ 1σ de la moyenne par bande, sur γ×γ de la bande 1, non expliqué.
  - Les deux sont petits devant la variance cosmique.
- **Détection de mauvaise spécification.** Sur de petits jeux d'entraînement, les variantes « bubble » et « bright_ps » ne sont pas détectées dans le latent. Il reste à voir avec ~10⁴ simulations.

## Pistes

- **Variante NRE** avec `swyft`, pour comparer avec NPE.
- **Réseau sur les cartes HEALPix elles-mêmes** (convolutions sur la sphère, type DeepSphere) au lieu des résumés.
- **Vrais produits Fermi** (IRF, exposition, `gll_iem`, 4FGL-DR4) et vrai catalogue de galaxies.
- **NPE séquentielle**, pour concentrer les simulations près de l'observation.

## Références

- CCL : Chisari et al. 2019, ApJS 242, 2
- GLASS : Tessore et al. 2023, OJAp 6, 11
- NaMaster : Alonso et al. 2019, MNRAS 484, 4127
- sbi : Tejero-Cantero et al. 2020, JOSS 5, 2505
- Neural Spline Flows : Durkan et al. 2019
- Compression VMIM : Jeffrey, Alsing & Lanusse 2021, MNRAS 501, 954
- TARP : Lemos et al. 2023, ICML
- Halos : Tinker et al. 2008, ApJ 688, 709 ; Tinker et al. 2010, ApJ 724, 878
- Corrélation croisée gamma × galaxies : Xia et al. 2015, ApJS 217, 15 ; Ammazzalorso et al. 2020, PRL 124, 101102
