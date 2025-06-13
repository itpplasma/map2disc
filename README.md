# map2disc

[![DOI](https://img.shields.io/badge/DOI-10.1088%2F1361--6587%2Fadaee6-blue)](https://dx.doi.org/10.1088/1361-6587/adaee6)
[![paper](https://img.shields.io/badge/paper-PPCF-ccddf6)](https://doi.org/10.1088/1361-6587/adaee6)
[![arXiv](https://img.shields.io/badge/arXiv-2411.04683-red)](https://doi.org/10.48550/arXiv.2411.04683)

[![License](https://img.shields.io/badge/license-MIT-green?logo=open-source-initiative)](./LICENSE.txt)
[![GitLab Release](https://img.shields.io/gitlab/v/release/gvec-group%2Fmap2disc?gitlab_url=https%3A%2F%2Fgitlab.mpcdf.mpg.de&logo=gitlab)](https://gitlab.mpcdf.mpg.de/gvec-group/map2disc/-/releases)

[![pre-commit](https://img.shields.io/badge/pre--commit-gray?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A python package for mapping arbitrary, simply connected 2D domains to the unit disk and discretization using Zernike polynomials.

This package can be used to find boundary conforming coordinates, i.e. polar-like coordinates with a radius-like and an angle-like coordinate.
The algorithm relies on solving two Laplace-Dirichlet problems with a boundary integral method, provided by the [`pybie2d`](https://github.com/dbstein/pybie2d) library by David Stein.
In addition the `zernike` module provides classes to describe and evaluate Zernike polynomials which are used to discretize the mapping.

## Installation
To install the latest release of `map2disc` you can install from the GitLab package repository with:
```bash
pip install map2disc --index-url https://gitlab.mpcdf.mpg.de/api/v4/projects/10751/packages/pypi/simple
```
or directly the latest commit from GitLab with:
```bash
pip install git+ssh://git@gitlab.mpcdf.mpg.de:gvec-group/map2disc.git
```

### Special dependencies
`map2disc` depends on [`pybie2d`](https://github.com/dbstein/pybie2d), which in turn depends on [`function_generator`](https://github.com/dbstein/function_generator), both of which are not available on PyPI as of this writing. They are configured to be automatically installed from their respective GitHub repositories. This also prevents `map2disc` to be published on PyPI.

## Getting Started
Several example notebooks are found [here](./examples/), e.g. a [Getting-Started Notebook](./examples/getting-started.ipynb).

If you encounter bugs or question you can raise an [issue](https://gitlab.mpcdf.mpg.de/gvec-group/map2disc/-/issues).

## Citing `map2disc`
The theoretical packground of `map2disc` is published in [PPCF](https://doi.org/10.1088/1361-6587/adaee6) (also as [arXiv](https://doi.org/10.48550/arXiv.2411.04683)).
If you use `map2disc` in a scientific publication please cite it:
> Robert Babin *et al* 2025 *Plasma Phys. Control. Fusion* **67** 035005
```bibtex
@article{Babin_2025,
  author = {Babin, Robert and Hindenlang, Florian and Maj, Omar and Köberl, Robert},
  title = {Construction of an invertible mapping to boundary conforming coordinates for arbitrarily shaped toroidal domains},
  journal = {Plasma Physics and Controlled Fusion},
  publisher = {IOP Publishing},
  year = {2025},
  month = {feb},
  volume = {67},
  number = {3},
  pages = {035005},
  doi = {10.1088/1361-6587/adaee6},
  url = {https://dx.doi.org/10.1088/1361-6587/adaee6}
}
```

## Developer's notes
* This project uses `pre-commit` with `ruff` and `nb-clean`:
  * Simply run `pip install pre-commit` & `pre-commit install` and `ruff` will be automatically executed on every commit.
  * The configuration for `pre-commit` is in `.pre-commit-config.yaml`. Options for `ruff` can be specified in `pyproject.toml`.
* New features should be developed on a *feature branch* and merged into `main` using *merge request*.
  * Prefer git *merge* instead of *rebase* to keep the feature branch up to date with `main`.
* Features should be tested using `pytest`. See the `tests/` directory.
  * These tests are automatically run in a CI-pipeline. See `.gitlab-ci.yaml`.


## Contributors
`map2disc` is being developed in the department for Numerical Methods in Plasma Physics under Prof. Eric Sonnendrücker at the Max Planck Institute for Plasma Physics by:

* Robert Babin (2024-)
* Florian Hindenlang (2024-)

## Acknowledgements
The developers would like to thank our colleageus at the [Numerical Methods in Plasma Physics](https://www.ipp.mpg.de/ippcms/eng/for/bereiche/numerik) division at IPP Garching for the insightful discussions, in particular Omar Maj, Robert Köberl, Alexander Hoffmann, Martin Campos Pinto and Eric Sonnendrücker for their contributions to the theory.

We would also greatly thank David Stein from Flatiron Institute, New York, for providing the [`pyBIE2D`](https://github.com/dbstein/pybie2d) python package, a fast, open-source python-based implementation of a 2D boundary integral solver, based on Alex Barnett's package [`BIE2D`](https://github.com/ahbarnett/BIE2D) written for matlab. The availability and simplicity of `pyBIE2D` made this project possible in the first place and allowed us to focus our implementation effort within the `map2disc` python package on the discrete approximations of the mapping.

This work has been carried out within the framework of the EUROfusion Consortium, funded by the European Union via the Euratom Research and Training Programme (Grant Agreement No 101052200 — EUROfusion). Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Commission. Neither the European Union nor the European Commission can be held responsible for them.

## License & Copyright
`map2disc` is open sourced under the terms of the [MIT License](./LICENSE).

Copyright (c) 2024 map2disc developers, Max Planck Institute for Plasma Physics.
