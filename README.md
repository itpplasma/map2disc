# Map2Disc

A python package to map arbitrary, simply connected 2D domains to the unit disc.
This package can be used to find boundary conforming coordinates, i.e. polar-like coordinates with a radius-like and an angle-like coordinate.
The algorithm relies on solving two Laplace-Dirichlet problems with a boundary integral method, provided by the [`pybie2d`](https://github.com/dbstein/pybie2d) library by David Stein.

## Installation

To install directly from GitLab use:
```bash
pip install git+ssh://git@gitlab.mpcdf.mpg.de:gvec-group/map2disc.git
```
or
```bash
pip install map2disc --index-url https://gitlab.mpcdf.mpg.de/api/v4/projects/10751/packages/pypi/simple
```

### Special dependencies
`map2disc` depends on [`pybie2d`](https://github.com/dbstein/pybie2d), which in turn depends on [`function_generator`](https://github.com/dbstein/function_generator), both of which are not available on PyPI as of this writing. They are configured to be automatically installed from their respective GitHub repositories.

## Getting Started
Several example notebooks are found [here](./examples/), e.g. a [Getting-Started Notebook](./examples/getting-started.ipynb).

## Developer's notes
* This repository uses `pre-commit` with `black` and `nb-clean`:
  * Simply run `pip install pre-commit` & `pre-commit install` and `black` will be automatically executed on every commit.

## Copyright

`map2disc` is being developed in the department for Numerical Methods in Plasma Physics under Prof. Eric Sonnendrücker at the Max Planck Institute for Plasma Physics by:

* Robert Babin (2024-)
* Florian Hindenlang (2024-)

`map2disc` is open sourced under the terms of the [MIT License](./LICENSE).

Copyright (c) 2024 map2disc developers, Max Planck Institute for Plasma Physics.
