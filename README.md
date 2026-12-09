![supereeg logo](images/supereeg.png)

<h2>Overview</h2>

[supereeg](https://github.com/ContextLab/supereeg) (name inspired by Robert Sawyer's [The Terminal Experiment](https://en.wikipedia.org/wiki/The_Terminal_Experiment)) is a (fictional) tool for recording the electrical activities of every neuron in the living human brain.  Our approach is somewhat less ambitious, but (we think) still "super" cool: obtain high spatiotemporal estimates of activity patterns throughout the brain using data from a small(ish) number of  [implanted electrodes](https://en.wikipedia.org/wiki/Electrocorticography).  The toolbox is designed to analyze ECoG (electrocorticographic) data, e.g. from epilepsy patients undergoing pre-surgical evaluation.

The way the technique works is to leverage data from different patients' brains (who had electrodes implanted in different locations) to learn a "correlation model" that describes how activity patterns at different locations throughout the brain relate.  Given this model, along with data from a sparse set of locations, we use Gaussian process regression to "fill in" what the patients' brains were "most probably" doing when those recordings were taken.  Details on our approach may be found in [this paper](https://doi.org/10.1093/cercor/bhaa115).  You may also be interested in watching [this talk](https://www.youtube.com/watch?v=t6snLszEneA&feature=youtu.be&t=35).

Although our toolbox is designed with ECoG data in mind, in theory this tool could be applied to a very general set of applications.  The general problem we solve is: given known (correlational) structure of a large number of "features," and given that (at any one time) you only observe some of those features, how much can you infer about what the remaining features are doing?

Toolbox documentation, including a full API specification, tutorials, and gallery of examples may be found [here](https://supereeg.readthedocs.io/) on our readthedocs page.

<h2>Installation</h2>

<h3>Recommended way of installing the toolbox</h3>

You may install the latest stable version of our toolbox using [pip](https://pypi.org/project/pip/):

`pip install supereeg`

or if you have a previous version already installed:

`pip install --upgrade supereeg`

supereeg requires Python 3.10 or later.

<h3>Dangerous/hacker/developer way of installing the toolbox (use caution!)</h3>
To install the latest (bleeding edge) version directly from this repository use:

`pip install --upgrade git+https://github.com/ContextLab/supereeg.git`

<h3>Optional dependencies</h3>

Some features use packages that are not installed with the toolbox.  They are installed automatically the first time a feature needs them, or you may install them yourself as "extras":

- `pip install "supereeg[gpu]"`: [PyTorch](https://pytorch.org/), for GPU acceleration
- `pip install "supereeg[hypertools]"`: [hypertools](https://github.com/ContextLab/hypertools), for plotting more than 10,000 locations
- `pip install "supereeg[brain3d]"`: [htfa](https://github.com/ContextLab/htfa) with its `brain3d` extra, for 3D renderings of locations and correlations (`plot_network`)

To switch off the automatic installation, call `se.set_autoinstall(False)` or set the environment variable `SUPEREEG_AUTO_INSTALL` to `0`.  A missing package then raises an `ImportError` that names the `pip` command to run.

<h3>GPU acceleration</h3>

NVIDIA GPUs (CUDA) and Apple silicon GPUs (MPS) are supported, through [PyTorch](https://pytorch.org/).  Building a model sums every patient's blurred correlation matrix with one set of matrix products; with a GPU, those products and the logarithms over the locations x locations matrix run on the GPU.  Times to build a model from 10 simulated patients with 80 electrodes each (`scripts/benchmark_model_building.py`):

| Model locations | CPU (numpy, 64 cores) | NVIDIA RTX A6000 (CUDA) |
|-|-|-|
| 1,000 | 0.3 s | 0.4 s |
| 3,000 | 1.9 s | 0.6 s |
| 6,000 | 4.4 s | 1.7 s |
| 10,000 | 11.9 s | 4.4 s |
| 15,000 | 23.4 s | 9.9 s |

On an Apple silicon laptop, a 3,000-location model took 0.37 s with numpy and 0.17 s on the GPU (MPS).  Results agree between backends to about 1e-14 on CUDA (float64) and 1e-5 on MPS (float32).

To enable GPU acceleration for building models, pass `gpu=True` to `se.Model`.  PyTorch is installed the first time it is needed (or install it yourself with `pip install "supereeg[gpu]"`).  If no GPU is available, a warning is given and the CPU is used.

<h3>One time setup</h3>

1. Install Docker on your computer using the appropriate guide below:
    - [OSX](https://docs.docker.com/desktop/setup/install/mac-install/)
    - [Windows](https://docs.docker.com/desktop/setup/install/windows-install/)
    - [Ubuntu](https://docs.docker.com/engine/install/ubuntu/)
    - [Debian](https://docs.docker.com/engine/install/debian/)
2. Launch Docker and adjust the preferences to allocate sufficient resources (e.g. > 4GB RAM)
3. Build the docker image: download (or clone) this repository, open a terminal in its top folder, and enter `docker build -f docker/Dockerfile -t supereeg .`
4. Use the image to create a new container
    - The command below will create a new container that will map your computer's `Desktop` to `/mnt` within the container, so that location is shared between your host OS and the container. Feel free to change `Desktop` to whatever folder you prefer to share instead, but make sure to provide the full path. The command will also share port `8888` with your host computer so any jupyter notebooks launched from *within* the container will be accessible at `localhost:8888` in your web browser
    - `docker run -it -p 8888:8888 --name supereeg -v ~/Desktop:/mnt supereeg`
    - You should now see the `root@` prefix in your terminal, if so you've successfully created a container and are running a shell from *inside*!
5. To launch Jupyter: `jupyter notebook --no-browser --ip=0.0.0.0 --allow-root`
6. (Optional) Connect Docker to [PyCharm](https://www.jetbrains.com/help/pycharm/using-docker-as-a-remote-interpreter.html) or another IDE


<h3>Using the container after setup</h3>

1. You can always fire up the container by typing the following into a terminal
    - `docker start supereeg && docker attach supereeg`
    - When you see the `root@` prefix, letting you know you're inside the container
2. Close a running container with `ctrl + d` from the same terminal you used to launch the container, or `docker stop supereeg` from any other terminal

<h2>Requirements</h2>

The toolbox is tested on Linux, macOS and Windows, with Python 3.10 through 3.14.

Dependencies: python 3.10 or later, and the packages listed under `dependencies` in [pyproject.toml](pyproject.toml), which pip installs for you.  The optional dependencies are described above; `pytest` is needed for development.

<h2>Citing</h2>

We wrote a paper about supereeg, which you can read [here](https://doi.org/10.1093/cercor/bhaa115).  The paper provides full details about the approach along with some performance tests on a large ECoG dataset.  If you use this toolbox or wish to cite us, please use the following citation:

`Lucy L W Owen, Tudor A Muntianu, Andrew C Heusser, Patrick M Daly, Katherine W Scangos, Jeremy R Manning (2020) A Gaussian Process Model of Human Electrocorticographic Data, Cerebral Cortex, 30(10): 5333-5345, https://doi.org/10.1093/cercor/bhaa115`

Here is a bibtex formatted reference:

```
@article{10.1093/cercor/bhaa115,
    author = {Owen, Lucy L W and Muntianu, Tudor A and Heusser, Andrew C and Daly, Patrick M and Scangos, Katherine W and Manning, Jeremy R},
    title = "{A Gaussian Process Model of Human Electrocorticographic Data}",
    journal = {Cerebral Cortex},
    volume = {30},
    number = {10},
    pages = {5333--5345},
    year = {2020},
    issn = {1047-3211},
    doi = {10.1093/cercor/bhaa115},
    url = {https://doi.org/10.1093/cercor/bhaa115},
}
```

<h2>Contributing</h2>

Thanks for considering adding to our toolbox!  Some text below has been borrowed from the [Matplotlib contributing guide](https://matplotlib.org/devdocs/devel/contributing.html).

<h3>Submitting a bug report</h3>

If you are reporting a bug, please do your best to include the following:

1. A short, top-level summary of the bug. In most cases, this should be 1-2 sentences.
2. A short, self-contained code snippet to reproduce the bug, ideally allowing a simple copy and paste to reproduce. Please do your best to reduce the code snippet to the minimum required.
3. The actual outcome of the code snippet
4. The expected outcome of the code snippet

<h3>Contributing code</h3>

The preferred way to contribute to supereeg is to fork the main repository on GitHub, then submit a pull request.

+ If your pull request addresses an issue, please use the title to describe the issue and mention the issue number in the pull request description to ensure a link is created to the original issue.

+ All public functions and methods should have a docstring and be listed in the API reference (`docs/api.rst`).

+ Each high-level plotting function should have a simple example in the examples folder. This should be as simple as possible to demonstrate the method.

+ Changes (both new features and bugfixes) should be tested using `pytest`.  Add tests for your new feature to the `tests/` repo folder.

+ Please note that the code is currently in beta thus the API may change at any time. BE WARNED.

<h2>Testing</h2>

[![tests](https://github.com/ContextLab/supereeg/actions/workflows/tests.yml/badge.svg)](https://github.com/ContextLab/supereeg/actions/workflows/tests.yml)

To test supereeg, install pytest (`pip install pytest`) and run `pytest` in the supereeg folder.
