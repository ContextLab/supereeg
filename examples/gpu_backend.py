# -*- coding: utf-8 -*-
"""
=============================
GPU acceleration
=============================

The heavy linear algebra behind building a model (blurring correlation
matrices out to the model's locations) and behind reconstruction can run on a
GPU through torch: an NVIDIA GPU ('cuda') or Apple silicon ('mps').  When
torch is installed and finds a GPU, models use it by default.  torch is an
optional dependency: install it with ``pip install "supereeg[gpu]"``, or pass
``gpu=True`` to have it installed the first time it is needed.

This example is not run when the documentation is built, because it needs
torch.

"""

# License: MIT

import numpy as np
import supereeg as se

# load example data
bo = se.load('example_data')

# the gray matter locations at 20 mm
locs = se.load('gray', vox_size=20).get_locs()

# by default (gpu=None) a model uses the best GPU if torch is installed and finds one, and numpy
# otherwise
model_default = se.Model(bo, locs=locs)

# gpu=False keeps everything on the CPU (as does the environment variable SUPEREEG_GPU=0)
model_cpu = se.Model(bo, locs=locs, gpu=False)

# gpu=True uses the best available GPU ('cuda', then 'mps'), and falls back to numpy with a warning
# if there is none
model_gpu = se.Model(bo, locs=locs, gpu=True)

# you can also name the backend: 'numpy', 'torch' (best available device), 'cuda' or 'mps'
model_torch = se.Model(bo, locs=locs, backend='torch')

# the backends give the same model.  The 'mps' device computes in float32, so its entries match the
# numpy backend to about 1e-4 (Fisher z)
off_diagonal = ~np.eye(model_cpu.n_locs, dtype=bool)
z_cpu = model_cpu.get_model(z_transform=True)[off_diagonal]
z_gpu = model_gpu.get_model(z_transform=True)[off_diagonal]
print('largest difference between backends (z):', np.abs(z_gpu - z_cpu).max())

# a model keeps its backend for later operations (update, predict)
bo_r = model_gpu.predict(bo)
bo_r.info()
