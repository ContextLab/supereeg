# -*- coding: utf-8 -*-
"""
=============================
Real-time prediction
=============================

For a fixed model and a fixed set of electrodes, reconstruction is a constant
matrix applied to each sample of z-scored recordings.
``Model.get_predictor`` computes that matrix once and returns a ``Predictor``,
which can then be applied to one sample at a time (for example to samples that
arrive in a real-time stream).

"""

# License: MIT

import time

import matplotlib.pyplot as plt
import numpy as np
import supereeg as se

# load example data and model
bo = se.load('example_data')
model = se.load('example_model')

# build the predictor for this subject's electrode locations
# by default it reconstructs at all of the model's locations (and returns the observed locations too)
predictor = model.get_predictor(bo)
print(predictor)

# the predictor expects z-scored samples, in the order of predictor.observed_locs
Y = bo.get_zscore_data()

# apply the predictor to one sample at a time, as if the samples were arriving in a stream
n_stream = 512
stream = np.zeros((n_stream, predictor.n_recon))
start = time.perf_counter()
for i in range(n_stream):
    stream[i] = predictor(Y[i])
elapsed = time.perf_counter() - start
print('time per sample (ms):', 1000 * elapsed / n_stream)

# this gives the same values as reconstructing everything at once with predict
# (zscore_output=False returns the reconstruction without z-scoring it again),
# up to floating-point precision: an Apple GPU computes in single precision, hence a tolerance of 1e-4
bo_r = model.predict(bo, zscore_output=False)
assert np.allclose(stream, bo_r.get_data().values[:n_stream], atol=1e-4)

# the output locations and their labels
print(predictor.recon_locs.head())
print(predictor.labels[:5])

# a predictor for chosen output locations only
small = model.get_predictor(bo, recon_locs=[[0, -40, 20], [40, 0, 40]])
print(small)
print(small(Y[0]))

# plot 2 seconds of the streamed reconstruction at 5 reconstructed locations
recon = np.flatnonzero(predictor.labels == 'reconstructed')[:5]
t = np.arange(n_stream) / bo.sample_rate[0]
f, ax = plt.subplots()
f.set_size_inches(10, 5)
ax.plot(t, stream[:, recon] + 3 * np.arange(len(recon)), lw=.8)
ax.set_yticks(3 * np.arange(len(recon)))
ax.set_yticklabels([str(loc) for loc in predictor.recon_locs.values[recon].tolist()])
ax.set_xlabel('time (s)')
ax.set_ylabel('reconstructed location')
plt.tight_layout()
plt.show()
