# -*- coding: utf-8 -*-
"""
==============================
Explore model add and subtract
==============================

In this example, we show you how to add and subtract models.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT
import warnings

import matplotlib.pyplot as plt
import supereeg as se
import numpy as np

# some example locations
locs = np.array([[-61., -77.,  -3.],
                 [-41., -77., -23.],
                 [-21., -97.,  17.],
                 [-21., -37.,  77.],
                 [-21.,  63.,  -3.],
                 [ -1., -37.,  37.],
                 [ -1.,  23.,  17.],
                 [ 19., -57., -23.],
                 [ 19.,  23.,  -3.],
                 [ 39., -57.,  17.],
                 [ 39.,   3.,  37.],
                 [ 59., -17.,  17.]])


# number of timeseries samples
n_samples = 10
# number of subjects
n_subs = 6
# number of electrodes
n_elecs = 5
# simulate some brain objects (with the same random seed, so every simulated subject has the same electrodes)
data = [se.simulate_model_bos(n_samples=n_samples, sample_rate=10, locs=locs, sample_locs=n_elecs,
                              set_random_seed=123, noise=0) for x in range(n_subs)]
# create a model from the first 5 brain objects and another from 1 brain object
# (the number of subjects is counted from the brain objects)
mo1 = se.Model(data=data[0:5], locs=locs)
mo2 = se.Model(data=data[5:6], locs=locs)

# adding the models
mo3 = mo1 + mo2

# adding these models is the same as making a model from all 6 brain objects at once
mo3_alt = se.Model(data=data[0:6], locs=locs)

# show that they're the same
assert np.allclose(mo3.get_model(), mo3_alt.get_model())
# show that the number of subjects is also added
assert(mo3.n_subs == mo1.n_subs + mo2.n_subs)

# you can also subtract models (this warns that the solution is unstable)
with warnings.catch_warnings():
    warnings.simplefilter('ignore', UserWarning)
    mo2_sub = mo3 - mo1

# show that subtracting mo1 from mo3 will equal mo2
assert np.allclose(mo2.get_model(), mo2_sub.get_model(), equal_nan=True)
# show that the number of subjects is also subtracted
assert(mo2_sub.n_subs == mo2.n_subs)
# subtraction does not change mo3 or mo1; the meta field of the result has stable set to False
mo2.info()
mo2_sub.info()
# the new model is not stable, so you can't add anything to it
try:
    mo2_sub + mo3
except se.UnstableModelError as e:
    print(e)

# plot the added model, the alternate model, the subtracted model and the original
f, axes = plt.subplots(2, 2)
f.set_size_inches(10, 8)
titles = ['mo1 + mo2', 'Model from all 6 brain objects', '(mo1 + mo2) - mo1', 'mo2']
for ax, mo, title in zip(axes.ravel(), [mo3, mo3_alt, mo2_sub, mo2], titles):
    mo.plot_data(ax=ax, show=False, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_title(title)
plt.tight_layout()
plt.show()
