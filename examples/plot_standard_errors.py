# -*- coding: utf-8 -*-
"""
=================================================
Predict at chosen locations, with standard errors
=================================================

``Model.predict`` can reconstruct activity at any set of locations
(``recon_locs``) and can return the posterior standard deviation of each
reconstruction (``return_std=True``).  In this example we simulate data with a
known correlation structure, hold out some locations, reconstruct them from the
remaining locations, and compare the reconstructions (and their standard
errors) with the held-out data.

"""

# License: MIT

import matplotlib.pyplot as plt
import numpy as np
import supereeg as se

# simulate 50 locations
locs = se.simulate_locations(n_elecs=50, set_random_seed=True)

# correlations that fall off with the distance between locations
R = se.create_cov(cov='distance', locs=locs)

# simulate a brain object with that correlation structure
bo = se.simulate_bo(n_samples=1000, sample_rate=100, locs=locs, cov=R, noise=0, random_seed=True)

# a model that holds the true correlations
model = se.Model(data=R, locs=locs)

# hold out 10 locations: the 'patient' has electrodes at the other 40
held_out = np.arange(0, 50, 5)
observed = np.setdiff1d(np.arange(50), held_out)
bo_sample = bo[:, observed]
recon_locs = bo.get_locs().iloc[held_out]

# reconstruct only the held-out locations
# zscore_output=False returns the Gaussian process conditional mean itself, in units of the z-scored
# recordings; the standard deviations are then in the same units
bo_r, std = model.predict(bo_sample, recon_locs=recon_locs, zscore_output=False, return_std=True)

# the result has exactly the requested locations, in the requested order
assert np.allclose(bo_r.get_locs(), recon_locs)
print(std)

# compare with the (z-scored) held-out data
actual = bo[:, held_out].get_zscore_data()
recon = bo_r.get_data().values
error = recon - actual

# the standard deviation of the reconstruction error is close to the predicted standard deviation
print(np.column_stack((std.values, error.std(axis=0))))

# plot the first second of the reconstructions with the smallest and largest standard errors
time = np.arange(100) / 100.
f, axes = plt.subplots(2, 1, sharex=True)
f.set_size_inches(10, 6)
for ax, i in zip(axes, [int(np.argmin(std.values)), int(np.argmax(std.values))]):
    ax.fill_between(time, recon[:100, i] - 2 * std.values[i], recon[:100, i] + 2 * std.values[i], alpha=.3,
                    label='reconstruction +/- 2 standard deviations')
    ax.plot(time, recon[:100, i], label='reconstruction')
    ax.plot(time, actual[:100, i], 'k', lw=.8, label='held-out data')
    ax.set_title('location ' + str(recon_locs.values[i].tolist()) + ', standard deviation ' +
                 str(np.round(std.values[i], 2)))
    ax.set_ylabel('activity (z)')
axes[1].set_xlabel('time (s)')
axes[0].legend(loc='upper right')
plt.tight_layout()
plt.show()
