# -*- coding: utf-8 -*-
"""
=============================
Label samples with events
=============================

A brain object can hold an event label for every time sample.  Here we simulate
a brain object, label its samples, and use the labels to pick out the samples
of one event.

"""

# License: MIT

# import
import numpy as np
import supereeg as se

# simulate 10 seconds of data from 10 electrodes
bo_sim = se.simulate_bo(n_samples=1000, sample_rate=100, n_elecs=10, random_seed=True)

# one label per time sample: 5 seconds of 'rest' and then 5 seconds of 'task'
events = np.array(['rest'] * 500 + ['task'] * 500)

# create a brain object with events
bo = se.Brain(data=bo_sim.get_data(), locs=bo_sim.get_locs(), sample_rate=100, events=events)

# info lists the distinct events
bo.info()

# events are stored as a pandas Series
print(bo.events.value_counts())

# use the events to index the brain object
bo_task = bo[np.flatnonzero(bo.events == 'task')]
bo_task.info()

# events are kept when a brain object is indexed or resampled
bo_task.resample(50)
print(bo_task.events.value_counts())

# plot the 'task' samples
bo_task.plot_data(title='task')
