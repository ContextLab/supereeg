# -*- coding: utf-8 -*-
"""
=============================
Make gif
=============================

In this example, we load in a single subject example, load a model, and predict activity at all
model locations.  We then convert the reconstruction to a nifti and plot 3 consecutive timepoints
first with the plot_glass_brain and then create .png files and compile as a gif.  The gif is
written to a temporary folder and its frames are shown below as an animation.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

# load
import os
import tempfile

import matplotlib.pyplot as plt
from matplotlib import animation
from PIL import Image, ImageSequence

import supereeg as se

# load example data
bo = se.load('example_data')

# load example model
model = se.load('example_model')

# the default keeps the electrodes at their own locations and reconstructs at all model locations
reconstructed_bo = model.predict(bo)

# print out info on new brain object
reconstructed_bo.info()

# convert to nifti
reconstructed_nifti = reconstructed_bo.to_nii(template='gray', vox_size=20)
before_nifti = bo.to_nii(template='gray', vox_size=20)

# plot 3 consecutive timepoints
reconstructed_nifti.plot_glass_brain(index=[0, 1, 2])

# %%
# Next we make the gifs and read the frames of one of them back in.

# make gif, default time window is 0 to 10, but you can specify by setting a range with index
# the .png files and the gif are written to the folder you pass (here a temporary folder)
with tempfile.TemporaryDirectory() as gifpath:
    after_gif = reconstructed_nifti.make_gif(gifpath, index=range(10), name='after')
    before_gif = before_nifti.make_gif(gifpath, index=range(10), name='before')
    print(sorted(os.listdir(gifpath)))

    # read the frames of the gif back in
    with Image.open(after_gif) as gif:
        frames = [frame.convert('RGB') for frame in ImageSequence.Iterator(gif)]

# close the figures of the single frames
plt.close('all')

# %%
# Finally we show the frames of the gif as an animation.

fig, ax = plt.subplots(figsize=(8, 3))
ax.axis('off')
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
anim = animation.ArtistAnimation(fig, [[ax.imshow(frame, animated=True)] for frame in frames], interval=200)
plt.show()
