# -*- coding: utf-8 -*-
"""
=============================
3D network plots
=============================

``Brain.plot_network`` and ``Model.plot_network`` render locations, and the
connections among them, on a 3D brain surface.  The rendering is done by
`htfa <https://github.com/ContextLab/htfa>`_, an optional dependency; it is
installed, with its 3D packages, the first time one of these methods is called
(or install it yourself with ``pip install "supereeg[brain3d]"``).

This example is not run when the documentation is built, because it needs
htfa; the image below is the model rendering it makes.

.. image:: ../_static/network_3d_model.png
   :alt: the example model's locations and correlations on a 3D brain, seen from the left and from above

"""

# License: MIT

import os
import tempfile

import matplotlib.pyplot as plt
import supereeg as se

out_dir = tempfile.mkdtemp()

# the electrodes of the example patient
bo = se.load('example_data')
bo.plot_network(out=os.path.join(out_dir, 'electrodes.png'))

# edges between electrodes: the correlations among their recordings
bo.plot_network(connectivity='correlation', out=os.path.join(out_dir, 'electrode_correlations.png'))

# a model's locations and correlations, from two sides
model = se.load('example_model')
image = model.plot_network(views=['left', 'dorsal'], out=os.path.join(out_dir, 'model.png'))

# the rendering is also returned, as a PIL image
print(image.size)
print(sorted(os.listdir(out_dir)))

# show it
plt.figure(figsize=(10, 5))
plt.imshow(image)
plt.axis('off')
plt.show()

# sphinx_gallery_thumbnail_path = '_static/network_3d_model.png'
