# -*- coding: utf-8 -*-
"""
=============================
Optional dependencies
=============================

Some features need packages that are not installed with supereeg: torch (GPU
acceleration; the ``gpu`` extra) and hypertools (plotting more than 10000
locations; the ``hypertools`` extra).  They are installed the first time a
feature needs them.  This example shows how to switch that on-demand
installation off and on, and ends with a plot that needs none of them.

"""

# License: MIT

import supereeg as se

# on-demand installation can be switched off (and back on) with set_autoinstall
# (or by setting the SUPEREEG_AUTO_INSTALL environment variable to 0)
se.set_autoinstall(False)

# a missing optional package now raises an ImportError that names the pip command to run,
# instead of being installed
try:
    hyp = se.require('hypertools')
    print('hypertools is installed: version', hyp.__version__)
except ImportError as e:
    print(e)

# switch on-demand installation back on
se.set_autoinstall(True)

# set_autoinstall can also be used in a with statement, to change the setting for that block only
with se.set_autoinstall(False):
    try:
        torch = se.require('torch')
        print('torch is installed: version', torch.__version__)
    except ImportError as e:
        print(e)

# plot_locs draws up to 10000 locations with nilearn, which is always installed; above that it
# uses hypertools, which is installed the first time it is needed
bo = se.load('example_data')
bo.plot_locs()
