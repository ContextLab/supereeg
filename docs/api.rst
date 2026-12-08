.. _api_ref:

.. currentmodule:: supereeg

API reference
=============

Loading and saving data
-----------------------

.. autosummary::
   :toctree: generated

   load
   save
   get_data_dir
   DownloadError

Brain data object
-----------------

.. autosummary::
   :toctree: generated

   Brain

Model data object
-----------------

.. autosummary::
   :toctree: generated

   Model
   Predictor
   average_corrmats
   UnstableModelError

Nifti data object
-----------------

.. autosummary::
   :toctree: generated

   Nifti
   Nifti2

Location data object
--------------------

.. autosummary::
   :toctree: generated

   Location
   tal2mni

Simulations
-----------

.. autosummary::
   :toctree: generated

   simulate_locations
   simulate_bo
   simulate_model_bos
   simulate_model_data
   create_cov

Optional dependencies
---------------------

.. autosummary::
   :toctree: generated

   set_autoinstall
   require
