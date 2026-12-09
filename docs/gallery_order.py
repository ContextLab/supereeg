"""Order of the examples in the gallery.

The gallery follows the order of ``EXAMPLE_ORDER``: loading data, brain
objects, models, prediction, nifti images, simulation, and then optional
dependencies and GPU acceleration.  Examples that are not listed here are
placed at the end, in alphabetical order.
"""
import os

EXAMPLE_ORDER = [
    # loading and saving data
    'plot_load_example_data.py',
    'plot_save_and_load.py',
    # brain objects
    'plot_index_brain_object.py',
    'plot_events.py',
    'plot_filtering.py',
    'plot_resampling.py',
    # locations
    'plot_tal_to_mni.py',
    'plot_locations.py',
    'plot_remap.py',
    # models
    'plot_model.py',
    'plot_model_options.py',
    'plot_update_model.py',
    'plot_model_add_subtract.py',
    'plot_average_corrmats.py',
    # prediction
    'plot_predict.py',
    'plot_labels.py',
    'plot_standard_errors.py',
    'plot_realtime_predictor.py',
    # nifti images and export
    'plot_export_nifti.py',
    'plot_load_nifti.py',
    'plot_nifti.py',
    'plot_nifti_get_slice.py',
    'plot_make_gif.py',
    # simulation
    'plot_simulate_bo.py',
    'plot_simulate_mo.py',
    # advanced
    'plot_optional_dependencies.py',
    'gpu_backend.py',
    'network_3d.py',
]


class ExampleOrder:
    """Sort key for sphinx-gallery's ``within_subsection_order``."""

    def __init__(self, src_dir):
        self.src_dir = src_dir

    def __repr__(self):
        return '<%s>' % (self.__class__.__name__,)

    def __call__(self, filename):
        name = os.path.basename(filename)
        if name in EXAMPLE_ORDER:
            return (0, EXAMPLE_ORDER.index(name), name)
        return (1, 0, name)
