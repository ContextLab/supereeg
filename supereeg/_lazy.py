"""Import optional dependencies, installing them on first use.

The work is done by `snoozy-snake <https://github.com/ContextLab/snoozy-snake>`_;
this module binds it to supereeg's own extras (see ``pyproject.toml``).

Installation can be switched off with ``supereeg.set_autoinstall(False)``, or
by setting the environment variable ``SUPEREEG_AUTO_INSTALL`` (or
``SNOOZY_SNAKE_AUTO_INSTALL``, which applies to every package that uses
snoozy-snake) to ``0``. A missing package then raises ``ImportError`` with the
``pip`` command that installs it.
"""

from snoozy_snake import LazyImporter, RestartRequiredError

__all__ = [
    "RestartRequiredError",
    "autoinstall_enabled",
    "ensure_torch",
    "lazy_import",
    "require",
    "set_autoinstall",
]

#: Extra of supereeg that provides each optional module.
EXTRA_FOR_MODULE = {
    "torch": "gpu",
    "htfa": "brain3d",
    "hypertools": "hypertools",
}

_lazy = LazyImporter(
    "supereeg",
    extra_for_module=EXTRA_FOR_MODULE,
    torch_extra="gpu",
    set_autoinstall_name="supereeg.set_autoinstall",
)

lazy_import = _lazy.lazy_import
require = _lazy.require
set_autoinstall = _lazy.set_autoinstall
autoinstall_enabled = _lazy.autoinstall_enabled
ensure_torch = _lazy.ensure_torch
