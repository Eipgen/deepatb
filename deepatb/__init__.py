"""Core utilities for DeePaTB data preparation and force evaluation.

The package initializer intentionally avoids importing Torch.  Amesp's external
program adapter only needs the lightweight text parser and may run in an
environment where the training stack has not been activated.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
