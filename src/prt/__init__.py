"""Compatibility shim: this package is called ``limence`` now.

The import name changed from ``prt`` to ``limence`` in 0.3.0. This module keeps
``import prt`` working for notebooks written against 0.x, including the lazy
submodules (``certify``, ``injectivity``, ``shape``) that import scipy only when
they are touched.

    >>> import prt
    >>> prt.B_CRIT == prt.B_CRIT
    True

New code should use ``import limence``.
"""

import sys

import limence

sys.modules[__name__] = limence
