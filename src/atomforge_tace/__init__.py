"""atomforge plugin for the TACE/TECE foundation models (https://github.com/xvzemin/tace).

Everything in this package except ``executor.py`` is imported on the host, where
torch and tace are not installed. Only ``executor.py`` imports them, and only
inside methods.
"""

from atomforge_tace.spec import TACE

__all__ = ["TACE"]
