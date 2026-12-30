"""Verified HTTPS for urllib, also where Python has no root certificates.

The python.org installer for the Mac leaves them out until its "Install
Certificates.command" is run; certifi's are then added to the system's own.
"""

import ssl
from functools import lru_cache


@lru_cache(maxsize=1)
def context() -> ssl.SSLContext:
    made = ssl.create_default_context()
    try:
        import certifi
        made.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return made
