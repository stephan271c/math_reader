from __future__ import annotations

import sys

from doc_processing.markdown.splitting import *  # noqa: F403
from doc_processing.markdown.splitting import __all__ as __all__, main


if __name__ == "__main__":
    sys.exit(main())
