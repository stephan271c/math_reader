"""Application package for HTTP and worker process entry points.

Importing the package alone stays side-effect light; app.main and
app.celery_app own process startup wiring.
"""

import os


# LiteLLM otherwise attempts a GitHub model-cost download during import. The app
# owns explicit metadata refresh separately; every HTTP and worker import starts
# from the version-pinned bundled catalog without startup network I/O.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
