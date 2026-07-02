"""Application package for HTTP and worker process entry points.

Importing the package alone stays side-effect light; app.main and
app.celery_app own process startup wiring.
"""
