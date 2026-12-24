
"""
WSGI config for WBC_Classification project.
"""

import os

from django.core.wsgi import get_wsgi_application
from django.core.management import call_command

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "WBC_Classification.settings")

call_command('migrate', interactive=False)

application = get_wsgi_application()
