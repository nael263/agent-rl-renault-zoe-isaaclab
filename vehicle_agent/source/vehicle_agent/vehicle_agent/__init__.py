# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Python module serving as a project/extension template.
"""

# C'est la ligne CRUCIALE qui va charger le dossier tasks
# et donc charger ton fichier 3 où se trouve "Limo-Direct-v0"
from . import tasks

# Register UI extensions (optionnel, tu peux le laisser ou l'enlever)
from .ui_extension_example import *