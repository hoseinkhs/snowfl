from __future__ import annotations

from src.apps.scalefl_classification_app import ScaleFLClassificationApp


class DarkDistillClassificationApp(ScaleFLClassificationApp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
