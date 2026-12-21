"""Session-local Cadence forecast. No motor predictions enter a physical command."""
import math
from pathlib import Path

from sensor_stream import Stream


class StudyRange(Stream):
    """Forecast the next sonar return relative to the first armed observation.

    Band 2 starts 1 cm below the initial range, band 1 starts 2 cm below it.
    The thresholds are fixed before any movement. A change can be noise or
    a different reflector. Range change is not a measure of wheel travel.
    """
    def __init__(self, root):
        if (Path(root)/"stream.sqlite3").exists():
            raise ValueError("Use a fresh directory for each study.")
        self.origin_cm = None
        super().__init__(root, tracking=True)
        self.version = "relative-cm-v1-" + self.version
        with self.db:
            self.db.execute("UPDATE model SET version=?", (self.version,))

    def classify(self, cm):
        if self.origin_cm is None:
            if not math.isfinite(cm) or not 50 <= cm <= 100:
                raise ValueError("Missing initial range.")
            self.origin_cm = cm
        return 0 if cm < self.origin_cm - 2 else 1 if cm < self.origin_cm - 1 else 2

    def intent(self, cm, predicted, previous_cm):
        # The lab's 10–12 cm preview has no meaning for relative bins.
        return {}
