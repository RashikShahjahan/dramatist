"""Deploy the private BF16 playground worker with the audited 8B image."""

from dramatist.chat.selected import ORIGINAL_APP
from experiments.zero import config, original_zero

app, Zero = original_zero.worker(config("original_snapshot"), app_name=ORIGINAL_APP)
