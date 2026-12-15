# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "mlx==0.32.5", "mlx-lm==0.32.2", "torch==2.11.0", "transformers==5.15.1",
# ]
# ///
"""Compatibility entry point for dramatist verify."""

from dramatist.cli.verify import main

if __name__ == "__main__":
    main()
