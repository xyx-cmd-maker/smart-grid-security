"""DISABLED (2026-11-23): this script overwrote genuine pre-move hashes once.
Re-enable only with an explicit external receipt workflow; kept for history."""
import os, sys
if os.environ.get("ALLOW_BACKFILL") != "1":
    print("DISABLED: backfill overwrote genuine identities; set ALLOW_BACKFILL=1 to override")
    sys.exit(2)
sys.exit(0)
