"""Re-export the single host lease shared with LayerD and SAM."""
import sys
from pathlib import Path
from .repo_bootstrap import bootstrap
bootstrap('services')
from resource_lease import lease,CAPACITY
