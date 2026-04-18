################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Repeated snapread functions
#
# Tags:
#
################################################################################
################################################################################

from pathlib import Path

def make_results_path(*folders):
    path = Path("demo_results")
    for folder in folders:
        path = path / folder
    path.mkdir(parents=True, exist_ok=True)
    return path