"""Reference geometry and visibility caches without copying measured targets."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.physics_condition import prepare_training_cache


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--physics-cache', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args(argv)
    index = prepare_training_cache(a.cache, a.physics_cache, a.output)
    print('Visibility training cache:', Path(a.output)/'index.json')
    print('Physics normalization:', index['physics']['normalization'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
