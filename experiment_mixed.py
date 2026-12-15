"""Independent mixed-source experiment. Leaves experiment.py and old runs intact."""
import argparse
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]


def main():
    if os.name=='nt':os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
    if sys.platform.startswith('linux'):os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','train_raw','test_raw','train_codec','test','closed_loop','train_baselines','simulate'])
    parser.add_argument('--settings',type=Path,default=ROOT/'configs/mixed_closedloop.json')
    parser.add_argument('--version',choices=['v1','v2'],default='v2',
                        help='mixed workflow output version; v1 restores the downloaded run, v2 uses the current JSON')
    parser.add_argument('--device',choices=['cpu','cuda','auto'])
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--tag')
    parser.add_argument('--simulation-stage',choices=['all','plots','convergence','evaluate','snr','closed_loop','long_sequence','planners','tradeoff','ablation'],default=None)
    args=parser.parse_args()
    if args.batch_size is not None and args.batch_size<1:parser.error('--batch-size must be positive')
    from closedloop2d.e2e.mixed import dispatch
    dispatch(args)


if __name__=='__main__':main()
