"""Fast reproducibility checks by default; optional computationally intensive full ML."""
from pathlib import Path
import argparse, os, subprocess, sys
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--full-ml',action='store_true',help='Also rerun all LR/RF training, hyperparameter sensitivity and label/outcome permutations.')
parser.add_argument('--no-figures',action='store_true',help='Skip graphical output.')
args=parser.parse_args()
env=os.environ.copy()
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
steps=['audit','ridge_permutations','verify_archived']
if not args.no_figures:
    steps+=['recreate_descriptive_figures','recreate_classification_figure','recreate_pca_figure','recreate_regression_figure','recreate_bayesian_figure']
if args.full_ml:
    steps+=['full_ml_audit']
for name in steps:
    print('Running',name,flush=True)
    subprocess.run([sys.executable,str(root/'scripts'/f'{name}.py')],check=True,cwd=root,env=env)
