from pathlib import Path
import subprocess, sys
root=Path(__file__).resolve().parent
for name in ['audit','verify_rhr','full_ml_audit','recreate_figure6','recreate_figure7','recreate_figure8','recreate_figure9']:
    subprocess.run([sys.executable,str(root/'scripts'/f'{name}.py')],check=True,cwd=root)
