"""Redraw the four figures from the archived aggregates in a fresh directory."""
from pathlib import Path
import sys, subprocess, shutil
ROOT=Path(__file__).resolve().parent
def run_script(file):
    subprocess.run([sys.executable,'-X','utf8','-B',str(ROOT/file)],cwd=ROOT,check=True)
if __name__=='__main__':
    exe=shutil.which('pdftoppm')
    assert exe,'Install Poppler and put pdftoppm on PATH.'
    out=ROOT/'output'
    if out.exists() and any(out.iterdir()):
        raise SystemExit('The output directory contains earlier artwork. Run this script in a fresh copy.')
    for i in range(1,5):
        run_script('plate%d.py'%i)
    (out/'png').mkdir(exist_ok=True)
    for pdf in sorted((out/'pdf').glob('0*.pdf')):
        subprocess.run([exe,'-r','600','-singlefile','-png',str(pdf),str(out/'png'/pdf.stem)],
            check=True,capture_output=True)
    run_script('legends.py')
    run_script('verify_release.py')

