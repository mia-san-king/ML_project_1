"""Package both historical experimental entry points for an offline GPU host."""
import argparse
import io
from pathlib import Path
import subprocess
import tarfile
import zipfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TRAIN_REV = 'c2e7870c4ca07b7eccc60559dbe766c6fdce5d9e'
ARCHIVE = REPO / 'report/experiments'
T3 = ARCHIVE / '2026-11-18-geoclip-t0-photo-rerank'


def build(output):
    train = subprocess.check_output(
        ['git', 'archive', '--format=tar', TRAIN_REV, 'models/__init__.py', 'models/geoclip_time'], cwd=REPO)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as worker:
        worker.write(HERE / 'run_t3.py', 'run_t3.py')
        worker.write(ARCHIVE / '2026-11-18-geoclip-time/run/T0_no_time_full.yaml', 'assets/T0.yaml')
        worker.write(T3 / 'results/summary.json', 'assets/baseline.json')
        with tarfile.open(fileobj=io.BytesIO(train)) as source:
            for entry in source.getmembers():
                if entry.isfile() and entry.name.endswith('.py') and '/tests/' not in entry.name:
                    worker.writestr('train/' + entry.name, source.extractfile(entry).read())
        with tarfile.open(T3 / 'sources.tar.gz') as source:
            for entry in source.getmembers():
                if entry.isfile() and entry.name.startswith('source/models/') and entry.name.endswith('.py'):
                    worker.writestr('retrieve/' + entry.name[len('source/'):], source.extractfile(entry).read())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
