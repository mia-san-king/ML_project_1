"""Refit the historical real-only T0 on Gao features and run the archived T3 evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone


HERE = Path(__file__).resolve().parent
CACHE = 'v2B_6dc10602ae1e0189ecc4'
RUN = '2026-12-07-t3-gao-v2b'
NAME = 'T0_gao_v2b_s0'
DIGESTS = {
    'features/gao_v2b.npy': 'a8b7d78ab386ec95ddb2e94c97063ca8250f4017f694be6645b27e9f48bb9ca5',
    'features/gao_v2b_ids.npy': '1c2160186b427ee98cd630fde69652e0373a93b06c650d26d1b51f905ce9a40b',
    'meta/smapshot.parquet': '0b80fdc41eb452c08b319bddcb46f492963f6993dc9567dd5e9f445889aa5650',
    'geo/grid_1km.npy': 'e851e30246445e062d4f768194a3cf690a01ad1dd20a74f007e9906d5df78489',
    'splits/main.csv.gz': '67d2a56bcad5ba826d73a63174315779827456fd9011e40583f743021e72a0a3',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def stage(source, target, expected):
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except FileNotFoundError:
            raise
        except OSError:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temp = Path(stream.name)
            try:
                shutil.copyfile(source, temp)
                if digest(temp) != expected:
                    raise ValueError(f'Input checksum mismatch: {source}')
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
    if digest(target) != expected:
        raise ValueError(f'Input checksum mismatch: {target}')


def launch(args, source):
    subprocess.run([sys.executable, '-u', '-m', *map(str, args)], cwd=HERE / source, check=True)


def compare(frozen, new):
    if (new['references'] != frozen['references'] or new['queries'] != frozen['queries'] or
            new['checkpoint']['training_validation_ids_sha256'] != frozen['checkpoint']['training_validation_ids_sha256']):
        raise ValueError('Reference/query/validation ID order or date availability differs from baseline')
    if new['top_k_effective'] != 50 or new['test_gamma_search']:
        raise ValueError('Invalid retrieval or selection protocol')
    old_metrics = {(row['split'], row['method']): row for row in frozen['metrics']}
    rows = []
    for row in new['metrics']:
        old = old_metrics[row['split'], row['method']]
        rows.append({'split': row['split'], 'method': row['method'], 'n': row['n'],
                     'frozen_median_km': old['median_km'], 'gao_median_km': row['median_km'],
                     'delta_median_km': row['median_km'] - old['median_km'],
                     'frozen_acc25_pct': old['acc@25km'], 'gao_acc25_pct': row['acc@25km']})
    return {'feature_cache': CACHE, 'historical_run': frozen['checkpoint']['run_name'],
            'reference_n': new['references']['n'], 'same_ordered_reference_and_query_ids': True,
            'same_checkpoint_selection_ids': True, 'gamma_frozen': frozen['selected_gamma'],
            'gamma_gao': new['selected_gamma'], 'metrics': rows}


def main(args):
    import numpy as np
    import pandas as pd
    import yaml

    project = args.project.resolve()
    cache = args.cache or project / 'data/gao_v2b/feature_caches' / CACHE
    original = args.original_data or project / 'data/t1_original'
    split = args.splits or project / 'data/splits/main.csv.gz'
    run = (args.run_dir or project / 'data/runs' / RUN).resolve()
    run.mkdir(exist_ok=True, parents=True)
    status = run / 'status.json'

    def progress(stage_name, **info):
        write_json(status, {'stage': stage_name, 'updated': datetime.now(timezone.utc).isoformat(), **info})
        print(stage_name, flush=True)

    try:
        progress('validating inputs')
        root = run / 'data'
        files = {'features/gao_v2b.npy': cache / 'features.npy', 'features/gao_v2b_ids.npy': cache / 'ids.npy',
                 'meta/smapshot.parquet': original / 'meta/smapshot.parquet',
                 'geo/grid_1km.npy': original / 'geo/grid_1km.npy', 'splits/main.csv.gz': split}
        for relative, path in files.items():
            stage(path, root / relative, DIGESTS[relative])
        split = root / 'splits/main.csv.gz'
        frozen = json.loads((HERE / 'assets/baseline.json').read_text(encoding='utf-8'))
        ids = np.load(root / 'features/gao_v2b_ids.npy', allow_pickle=False)
        table = pd.read_csv(split, usecols=['id','split']).set_index('id', verify_integrity=True)
        labels = table.loc[ids,'split'].to_numpy()
        for key, expected in {'train': frozen['references'], **frozen['queries']}.items():
            block = ids[labels == key].astype('<i8', copy=False)
            if len(block) != expected['n'] or hashlib.sha256(block.tobytes()).hexdigest() != expected['ordered_ids_sha256']:
                raise ValueError(f'ID alignment failed for {key}')
        config = yaml.safe_load((HERE / 'assets/T0.yaml').read_text(encoding='utf-8'))
        config.update(features='gao_v2b', run_name=NAME, data_root=str(root), split_csv=str(split))
        config_path = run / 'effective_config.yaml'
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        checkpoint = root / 'ckpt' / (NAME + '.pt')
        log = root / 'results/metrics' / (NAME + '_train_log.json')
        if not checkpoint.exists():
            progress('training T0', epochs=config['epochs'], train=frozen['references']['n'])
            launch(['models.geoclip_time.scripts.train_time','--config',config_path,'--device',args.device], 'train')
        history = json.loads(log.read_text(encoding='utf-8'))
        if (len(history['history']) != config['epochs'] or history['config']['run_name'] != NAME or
                history['config']['features'] != 'gao_v2b' or history['architecture']['mode'] != 'none'):
            raise ValueError('Unexpected T0 checkpoint history')
        results = run / 'results'
        if not (results / 'summary.json').exists():
            progress('retrieving T3', selected_t0_epoch=history['epoch'])
            attempt = Path(tempfile.mkdtemp(prefix='retrieval-', dir=run))
            launch(['models.geoclip_time.scripts.rerank_references', '--data-root', root, '--split-csv', split,
                    '--checkpoint', checkpoint,'--output-dir',attempt,'--threads','4','--query-chunk','256',
                    '--encode-batch','2048'], 'retrieve')
            attempt.rename(results)
        new = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
        if digest(checkpoint) != new['checkpoint']['sha256']:
            raise ValueError('Published retrieval used a different T0 checkpoint')
        write_json(run / 'comparison.json', compare(frozen, new))
        progress('completed', predictions=sum(i['n'] for i in new['queries'].values()))
    except Exception as err:
        progress('failed', error=repr(err))
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=Path.cwd())
    p.add_argument('--cache', type=Path)
    p.add_argument('--original-data', type=Path)
    p.add_argument('--splits', type=Path)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--device', default='cuda')
    main(p.parse_args())
