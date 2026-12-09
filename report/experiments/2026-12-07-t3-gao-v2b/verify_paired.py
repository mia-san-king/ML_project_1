"""Independently match every T3 prediction to its frozen-CLIP baseline."""
import argparse
import json
from pathlib import Path
import duckdb


def compare(frozen_path, gao_path):
    db = duckdb.connect()
    for table, path in [('frozen', frozen_path), ('gao', gao_path)]:
        db.read_parquet(str(path)).create_view(table)
        invalid = db.sql(f"""
            SELECT count(*) FROM (
                SELECT id, split, method FROM {table} GROUP BY ALL HAVING count(*) <> 1
            )
        """).fetchall()[0][0]
        invalid += db.sql(f"""
            SELECT count(*) FROM {table}
            WHERE error_km IS NULL OR NOT isfinite(error_km) OR error_km < 0
               OR neighbor_split IS DISTINCT FROM 'train'
        """).fetchall()[0][0]
        if invalid:
            raise ValueError(f'{table} contains invalid distances, duplicate rows, or non-training references')
    if db.sql("""
        SELECT count(*) FROM frozen FULL JOIN gao USING (id, split, method)
        WHERE frozen.id IS NULL OR gao.id IS NULL
    """).fetchall()[0][0]:
        raise ValueError('The two result files cover different photos or methods')
    rows = db.sql("""
        WITH common AS (
            SELECT f.split, f.method, f.error_km AS old, n.error_km AS new,
                   f.neighbor_id <> n.neighbor_id AS changed
            FROM frozen f JOIN gao n USING (id, split, method)
        ), aggregated AS (
            SELECT * FROM common UNION ALL
            SELECT 'pooled_tests', method, old, new, changed FROM common WHERE split <> 'val'
        )
        SELECT split, method, count(*) AS n, median(old) AS frozen_median_km,
               median(new) AS gao_median_km,
               median(new) - median(old) AS change_in_median_km,
               count(*) FILTER (WHERE new < old - 1e-8) AS closer,
               count(*) FILTER (WHERE old < new - 1e-8) AS farther,
               count(*) FILTER (WHERE abs(new-old) <= 1e-8) AS tied,
               count(*) FILTER (WHERE changed) AS changed_reference,
               count(*) FILTER (WHERE new <= 25 AND old > 25) AS gained_25km_hits,
               count(*) FILTER (WHERE old <= 25 AND new > 25) AS lost_25km_hits,
               100 * avg((old <= 25)::INT) AS frozen_acc25_pct,
               100 * avg((new <= 25)::INT) AS gao_acc25_pct
        FROM aggregated GROUP BY split, method ORDER BY split, method
    """)
    output = [dict(zip(rows.columns, row)) for row in rows.fetchall()]
    counts = {'val':29529,'test_in':47593,'test_city':3377,'test_region':13039,'pooled_tests':64009}
    expected = {(split, method):n for split, n in counts.items() for method in ('visual','year')}
    if {(r['split'],r['method']):r['n'] for r in output} != expected:
        raise ValueError('Counts differ from the historical T3 evaluation')
    return {'distance': 'Archived per-photo Haversine error in km. Ties use tolerance 1e-8 km.',
            'unit': 'One matched query photo per split and method.',
            'pooled_tests': 'All three official test splits pooled by photo, excluding validation.',
            'metrics': output}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('gao', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.frozen,args.gao),indent=2)+'\n', encoding='utf-8')
