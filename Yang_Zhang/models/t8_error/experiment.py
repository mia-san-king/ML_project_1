"""Fit a T5-only head to predict absolute geolocation error on new photos."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

OFFICIAL_COUNTS = {"test_in":47593, "test_city":3377, "test_region":13039}
RESERVE = "canton_graubunden"
SEED = 42
DIAG_ROOT_COLUMNS = ["id","block","latitude","longitude","T5_neighbor_id","T5_lat_pred","T5_lon_pred","T5_error_km"]
LEGACY_SUMMARY = "23eecf9cec413264e902794a655954d2ee93faf6696d302e980eee358a3c64ed"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024**2),b""):
            digest.update(block)
    return digest.hexdigest()


def id_hash(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()


def expect(actual, expected, what):
    if actual!=expected:
        raise ValueError(f"{what}: expected {expected}, got {actual}")


def validate_winners(rows, split, metadata):
    """Check reference eligibility and recompute distances using raw truth and gallery coordinates."""
    if rows.id.duplicated().any() or split.id.duplicated().any() or (rows.id<=0).any():
        raise ValueError("Duplicated or synthetic query id")
    queries=split.loc[split.split.eq("query"),["id","block"]].set_index("id")
    if len(queries)!=len(rows) or not rows.id.isin(queries.index).all():
        raise ValueError("Winner outputs do not cover exactly this fold's positive query IDs")
    np.testing.assert_array_equal(rows.block,queries.loc[rows.id,"block"])
    gallery=split.loc[split.split.eq("train") & split.id.gt(0),"id"]
    if not rows.T5_neighbor_id.isin(gallery).all():
        raise ValueError("T5 selected a coordinate outside this fold's real training gallery")
    truth=metadata.loc[rows.id,["latitude","longitude"]].to_numpy()
    refs=metadata.loc[rows.T5_neighbor_id,["latitude","longitude"]].to_numpy()
    np.testing.assert_allclose(truth,rows[["latitude","longitude"]],rtol=0,atol=1e-8)
    np.testing.assert_allclose(refs,rows[["T5_lat_pred","T5_lon_pred"]],rtol=0,atol=1e-8)
    a,b=np.radians(truth).T
    c,d=np.radians(refs).T
    chord=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    error=2*6371.0088*np.arcsin(np.sqrt(np.clip(chord,0,1)))
    if not np.isfinite(error).all() or not np.allclose(error,rows.T5_error_km,rtol=1e-8,atol=1e-7):
        raise ValueError("Observed T5 distance differs from geodesic error in kilometres")


def read_fold(slug, root, split_path, cache, metadata, schema, required_split_hash):
    from .diagnostics import DIAGNOSTIC_COLUMNS
    expert=root/"folds"/slug/"experts"
    diagnostic=cache/slug
    source=read(expert/"summary.json")
    receipt=read(diagnostic/"receipt.json")
    predictions=expert/"predictions.parquet"
    features=diagnostic/"diagnostics.parquet"
    expect(sha(split_path),required_split_hash, f"{slug} split")
    expect(source["inputs"]["split_sha256"],required_split_hash,f"{slug} expert fold")
    expect(receipt["inputs"]["split_sha256"],required_split_hash,f"{slug} diagnostic fold")
    expect(sha(predictions),source["predictions_sha256"],f"{slug} expert predictions")
    expect(receipt["inputs"]["predictions_sha256"],source["predictions_sha256"],f"{slug} winning reference")
    expect(sha(features),receipt["diagnostics_sha256"],f"{slug} diagnostic table")
    winner_columns=list(dict.fromkeys([*DIAG_ROOT_COLUMNS,*[name for name in schema if name not in DIAGNOSTIC_COLUMNS]]))
    winners=pd.read_parquet(predictions, columns=winner_columns)
    candidate_info=pd.read_parquet(features,columns=["id",*DIAGNOSTIC_COLUMNS])
    expect(id_hash(winners.id),source["query_ids_sha256"],f"{slug} ordered predictions")
    expect(id_hash(candidate_info.id),receipt["query_ids_sha256"],f"{slug} ordered diagnostics")
    expect(receipt["n"],len(winners),f"{slug} diagnosis count")
    expect(source["query_count"],len(winners),f"{slug} query count")
    np.testing.assert_array_equal(winners.id,candidate_info.id)
    assigned=pd.read_csv(split_path,usecols=lambda name:name in ("id","block","split","official_split"))
    validate_winners(winners,assigned,metadata)
    rows=winners.merge(candidate_info,on="id",how="left",validate="one_to_one")
    rows["region"]=slug
    if slug=="official":
        rows["cohort"]=assigned.set_index("id").loc[rows.id,"official_split"].to_numpy()
        expect(rows.cohort.value_counts().to_dict(),OFFICIAL_COUNTS,"Official test cohort membership")
    if not np.isfinite(rows[list(schema)].to_numpy(dtype=float)).all():
        raise ValueError(f"{slug}: nonfinite estimation features")
    signature={"predictions_sha256":source["predictions_sha256"],"diagnostics_sha256":receipt["diagnostics_sha256"],
               "diagnostic_receipt_sha256":sha(diagnostic/"receipt.json"),"split_sha256":required_split_hash,
               "n":len(rows),"query_ids_sha256":source["query_ids_sha256"]}
    return rows,signature


def assign_validation(development):
    # Fix four complete development cantons using only their names, before fitting.
    cantons=sorted(development.region.unique())
    if len(cantons)<5:
        raise ValueError("At least five eligible development cantons are required")
    return sorted(np.random.default_rng(SEED).choice(cantons,4,replace=False).tolist())


def error_metrics(observed,predicted):
    actual=np.asarray(observed,dtype=float)
    estimated=np.asarray(predicted,dtype=float)
    if (actual.shape!=estimated.shape or actual.ndim!=1 or not actual.size or not np.isfinite(actual).all()
            or not np.isfinite(estimated).all() or actual.min()<0 or estimated.min()<0):
        raise ValueError("Expected equal-length nonnegative finite true and predicted distances")
    residual=estimated-actual
    frame=pd.DataFrame({"predicted":estimated,"observed":actual})
    def summarize(group):
        return {"n":len(group),"predicted_mean_km":float(group.predicted.mean()),
                "observed_mean_km":float(group.observed.mean()),"observed_median_km":float(group.observed.median())}
    bins=[summarize(frame)];risk=None;corr=None
    if frame.predicted.nunique()>1:
        categories=pd.qcut(frame.predicted,5,duplicates="drop")
        grouped=list(frame.groupby(categories,observed=True))
        bins=[summarize(group) for _,group in grouped]
        if len(bins)>1:
            risk={"low":bins[0],"high":bins[-1],
                  "observed_mean_gap_km":bins[-1]["observed_mean_km"]-bins[0]["observed_mean_km"]}
        if frame.observed.nunique()>1:
            corr=float(frame.observed.rank().corr(frame.predicted.rank()))
    return {**summarize(frame),"rmse_km":float(np.sqrt(np.mean(residual**2))),
            "mae_km":float(np.abs(residual).mean()),"bias_km":float(residual.mean()),
            "spearman":corr,"calibration":bins,"risk_groups":risk}


def add_t7_estimates(rows, path, cohort_col, estimate_col):
    source=pd.read_parquet(path)
    cohort_names=rows.cohort.unique()
    source=source.loc[source[cohort_col].isin(cohort_names)].set_index("id",verify_integrity=True)
    if len(source)!=len(rows) or not rows.id.isin(source.index).all():
        raise ValueError(f"Different query population in historical T7 estimates: {path}")
    matched=source.loc[rows.id]
    np.testing.assert_array_equal(rows.cohort,matched[cohort_col])
    for name in ("T5_error_km","T5_lat_pred","T5_lon_pred"):
        np.testing.assert_allclose(rows[name],matched[name],rtol=0,atol=1e-9,err_msg=name)
    return matched[estimate_col].to_numpy(dtype=float)


def load_data(canton_root,baseline_root,cache_root,schema):
    layout=read(canton_root/"splits/manifest.json")
    expect(layout["reserve_canton"],"Graubünden","Predeclared reserved canton")
    sections=layout["regions"]
    if len(sections)!=25 or sections[RESERVE]["role"]!="reserved":
        raise ValueError("Expected 24 development cantons and one reserved canton")
    base=baseline_root/"folds/results"; prior=read(base/"summary.json")
    expect(sha(base/"summary.json"),LEGACY_SUMMARY,"Gao seven-window baseline")
    expect(sha(base/"decisions.parquet"),prior["files"]["decisions.parquet"],"Gao seven-window per-photo estimates")
    data=baseline_root/"dataset"; meta_path=data/"meta/smapshot.parquet"
    data_receipt=read(data/"cache_receipt.json")
    expect(sha(meta_path),data_receipt["files"]["meta/smapshot.parquet"],"True coordinates")
    metadata=pd.read_parquet(meta_path,columns=["id","latitude","longitude"]).set_index("id",verify_integrity=True)
    frames={};signatures={}
    for slug,spec in sorted(sections.items()):
        frame,receipt=read_fold(slug,canton_root,canton_root/"splits"/spec["file"],cache_root,metadata,schema,spec["split_sha256"])
        expect(len(frame),spec["query"],f"{slug} manifest query count")
        expect(id_hash(np.sort(frame.id)),spec["query_ids_sha256"],f"{slug} canton query ownership")
        frames[slug]=frame;signatures[slug]=receipt
    split=baseline_root/"folds/official.csv.gz"
    official,signatures["official"]=read_fold("official",baseline_root,split,cache_root,metadata,schema,
                                              prior["inputs"]["folds"]["official"]["expert_inputs"]["split_sha256"])
    reserved=frames.pop(RESERVE)
    if any(sections[slug]["role"]!="development" for slug in frames):
        raise ValueError("Unexpected canton role in error-head training")
    development=pd.concat(frames.values(),ignore_index=True).sort_values("id").reset_index(drop=True)
    reserved["cohort"]="reserved_"+RESERVE
    expect(len(development),170443,"Development count")
    expect(len(reserved),23057,"Reserve count")
    ids=pd.concat([development.id,reserved.id,official.id],ignore_index=True)
    if ids.duplicated().any() or (ids<=0).any():
        raise ValueError("Duplicate, synthetic or leaked held-out query in estimator data")
    master=pd.read_csv(split,usecols=["id","split"]).set_index("id",verify_integrity=True)
    if not master.loc[pd.concat([development.id,reserved.id]),"split"].isin(["train","val"]).all():
        raise ValueError("Regional training includes an official test query")
    official["T7_previous_expected_km"]=add_t7_estimates(official,base/"decisions.parquet","official_split","T5_expected_km")
    evaluation=pd.concat([reserved,official],ignore_index=True)
    canton_summary=canton_root/"results/summary.json"
    match={"T7_previous_expected_km":prior["files"]["decisions.parquet"]}
    if canton_summary.is_file():
        score=canton_root/"results/decisions.parquet"
        digest=read(canton_summary)["files"]["decisions.parquet"];expect(sha(score),digest,"Gao whole-canton T7")
        evaluation["T7_canton_expected_km"]=add_t7_estimates(evaluation,score,"cohort","canton_full_T5_expected_km")
        match["T7_canton_expected_km"]=digest
    sources={"folds":signatures,"comparators":match,"canton_manifest_sha256":sha(canton_root/"splits/manifest.json"),
             "official_baseline_summary_sha256":sha(base/"summary.json"),"metadata_sha256":data_receipt["files"]["meta/smapshot.parquet"]}
    return development,evaluation,sources


def score(model, rows, train, role, device):
    from .model import INPUT_COLUMNS, predict
    columns = ["id", "block", "region", "cohort", "latitude", "longitude", "T5_neighbor_id", "T5_error_km", *INPUT_COLUMNS]
    result = rows[columns].copy()
    result["role"]=role
    result["T8_expected_km"]=np.asarray(predict(model,rows[list(INPUT_COLUMNS)],device=device))
    result["train_mean_expected_km"]=float(train.T5_error_km.mean())
    result["train_median_expected_km"]=float(train.T5_error_km.median())
    for name in ("T7_previous_expected_km","T7_canton_expected_km"):
        if name in rows:
            result[name]=rows[name]
    return result


def grouped_metrics(predictions):
    groups={str(k):v for k,v in predictions.groupby("cohort",sort=True)}
    groups["official_pooled"]=predictions.loc[predictions.cohort.isin(OFFICIAL_COUNTS)]
    valid=predictions.loc[predictions.role.eq("development_validation")]
    for region,rows in valid.groupby("region",sort=True):
        groups["validation_"+region]=rows
    metrics={}
    for label,rows in groups.items():
        methods={}
        for name in [k for k in predictions if k.endswith("_expected_km")]:
            if rows[name].isna().all():
                continue
            if rows[name].isna().any():
                raise ValueError(f"{name} has partial coverage in {label}")
            methods[name]=error_metrics(rows.T5_error_km,rows[name])
        metrics[label]=methods
    return metrics


def run(args):
    from . import diagnostics, model
    options={"epochs":args.epochs,"patience":args.patience,"batch_size":args.batch_size,"seed":SEED,"device":args.device}
    development,evaluation,source=load_data(args.canton_root,args.baseline_root,args.cache_root,model.INPUT_COLUMNS)
    receipt={"sources":source,"features":list(model.INPUT_COLUMNS),"options":options,
             "source_sha256":{"experiment":sha(Path(__file__)),"model":sha(Path(model.__file__)),
                              "diagnostics":sha(Path(diagnostics.__file__))}}
    output=args.output
    if output.exists():
        stored=read(output/"summary.json")
        expect(stored["inputs"],receipt,"Existing T8 study")
        for name,digest in stored["files"].items():
            expect(sha(output/name),digest,f"Existing {name}")
        return stored
    holdout=assign_validation(development)
    held=development.region.isin(holdout)
    cols=["id","region",*model.INPUT_COLUMNS,"T5_error_km"]
    train=development.loc[~held,cols].reset_index(drop=True)
    validation=development.loc[held].copy().reset_index(drop=True)
    validation["cohort"]="development_validation"
    print("T8 validation cantons",holdout,"training",len(train),"validation",len(validation),flush=True)
    preliminary,first_history=model.fit(train,validation.loc[:,cols],**options)
    best=int(first_history["best_epoch"])
    if not 1<=best<=args.epochs:
        raise ValueError("Invalid selected epoch")
    valid_scored=score(preliminary,validation,train,"development_validation",args.device)
    del preliminary
    print("T8 final fit",len(development),"photos,",best,"epochs",flush=True)
    final,full_history=model.fit(development.loc[:,cols],**{**options,"epochs":best})
    test_scored=score(final,evaluation,development,"final_evaluation",args.device)
    predictions=pd.concat([valid_scored,test_scored],ignore_index=True)
    if predictions.id.duplicated().any():
        raise ValueError("Repeated evaluation photo across validation or test")
    report={
        "inputs":receipt,
        "target":"T5 great-circle distance to the true location in km. Each row is one original query image.",
        "protocol":"T8 only receives signals available from T5 at inference. Its internal checkpoint selection "
          "holds out complete development cantons; its final training includes all 24 development cantons. "
          "Graubünden and official tests never select epochs or model weights. The frozen upstream Gao encoder "
          "could have seen photos in internal development cantons during its original supervised training; "
          "official Ticino was outside its training set. Official test performance has previously been inspected.",
        "metrics_definition":"RMSE and MAE concern estimates of T5 error, not coordinate accuracy. Bias is estimated "
          "minus observed km. Calibration uses quantiles of the estimates within each evaluation cohort; identical "
          "scores stay together. Mean and median baselines are fitted on the training rows for that stage. "
          "T7 comparisons may also use T4 and are reported only for matching IDs and identical T5 outputs.",
        "selection":{"validation_cantons":holdout,"training_rows":len(train),"validation_rows":len(validation),
                     "training_ids_sha256":id_hash(np.sort(train.id)),"validation_ids_sha256":id_hash(np.sort(validation.id)),
                     "criterion":"validation RMSE (km)","best_epoch":best},
        "final_training":{"n":len(development),"regions":development.region.value_counts().sort_index().to_dict(),
                          "ids_sha256":id_hash(np.sort(development.id)),"target_mean_km":float(development.T5_error_km.mean()),
                          "target_median_km":float(development.T5_error_km.median())},
        "metrics":grouped_metrics(predictions),
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)/"study"
        stage.mkdir()
        model.save(final,stage/"T8.pt")
        predictions.to_parquet(stage/"predictions.parquet",index=False)
        history={"validation_selection":first_history,"final_refit":full_history}
        (stage/"history.json").write_text(json.dumps(history,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        report["files"]={item.name:sha(item) for item in sorted(stage.iterdir())}
        (stage/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        stage.rename(output)
    print("T8 results saved to",output,flush=True)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("canton-root","baseline-root","cache-root","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--epochs",type=int,default=80)
    cli.add_argument("--patience",type=int,default=8)
    cli.add_argument("--batch-size",type=int,default=512)
    run(cli.parse_args())
