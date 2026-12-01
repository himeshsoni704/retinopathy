"""Fit an image-level missing-evidence MVP on explicit fit/cal/test observation rows."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .attention_cache import atomic_json, checked_cache
from .missing_evidence import MissingEvidenceModel, image_weights, validate_table
from .training import digest


def run(table_path, out):
    table = pd.read_csv(table_path,dtype={"patient":str,"image":str})
    validate_table(table)
    if set(table.split)!={"fit","cal","test"}:
        raise ValueError("Need nonempty fit, cal and held-out test patient roles")
    if "observed" not in table:
        raise ValueError("Supply detector observed counts separately from annotation counts")
    if not np.array_equal(table.observed.to_numpy(),(table.detected+table.false_positives).to_numpy()):
        raise ValueError("Observed counts disagree with detection assignment")
    checked_cache(out,dict(input=digest(table_path),code={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")}))
    if (out/"complete.json").exists():
        return
    model = MissingEvidenceModel().fit(table[table.split=="fit"],table[table.split=="cal"])
    # Prediction deliberately receives no annotation counts.
    prediction = model.predict(table.drop(columns=["annotated","detected","false_positives"]))
    prediction.to_csv(out/"predictions.csv",index=False)
    temporary = out/"model.partial"
    joblib.dump(model,temporary)
    temporary.replace(out/"model.joblib")
    metrics = []
    for (split,lesion), group in table.groupby(["split","lesion"]):
        pred = prediction.loc[group.index]
        take = group.annotated>0
        q = pred.loc[take,"q"].to_numpy().clip(1e-8,1-1e-8)
        fraction = (group.loc[take,"detected"]/group.loc[take,"annotated"]).to_numpy()
        w = image_weights(group.loc[take]) if take.any() else None
        metrics.append(dict(split=split,lesion=lesion,patients=group.patient.nunique(),
            q_brier=float(np.average(fraction*(1-q)**2+(1-fraction)*q**2,weights=w)) if take.any() else None,
            q_log_loss=float(np.average(-fraction*np.log(q)-(1-fraction)*np.log1p(-q),weights=w)) if take.any() else None,
            count_mae=float(np.average(abs(pred.expected_count-group.annotated),weights=image_weights(group))),
            missing_mae=float(np.average(abs(pred.expected_missing-(group.annotated-group.detected)),weights=image_weights(group)))))
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    atomic_json(out/"complete.json",dict(status="complete",scope="image-level supervised research MVP",
        model_sha256=digest(out/"model.joblib"),
        limitation="Not spatial visibility, natural paired validation, or guaranteed posterior coverage."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.table,a.out)
