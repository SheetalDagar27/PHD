#!/usr/bin/env python3
# Trains the version 3 site-risk model (24 features). The models that are averaged are taken from the leave-one-
#   family-out results of validate_v3.py when that file exists.
# Output: v3/10_scorer_v3/site_model_v3.joblib, model_card_v3.json
import csv, json, joblib, sklearn
from v3_common import *
X, y, vir, yns = build_training_data(False, 7)
print(f"TRAINING DATA: n={len(y)} positives={int(y.sum())} viruses={len(set(vir))}")
ms = make_models()
for m in ms.values(): m.fit(X, y)
use, card = ["lr", "rf"], {}
vf = f"{RES}/validation_lofo_v3.csv"
if os.path.exists(vf):
    rows = list(csv.DictReader(open(vf))); res = {}
    for k in ("lr", "rf", "avg"):
        r = [x for x in rows if x["model"] == k]
        if r: res[k] = dict(auc=float(np.mean([float(x["auc"]) for x in r])), precision=float(np.mean([float(x["precision_top10"]) for x in r])),
                            recall=float(np.mean([float(x["recall_top10"]) for x in r])), lift=float(np.mean([float(x["lift_top10"]) for x in r])), n=len(r))
    best = max(res, key=lambda k: res[k]["auc"]); use = ["lr", "rf"] if best == "avg" else [best]
    card = dict(validation="leave-one-family-out", results=res, chosen=best)
mdl = dict(lr=ms["lr"], rf=ms["rf"], use=use, feats=ALLF, version="v3", n_sites=len(y), n_pos=int(y.sum()), viruses=sorted(set(vir)),
           sklearn_version=sklearn.__version__, card=card)
joblib.dump(mdl, f"{OUT}/site_model_v3.joblib")
json.dump({k: v for k, v in mdl.items() if k not in ("lr", "rf")}, open(f"{OUT}/model_card_v3.json", "w"), indent=1, default=str)
print("models used for scoring:", use); print("saved model ->", f"{OUT}/site_model_v3.joblib")
