import numpy as np, pathlib, json, math, hashlib, datetime
b=pathlib.Path(r"D:\Deepseek Harness\smart-grid-security\Rec-AD")
r=b/"code"/"results_tt_ablation"
def arm_stats(arm):
    out=[]
    for s in range(5):
        p=r/f"p5_s{s}"/f"bundle_{arm}"/"scores.npz"
        d=np.load(p)
        vl=d["val_logits"]; vb=d["val_label"]==0
        thr=float(np.quantile(vl[vb],0.99))
        val_fpr=float((vl[vb]>=thr).mean())
        tl=d["logits"]; tb=d["label"]==0; ta=d["attack_type"]
        fam={int(k):float((tl[ta==k]>=thr).mean()) for k in np.unique(ta[ta!=0])}
        out.append({"seed":s,"threshold":thr,"realized_validation_fpr":val_fpr,
                    "test_fpr":float((tl[tb]>=thr).mean()),
                    "test_stealthy":fam.get(2),"test_random":fam.get(1),"test_redist":fam.get(3)})
    return out
dense=arm_stats("per_column_dense"); tt=arm_stats("tt_offset")
d=np.array([t["test_stealthy"]-x["test_stealthy"] for x,t in zip(dense,tt)])
n=len(d); mean=float(d.mean()); sd=float(d.std(ddof=1))
ci_two=[mean-2.776*sd/math.sqrt(n), mean+2.776*sd/math.sqrt(n)]
lower_one=mean-2.132*sd/math.sqrt(n)
margin=-0.01
sources=[]
for s in range(5):
    for arm in ("per_column_dense","tt_offset"):
        p=r/f"p5_s{s}"/f"bundle_{arm}"/"scores.npz"
        sources.append({"path":str(p.relative_to(b)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size})
res={"primary_endpoint":"stealthy detection at validation-selected 1% FPR",
 "margin_pp":-1.0,"n_seeds":n,"dense":dense,"tt":tt,
 "paired_diff_mean":mean,"paired_diff_sd":sd,"paired_diff_values":d.tolist(),
 "ci95_two_sided":ci_two,"ci95_one_sided_lower":lower_one,"ci95_one_sided_upper":None,
 "ni_established":bool(lower_one>=margin),
 "interpretation":"non-inferiority not established" if lower_one<margin else "established",
 "generated_at":datetime.datetime.now().astimezone().isoformat(),"sources":sources}
jp=r/"matched_fpr_paired.json"; jp.write_text(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
print(json.dumps({"mean":mean,"sd":sd,"ci_two":ci_two,"lower_one":lower_one,"ni":res["ni_established"],"json":str(jp)},ensure_ascii=False))
