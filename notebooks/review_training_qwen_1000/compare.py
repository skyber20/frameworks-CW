"""Одни и те же реальные отзывы, фолды и искажения, два состава синтетики."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from review_data import CASES, ROOT, OUT, read, write, key, load, hash_file
from review_stats import tab, group_bootstrap, interval, fold_interval
from figures import INK, SECONDARY, GRID, GREEN, ORANGE, save

OLD = ROOT/"reports/reviews_training_v4_1"
NAMES = ["Без обогащения", "156 ручных", "156 синтетических", "Ручные + 156 синт.",
         "Вся синтетика", "Ручные + вся синтетика"]


def get(folder, part, case):
    return read(folder/"runs"/f"{part}_{case}.json")


def main():
    cfg = read(OUT/"config.json")
    assert cfg == read(OLD/"config.json")
    assert read(OUT/"noise_plan.json") == read(OLD/"noise_plan.json")
    new = read(OUT/"splits.json")
    old = read(OLD/"splits.json")
    assert new["test"] == old["test"] and new["excluded_from_train"] == old["excluded_from_train"]
    assert new["validation"] == old["validation"]
    assert all(new["inputs"][k]==v for k,v in old["inputs"].items() if k.startswith("data/processed"))
    cvdiffs = {c:[] for c in CASES}
    identical = []
    checks = []
    for part, r in new["runs"].items():
        for k in ("R","H","eval"):
            assert r[k] == old["runs"][part][k]
        for c in CASES:
            a,b = get(OLD,part,c),get(OUT,part,c)
            assert a["predictions"]["ids"]==b["predictions"]["ids"] and a["predictions"]["y"]==b["predictions"]["y"]
            assert all(a[k]==b[k] for k in ("feature_hash","init_hash","config_hash","parameters"))
            if c in ("R","RH"):
                equal = all(a[k]==b[k] for k in ("trained_hash","predictions","history"))
                if part=="final":
                    equal = equal and a["test"]==b["test"]
                identical.append(equal)
            if part!="final":
                cvdiffs[c].append(b["eval"]["macro_f1"]-a["eval"]["macro_f1"])
            checks.append(dict(case=c,run=part,n_original=a["n_train"],n_qwen=b["n_train"],
                               f1_original=a["eval"]["macro_f1"],f1_qwen=b["eval"]["macro_f1"],
                               delta=b["eval"]["macro_f1"]-a["eval"]["macro_f1"]))
    test = load()["test"]
    y = [r["label"] for r in test]
    groups = [key(r["text"]) for r in test]
    def test_info(folder):
        records = [get(folder,"final",c) for c in CASES]
        assert all(r["test_ids"] == new["test"] and r["test_y"]==y for r in records)
        predictions = [r["test"]["0"]["yhat"] for r in records]
        # Сбрасываем seed для каждой серии, чтобы обе получили идентичные бутстрэп-выборки.
        draw = group_bootstrap(y, predictions, groups, np.random.default_rng(cfg["bootstrap_seed"]),
                               cfg["bootstrap_repeats"])
        return records, draw
    prev, draws_old = test_info(OLD)
    curr, draws_new = test_info(OUT)
    table, classes = [], []
    for i,c in enumerate(CASES):
        a,b = prev[i],curr[i]
        qa,qb = a["test"]["0"],b["test"]["0"]
        sa,sb = qa["metrics"],qb["metrics"]
        cv = cvdiffs[c]
        cv_a = np.mean([r["f1_original"] for r in checks if r["case"]==c and r["run"]!="final"])
        cv_b = np.mean([r["f1_qwen"] for r in checks if r["case"]==c and r["run"]!="final"])
        lo,hi=interval(draws_new[:,i,0]-draws_old[:,i,0])
        cl,ch=fold_interval(cv)
        right_a = np.array(qa["yhat"]) == y
        right_b = np.array(qb["yhat"]) == y
        table.append(dict(case=c, rows_v41=a["n_train"], rows_qwen=b["n_train"],
            cv_v41=float(cv_a),cv_qwen=float(cv_b),cv_delta=float(np.mean(cv)),cv_low=cl,cv_high=ch,
            folds_won=sum(d>0 for d in cv), folds_lost=sum(d<0 for d in cv),
            test_v41=sa["macro_f1"], test_qwen=sb["macro_f1"],test_delta=sb["macro_f1"]-sa["macro_f1"],
            test_low=lo,test_high=hi,accuracy_v41=sa["accuracy"],accuracy_qwen=sb["accuracy"],
            errors_fixed=int((~right_a & right_b).sum()),errors_added=int((right_a & ~right_b).sum()),
            noise20_v41=a["test"]["20"]["metrics"]["macro_f1"],noise20_qwen=b["test"]["20"]["metrics"]["macro_f1"],
            time_v41=a["wall_s"],time_qwen=b["wall_s"],steps_v41=a["steps"],steps_qwen=b["steps"]))
        for lab,score in sa["f1_per_class"].items():
            other=sb["f1_per_class"][lab]
            classes.append(dict(case=c,label=lab,v41=score,qwen=other,delta=other-score))
    tab("vs_v4_1.csv",table)
    tab("vs_v4_1_classes.csv",classes)
    tab("vs_v4_1_by_run.csv",checks)
    write(OUT/"vs_v4_1.json",dict(cases=table,paired_replicates=cfg["bootstrap_repeats"],
         control_runs_equal=int(sum(identical)),control_runs=len(identical),
         same_data_splits=True, same_noise=True, same_init_and_tokenizers=True,
         original_config=hash_file(OLD/"config.json"), original_splits=hash_file(OLD/"splits.json")))
    print("Полное совпадение контрольных запусков",sum(identical),"/",len(identical))
    plot(table)


def plot(rows):
    fig,axes=plt.subplots(1,2,figsize=(14,6.3),sharey=True)
    fig.subplots_adjust(top=.729,left=.231,bottom=.164,right=.975,wspace=.16)
    fig.text(.032,.943,"Как изменился Macro-F1 после замены синтетики",weight="bold",fontsize=19,va="top")
    fig.text(.032,.86,"Изменение в процентных пунктах относительно версии 4.1. Справа от нуля выше результат с Qwen.",
             color=SECONDARY,fontsize=11.5,va="top")
    variants=rows[2:]
    span=2*np.ceil(max(abs(r[metric+"_"+end]*100) for r in variants for metric in ("cv","test")
                       for end in ("low","high"))/2)+.9
    for a,metric,title in zip(axes,("cv","test"),("Среднее по пяти фолдам","600 реальных отзывов теста")):
        a.set_title(title,fontsize=13,weight="bold",color=INK,pad=15)
        a.set_xlim(-span,span)
        a.set_ylim(3.54,-.54)
        a.set_yticks(range(4),NAMES[2:])
        stop=int(span//2)*2
        step=2 if stop<10 else 4
        a.set_xticks(range(-int(stop/step)*step,int(stop/step)*step+1,step))
        a.tick_params(axis="y",pad=12)
        a.grid(axis="x",color=GRID,lw=.8)
        a.set_axisbelow(True)
        a.axvline(0,color=SECONDARY,lw=1.3)
        for j,r in enumerate(variants):
            if j%2==0:
                a.axhspan(j-.49,j+.49,color="#F4F7FA",zorder=-2)
            v,l,h=[r[metric+"_"+k]*100 for k in ("delta","low","high")]
            color=GREEN if v>0 else ORANGE
            a.plot([l,h],[j+.1,j+.1],color=color,lw=2)
            a.plot([l,h],[j+.1,j+.1],"|",color=color,ms=8)
            a.scatter(v,j+.1,s=85,color=color,edgecolor="white",linewidth=1.3,zorder=3)
            a.text(v,j-.175,f"{v:+.2f}".replace(".",",").replace("-","−"),ha="center",va="center",
                   color=INK,weight="bold",fontsize=11)
    fig.text(.032,.065,"В двух нижних строках сравниваются 1 000 перефразирований Qwen и 3 000 смешанных примеров v4.1.",color=SECONDARY,fontsize=10.5)
    fig.text(.032,.025,"Линии показывают парные 95%-е интервалы разности. Для фолдов интервалы приближённые.",color=SECONDARY,fontsize=10.5)
    save(fig,"vs_v4_1.png")


if __name__ == "__main__":
    main()
