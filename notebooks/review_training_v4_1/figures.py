"""Графики из сохранённых результатов. Перезапуск обучения не требуется."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from review_data import OUT, CASES, read

NAMES = ["Без обогащения", "+ 156 ручных", "+ 156 синтетических",
         "+ 156 ручных и 156 синт.", "+ 3 000 синтетических", "+ 156 ручных и 3 000 синт."]
INK, SECONDARY, GRID = "#142F45", "#506579", "#DFE7ED"
BLUE, GREEN, ORANGE = "#3569A6", "#087F75", "#C35623"
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK, "axes.labelcolor":SECONDARY,
                     "xtick.color":SECONDARY, "ytick.color":SECONDARY, "font.size":11,
                     "axes.spines.top":False, "axes.spines.right":False, "axes.spines.bottom":False,
                     "axes.spines.left":False,"xtick.major.size":0, "ytick.major.size":0})


def fmt(x, n=1):
    return f"{x:.{n}f}".replace(".", ",")


def panel(fig, title, description):
    fig.text(0.042,0.954,title,ha="left",va="top",weight="bold",fontsize=19)
    fig.text(0.042,0.886,description,ha="left",va="top",color=SECONDARY,fontsize=11.5)


def save(fig, file):
    fig.savefig(OUT/file, dpi=150,facecolor="white")
    plt.close(fig)


def scores(table):
    fig, axes = plt.subplots(1,2,figsize=(13.5,6.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.271,right=.975,bottom=.122,top=.744,wspace=.1)
    panel(fig,"Распознавание тональности отзывов",
          "Macro-F1 в процентах. Отрезки показывают 95%-е доверительные интервалы.")
    lo = np.floor(100*min(table.cv_macro_f1_low.min(),table.test_macro_f1_low.min()))-1
    hi = np.ceil(100*max(table.cv_macro_f1_high.max(),table.test_macro_f1_high.max()))+3.1
    for a, what, title, color in zip(axes,["cv","test"],["Среднее по пяти фолдам","Тест на 600 реальных отзывах"],[BLUE,GREEN]):
        a.set_title(title,fontsize=13,pad=11,weight="bold",color=color)
        a.set_xlim(lo,hi)
        a.set_ylim(5.53,-.53)
        a.set_xticks(np.arange(np.ceil(lo/5)*5,hi,5))
        a.set_yticks(range(6),NAMES)
        a.tick_params(axis="y",pad=12)
        a.grid(axis="x",color=GRID,linewidth=.7)
        a.set_axisbelow(True)
        for i, (_,r) in enumerate(table.iterrows()):
            if i%2==0:
                a.axhspan(i-.47,i+.47,color="#F4F7FA",zorder=-2)
            v,l,h = [100*r[what+"_macro_f1"+s] for s in ("","_low","_high")]
            a.plot([l,h],[i,i],color=color,lw=2.2)
            a.plot([l,h],[i,i],"|",color=color,ms=8)
            a.scatter(v,i,s=80,c=color,edgecolors="white",lw=1.5,zorder=3)
            a.annotate(fmt(v,2),(h,i),xytext=(7,0),textcoords="offset points",ha="left",va="center",
                       weight="bold",fontsize=10.2)
    fig.text(.042,.029,"Для фолдов использован приближённый t-интервал. Для теста — 5 000 повторов группового бутстрэпа.",
             color=SECONDARY,fontsize=10)
    save(fig,"macro_f1.png")


def learning(history, metric, final):
    loss = metric=="loss"
    fig, axes = plt.subplots(2,3,figsize=(13.5,7.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.077,right=.974,bottom=.103,top=.731,wspace=.129,hspace=.365)
    title = "Функция потерь по эпохам" if loss else "Доля верных ответов по эпохам"
    descr = "Итоговые модели. Проверка на 600 отзывах validation." if final else "Средние значения по пяти фолдам. Проверка на отложенной части каждого фолда."
    panel(fig,title,descr+"  "+("Меньше — лучше." if loss else "Больше — лучше."))
    view = history[history.run.eq("final")==final]
    items = [("train",BLUE,"Весь обучающий набор","-"),("real",GREEN,"Исходные из train","--"),
             ("eval",ORANGE,"Проверка","-")]
    handles = [Line2D([0],[0],lw=2.4,color=c,ls=ls,label=label) for _,c,label,ls in items]
    fig.legend(handles=handles,bbox_to_anchor=(.038,.83),loc="upper left",frameon=False,ncol=3,fontsize=11)
    for i,(a,case) in enumerate(zip(axes.flat,CASES)):
        h = view[view.case.eq(case)].groupby("epoch").mean(numeric_only=True)
        a.set_title(NAMES[i],color=INK,pad=9,weight="bold",fontsize=11.5)
        for k,c,_,ls in items:
            if case=="R" and k=="real":
                continue
            y = h[k+"_"+metric]*(1 if loss else 100)
            a.plot(h.index,y,color=c,lw=2 if k!="real" else 1.75,ls=ls,marker="o" if k=="eval" else None,
                   markersize=3.7,clip_on=False)
        a.set_xticks([1,2,4,6,8,10])
        a.set_xlim(.85,10.15)
        a.grid(axis="y",color=GRID)
        a.set_axisbelow(True)
        a.tick_params(labelsize=9.5)
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:fmt(x,1 if loss else 0)))
        if i%3==0:
            a.set_ylabel("Кросс-энтропия" if loss else "Accuracy, %",fontsize=10)
        if i>=3:
            a.set_xlabel("Эпоха",fontsize=10)
    axes[0,0].set_ylim(0 if loss else max(0,axes[0,0].get_ylim()[0]-2), None if loss else 101)
    save(fig,("final_" if final else "cv_")+metric+".png")


def perturbations(noise):
    arr = noise.pivot(index="case",columns="pct",values="macro_f1").loc[list(CASES),[0,5,10,20]]
    fig, a = plt.subplots(figsize=(12.8,6.2))
    fig.subplots_adjust(left=.29,right=.965,top=.72,bottom=.1)
    panel(fig,"Как меняется Macro-F1 при опечатках",
          "В выбранных словах переставлены две соседние буквы. Все модели получают одинаковые искажения.")
    data = arr.to_numpy()*100
    diff = data-data[:,0,None]
    cmap = LinearSegmentedColormap.from_list("delta",["#9C3915","#F3B58D","#FBF0E6","#F0F4F7","#C6E4DD","#208575","#075A54"])
    lim = max(np.abs(diff).max(),1.)
    a.imshow(diff,aspect="auto",cmap=cmap,vmin=-lim,vmax=lim)
    a.set_yticks(range(6),NAMES)
    a.set_xticks(range(4),["Чистый тест","5% слов","10% слов","20% слов"])
    a.xaxis.tick_top()
    a.tick_params(pad=10)
    for i in range(6):
        for j in range(4):
            txt = fmt(data[i,j],2)+"%"
            if j:
                txt += "  ("+fmt(diff[i,j],2).replace("-","−")+")" if diff[i,j]<0 else "  (+"+fmt(diff[i,j],2)+")"
            a.text(j,i,txt,ha="center",va="center",fontsize=11.2,weight="bold" if j==0 else "normal",
                   color="white" if abs(diff[i,j])>.77*lim else INK)
    for i in range(1,6):
        a.axhline(i-.5,color="white",lw=3)
    for j in range(1,4):
        a.axvline(j-.5,color="white",lw=3)
    fig.text(.042,.035,"В скобках указано изменение в процентных пунктах к чистому тесту. Доля искажений считается по подходящим словам.",
             color=SECONDARY,fontsize=10)
    save(fig,"noise.png")


def confusion():
    fig,axes=plt.subplots(2,3,figsize=(13.5,8.25))
    fig.subplots_adjust(left=.073,right=.965,top=.765,bottom=.11,wspace=.28,hspace=.45)
    panel(fig,"Матрицы ошибок на чистом тесте","Строка — истинная тональность, столбец — прогноз. В каждом классе по 200 реальных отзывов.")
    cmap=LinearSegmentedColormap.from_list("class",["#F2F6F9","#C7DFE8","#508CA3","#13516B"])
    labels=["Отриц.","Нейтр.","Полож."]
    for i,(a,case) in enumerate(zip(axes.flat,CASES)):
        m=np.array(read(OUT/"runs"/f"final_{case}.json")["test"]["0"]["metrics"]["confusion"])
        a.imshow(m,cmap=cmap,vmin=0,vmax=200,aspect="auto")
        for (y,x),value in np.ndenumerate(m):
            a.text(x,y,str(value),va="center",ha="center",weight="bold",color=INK if value<139 else "white",fontsize=12)
        a.set_title(NAMES[i],fontsize=11.5,color=INK,weight="bold",pad=9)
        a.set_xticks(range(3),labels)
        a.set_yticks(range(3),labels)
        a.tick_params(labelsize=9.5,pad=6)
    save(fig,"confusion.png")


def main():
    scores(pd.read_csv(OUT/"summary.csv"))
    history = pd.read_csv(OUT/"history.csv")
    for final in (True,False):
        for metric in ("loss","accuracy"):
            learning(history,metric,final)
    perturbations(pd.read_csv(OUT/"noise.csv"))
    confusion()


if __name__ == "__main__":
    main()
