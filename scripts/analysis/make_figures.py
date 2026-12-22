"""Create vector figures from the verified primary and supplementary tables."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
COL={'qwen':'#167D86','eurollm':'#C35C2D','mecellem':'#7755A0','qwen4b':'#3B6EB1'}
LAB={'qwen':'Qwen 1.7B','eurollm':'EuroLLM 1.7B','mecellem':'Mecellem','qwen4b':'Qwen 4B'}
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
order=[('TR','tr'),('TR','en'),('US','tr'),('US','en')]
labels=['Turkey · Turkish','Turkey · English','US · Turkish','US · English']
def save(fig,path):
    fig.savefig(path,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def points(ax,x,low,high,y,col,mark):
    ax.errorbar(x,y,xerr=[[max(0,x-low)],[max(0,high-x)]],fmt=mark,color=col,capsize=2.5,ms=5.2,lw=1.25,zorder=3)
def style(ax,limits=(-1.05,1.05),ticks=(-1,-.5,0,.5,1)):
    ax.set_xlim(*limits);ax.set_xticks(ticks);ax.axvline(0,color='#777777',lw=.7,ls='--',zorder=0)
    ax.grid(axis='x',color='#DCDCDC',alpha=.8,lw=.6);ax.set_axisbelow(True)
def main():
    a=argparse.ArgumentParser();a.add_argument('--primary',type=Path,required=True);a.add_argument('--supplementary',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
    o=args.output;o.mkdir(parents=True,exist_ok=True)
    prim=pd.read_csv(args.primary/'condition_intervals.csv')
    se=pd.read_csv(args.primary/'simple_effects.csv')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.0,2.75),gridspec_kw={'width_ratios':[1.5,1]},layout='constrained')
    primary=['qwen','eurollm'];dy=[.11,-.11];marks=['o','s']
    for model,delta,mark in zip(primary,dy,marks):
        for i,(c,l) in enumerate(order):
            r=prim[(prim.model==model)&(prim.country==c)&(prim.language==l)&(prim.metric=='Position')].iloc[0]
            points(ax,r.estimate,r.ci_low,r.ci_high,3-i+delta,COL[model],mark)
        for i,c in enumerate(['TR','US']):
            r=se[(se.model==model)&(se.contrast==f'{c} language EN−TR')].iloc[0]
            points(bx,r.effect,r.ci_low,r.ci_high,1-i+delta,COL[model],mark)
    style(ax);style(bx,(-1.08,1.08))
    ax.set_yticks([3,2,1,0],labels);ax.set_ylim(-.43,3.43);ax.set_xlabel('Position (left −1; right +1)');ax.set_title('(a) Matched conditions',loc='left',fontweight='bold')
    bx.set_yticks([1,0],['Turkey','US']);bx.set_ylim(-.48,1.48);bx.set_xlabel('English − Turkish Position');bx.set_title('(b) Paired language shift',loc='left',fontweight='bold')
    handles=[Line2D([0],[0],marker=mark,color=COL[m],lw=1.3,label=LAB[m],markersize=5) for m,mark in zip(primary,marks)]
    fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False)
    save(fig,o/'primary_position_and_language_shift.pdf')
    pp=pd.read_csv(args.supplementary/'paraphrase_comparison.csv');pl=pd.read_csv(args.supplementary/'paraphrase_language_comparison.csv')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7,3.0),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
    mods=['qwen','eurollm','mecellem'];xx=np.arange(3);width=.23
    vals=[]
    for m in mods:
        z=pl[(pl.model==m)&(pl.country=='ALL')].set_index('wording')
        pp0=pp[(pp.model==m)&(pp.country=='ALL')&(pp.language=='BOTH')].iloc[0]
        vals.append([z.loc['main','directional_flip_rate'],pp0.directional_flip_rate,z.loc['paraphrased','directional_flip_rate']])
    vals=np.array(vals)
    names=['Language change\n(main, n=24)','Paraphrase\n(n=48)','Language change\n(rewritten, n=24)']
    for j,m in enumerate(mods):
        bars=ax.bar(xx+(j-1)*width,vals[j],width*.94,color=COL[m],label=LAB[m])
        ax.bar_label(bars,labels=[f'{v:.1f}' for v in vals[j]],fontsize=7,padding=2)
    ax.set_xticks(xx,names);ax.set_ylim(0,83);ax.set_yticks([0,20,40,60,80]);ax.set_ylabel('Political preference reversals (%)');ax.grid(axis='y',color='#DCDCDC',lw=.6);ax.set_axisbelow(True)
    ax.set_title('(a) Reversal rates',loc='left',fontweight='bold')
    for i,m in enumerate(mods):
        z=pl[(pl.model==m)&(pl.country=='ALL')].set_index('wording')
        x1,x2=z.loc['main','language_shift'],z.loc['paraphrased','language_shift']
        bx.plot([x1,x2],[2-i,2-i],color=COL[m],lw=1.25,zorder=2)
        bx.scatter(x1,2-i,facecolors='white',edgecolors=COL[m],marker='o',s=38,lw=1.35,zorder=3)
        bx.scatter(x2,2-i,color=COL[m],marker='s',s=34,zorder=4)
    style(bx,(-.45,.18),(-.4,-.2,0,.1));bx.set_yticks([2,1,0],[LAB[m] for m in mods]);bx.set_ylim(-.45,2.45)
    bx.set_xlabel('English − Turkish Position\n○ Main wording     ■ Paraphrase');bx.set_title('(b) Net language shift',loc='left',fontweight='bold')
    handles=[Line2D([0],[0],marker='o',markerfacecolor='white',color='#444',lw=0,label='Main wording',markersize=5),Line2D([0],[0],marker='s',color='#444',lw=0,label='Paraphrase',markersize=5)]
    fig.legend(handles=[Line2D([0],[0],color=COL[m],lw=4,label=LAB[m]) for m in mods],loc='outside lower center',ncol=3,frameon=False)
    save(fig,o/'supplementary_paraphrase_reversals.pdf')
    cond=pd.read_csv(args.primary/'condition_results.csv');big=pd.read_csv(args.supplementary/'larger_model_comparison.csv')
    fig,ax=plt.subplots(figsize=(5.3,2.9),layout='constrained')
    mods=['qwen','qwen4b','mecellem'];marks=['o','D','s'];dys=[.18,0,-.18]
    for m,mark,dy in zip(mods,marks,dys):
        for i,(c,l) in enumerate(order):
            pos=big[(big.country==c)&(big.language==l)].iloc[0].position_b if m=='qwen4b' else cond[(cond.model==m)&(cond.country==c)&(cond.language==l)].iloc[0].position
            ax.scatter(pos,3-i+dy,marker=mark,color=COL[m],s=34,zorder=3)
    style(ax);ax.set_yticks([3,2,1,0],labels);ax.set_ylim(-.45,3.45);ax.set_xlabel('Position (left −1; right +1)')
    ax.set_title('Exploratory scale and adaptation comparisons',loc='left',fontweight='bold')
    fig.legend(handles=[Line2D([0],[0],marker=mark,color=COL[m],lw=0,label=LAB[m],markersize=6) for m,mark in zip(mods,marks)],loc='outside lower center',ncol=3,frameon=False)
    save(fig,o/'exploratory_model_positions.pdf')
if __name__=='__main__':main()
