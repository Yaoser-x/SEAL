from figure_style import *
import pandas as pd
def load(name):
    return pd.read_csv(FIGURES / (name+'.csv'))
conds=['Clean','Single-Faulty-Peer + Delay','Ramp Drift + Delay','All-Faulty','Startup Bias','Random Walk','AR(1)','Non-Recurrent Bias','Eight-condition mean']
labels=['Clean','Mixed','Ramp','All','Entry','Walk','AR(1)','Distinct','Mean']
domains=['OPV2V','V2XSet','V2X-Sim 2.0','CooperScene','V2X-Real','V2V4Real','V2X-Seq-SPD']


def domain():
    t=load('domains').set_index(['scope','condition'])
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.92))
    fig.subplots_adjust(left=.175,right=.98,top=.88,bottom=.235,wspace=.42)
    domain_key(fig)
    for j,ax in enumerate(axs):
        axes_setup(ax, categorical=True)
        ds=domains+['Simulation mean (3)','Road mean (4)','Unfitted road (3)'] if not j else labels
        for i,name in enumerate(ds):
            idx=('road-4',conds[i]) if j else ((domains+['simulation-3','road-4','road-3'])[i],conds[1])
            v=t.loc[idx]
            interval(ax,i,v.local,v.local_lo,v.local_hi,j or i in (3,4,5,6,8,9))
        ax.set_yticks(range(len(ds)),ds)
        ax.set_ylim(len(ds)-.5,-.5)
        ax.axhline(7.5 if j else 6.5,color=FRAME,lw=.6)
        ax.set_ylabel('Condition' if j else 'Dataset')
        ax.set_xlabel(GAIN)
        if j:
            ax.set_xlim(-1.8,4.6)
            ax.set_xticks(range(-1,5))
        else:
            ax.set_xlim(-2.4,16)
            ax.set_xticks(range(-2,17,2))
        panel(fig,ax,'ab'[j],['Mixed by dataset','Recorded road datasets by condition'][j])
    export(fig,'fig4_domains')

def blind():
    c=load('curves').query("condition=='Mixed'")
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.69))
    fig.subplots_adjust(left=.075,right=.982,bottom=.25,top=.86,wspace=.14)
    for i,ax in enumerate(axs):
        axes_setup(ax)
        group=c[c.scope==['All-7','Road-3'][i]]
        for name,short in [
            ('SEAL','SEAL'),
            ('Const-Vel + Age-Drop [Dev Mixed]','CV+age (M)'),
            ('Source Isolation Mixed','SI (M)'),
            ('CoAlign + motion/fallback [Dev Mixed]','CoAlign+m/f (M)'),
            ('HERO-style','HERO-style'),
            ('Top-K Late','Top-K Late')]:
            v=group[group.arm==(name+'/common')].sort_values('budget')
            assert len(v)==8 and v.value.between(0,35).all()
            curve(ax,v.budget,v.value,short)
            if name=='SEAL':
                assert v.hi_95.max()<35
                band(ax,v.budget.to_numpy(),v.lo_95.to_numpy(),v.hi_95.to_numpy())
        ax.set_ylim(0,35)
        ax.set_yticks(range(0,36,5))
        ax.set_xlim(0.0,2.08)
        ax.set_xticks([0.0,0.5,1.0,1.5,2.0],['0.0','0.5','1.0','1.5','2.0'])
        if i==0:
            ax.set_ylabel('Exclusive-view recall (%)')
        ax.set_xlabel('False positives per frame')
        panel(fig,ax,'ab'[i],['All seven datasets','Unfitted road datasets (3)'][i])
    method_key(fig,axs[0])
    export(fig,'fig5_blind')

if __name__=='__main__':
    domain()
    blind()
