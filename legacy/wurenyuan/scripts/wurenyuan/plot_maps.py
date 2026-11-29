import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from compare import split

FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT_PATH).get_name(),
                     'axes.unicode_minus':False,'axes.titlesize':12,'axes.labelsize':10,
                     'xtick.labelsize':9,'ytick.labelsize':9,'axes.edgecolor':'#aebbc3',
                     'axes.labelcolor':'#2b414e','xtick.color':'#42525d','ytick.color':'#42525d'})
BLUE=np.array([.10,.72,.91])
ORANGE=np.array([1.,.52,.14])
BASE=np.array([.038,.071,.10])
WHITE=np.array([.94,.96,.98])


def raster(a,b,xlim,ylim,step):
    nx=int(np.ceil((xlim[1]-xlim[0])/step)); ny=int(np.ceil((ylim[1]-ylim[0])/step))
    layers=[]
    for p in [a,b]:
        hist,_,_=np.histogram2d(p[:,1],p[:,0],bins=(ny,nx),range=[ylim,xlim])
        layers.append(np.minimum(1.,np.log1p(hist)/np.log(4))**.65)
    aa,bb=(v[...,None] for v in layers)
    return np.clip(BASE + aa*(BLUE-BASE) + bb*(ORANGE-BASE) + np.minimum(aa,bb)*(WHITE-ORANGE-BLUE+BASE),0,1)


def place(ax,im,xlim,ylim):
    ax.imshow(im,extent=[*xlim,*ylim],origin='lower',interpolation='nearest',aspect='equal')
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_facecolor(BASE)
    ax.set_axisbelow(False); ax.tick_params(length=3)
    ax.spines[['top','right','left','bottom']].set_visible(False)


def draw(real,sim,dr,ds,tf,manifest,out):
    fig=plt.figure(figsize=(15.5,9.1),facecolor='#fafbfc')
    grid=fig.add_gridspec(2,3,top=.84,bottom=.13,left=.060,right=.972,wspace=.23,hspace=.43,height_ratios=[1.35,.80])
    views=[fig.add_subplot(grid[0,i]) for i in range(3)]
    section=fig.add_subplot(grid[1,:2]); cdf=fig.add_subplot(grid[1,2])
    fig.text(.059,.955,'无人院实采与仿真雷达点云',fontsize=23,color='#182d39',weight='bold',va='top')
    fig.text(.060,.895,'同一世界坐标系，未追加配准。平面图选取世界高度 0.1 至 4 米的回波，突出墙体与柱体。',fontsize=11,color='#42525d')
    layers=[p[(p[:,2]>.1)&(p[:,2]<4),:2] for p in (real,sim)]
    minxy=np.minimum(layers[0].min(0),layers[1].min(0));maxxy=np.maximum(layers[0].max(0),layers[1].max(0))
    # Keep matching camera/framing for all three plan images.
    xlim=[float(np.floor((minxy[0]-1)/5)*5),float(np.ceil((maxxy[0]+1)/5)*5)]
    ylim=[float(np.floor((minxy[1]-1)/5)*5),float(np.ceil((maxxy[1]+1)/5)*5)]
    zero=np.empty((0,2))
    for ax,choices,title in zip(views,[(layers[0],zero),(zero,layers[1]),tuple(layers)],
                                ['实采  /  FAST-LIO2 主扫描','仿真  /  RTX LiDAR','叠加  /  共同覆盖与缺失区域']):
        place(ax,raster(*choices,xlim,ylim,.16),xlim,ylim)
        ax.set_title(title,loc='left',pad=8,weight='bold',color='#223a48')
        ax.set_xlabel('世界 X（米）'); ax.set_ylabel('世界 Y（米）')
    stations=[x.get('position_world_m') for x in manifest.get('stations',[]) if isinstance(x,dict)]
    st=np.asarray([p for p in stations if p is not None],dtype=float)
    if len(st):
        views[1].scatter(st[:,0],st[:,1],s=13,marker='o',facecolor='#cbf494',edgecolor='#102a39',linewidth=.45,label='扫描站位',zorder=3)
        views[1].legend(loc='lower left',frameon=True,framealpha=.9,fontsize=8)
    t=np.deg2rad(0.4)
    def extract(p):
        long_axis=p[:,0]*np.cos(t)+p[:,1]*np.sin(t)
        across=-p[:,0]*np.sin(t)+p[:,1]*np.cos(t)
        mask=(across>-5)&(across<-1)
        return np.stack((long_axis[mask],p[mask,2]),axis=1)
    a,b=extract(real),extract(sim)
    # Preserve a physical, equal-axis section; exclude only out-of-frame exterior.
    xsec=[-38.,38.];ysec=[-2.,14.]
    place(section,raster(a,b,xsec,ysec,.09),xsec,ysec)
    section.set_title('主馆纵剖面  /  地面、立柱与屋架',loc='left',weight='bold',color='#223a48',pad=8)
    section.set_xlabel('沿主馆长轴（米）');section.set_ylabel('世界 Z（米）')
    hr,_=split(real,tf);hs,_=split(sim,tf)
    xmax=1.;grid_d=np.linspace(0.,xmax,200)
    for d,h,color,name in [(dr,hr,'#1382a2','实采 → 仿真'),(ds,hs,'#ba5a11','仿真 → 实采')]:
        v=np.sort(d[h]);rat=np.searchsorted(v,grid_d,side='right')/max(1,len(v))
        cdf.plot(grid_d*100,rat*100,color=color,lw=2,label=name)
    cdf.axvline(25,color='#62737c',ls=':',alpha=.7,lw=1)
    cdf.set_xlim(0,100);cdf.set_ylim(0,100)
    cdf.set_title('主馆  /  最近点距离分布',loc='left',weight='bold',color='#223a48',pad=8)
    cdf.set_facecolor('#fafbfc');cdf.spines[['top','right']].set_visible(False)
    cdf.set_axisbelow(True);cdf.grid(axis='y',color='#d9e0e3',lw=.7)
    cdf.set_xlabel('距离阈值（厘米）');cdf.set_ylabel('阈值内体素（%）');cdf.legend(loc='lower right',frameon=False,fontsize=9)
    handles=[Patch(facecolor=BLUE,label='实采回波'),Patch(facecolor=ORANGE,label='仿真回波'),Patch(facecolor=WHITE,edgecolor='#768992',label='同一投影像素均有回波')]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.057,.032),ncol=3,frameon=False,fontsize=10)
    fig.savefig(out/'real_vs_isaac.png',dpi=155,facecolor=fig.get_facecolor())
    plt.close(fig)
