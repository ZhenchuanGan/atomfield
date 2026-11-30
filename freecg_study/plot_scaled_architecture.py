"""Publication diagram for the two-layer AtomField used on rMD17 aspirin.

The stacked overview and expanded computational block use the layout of ViSNet
Figure 1 as a reference (doi:10.1038/s41467-023-43720-2). All diagrams here
show AtomField's own computation and are drawn from scratch.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/freecg_paper/rMD17/aspirin/atomfield_scaled/c512_seed43/full500"
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
NORMAL = FontProperties(fname=FONT_DIR / "NotoSansCJK-Regular.ttc")
BOLD = FontProperties(fname=FONT_DIR / "NotoSansCJK-Bold.ttc")
INK, MUTED = "#1B2B38", "#516779"
BLUE, PALE = "#366CA5", "#E8F1FB"
TEAL, LIGHT = "#157F73", "#DEF3EB"
AMBER, CREAM = "#B57522", "#FFF1D5"


def txt(ax, x, y, s, size=13, *, color=INK, bold=False, ha="center"):
    return ax.text(x, y, s, ha=ha, va="center", color=color, fontsize=size,
                   fontproperties=BOLD if bold else NORMAL, linespacing=1.19, zorder=9)


def box(ax, x, y, w, h, *, face="white", edge=INK, rounding=7, lw=1.4):
    shape = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                           facecolor=face, edgecolor=edge, linewidth=lw, zorder=3)
    ax.add_patch(shape)
    return shape


def path(ax, points, *, arrow=True, color=INK, lw=1.5):
    """Orthogonal connectors, with a single arrow at the end of the last segment."""
    coords = np.asarray(points)
    ax.plot(coords[:,0], coords[:,1], color=color, solid_capstyle="butt",
            solid_joinstyle="round", linewidth=lw, zorder=2)
    if arrow:
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                     color=color, mutation_scale=11, linewidth=lw, shrinkA=0,
                     shrinkB=0, zorder=2.1))


def junction(ax, x, y, *, color=INK):
    ax.add_patch(Circle((x, y), 3.25, fc=color, ec=color, zorder=6))


def op(ax, x, y, s, r=14, size=16):
    ax.add_patch(Circle((x,y), r, facecolor="white", edgecolor=INK, lw=1.55, zorder=4))
    txt(ax,x,y-1,s,size)


def module(ax, x, y, w, h, caption, symbol, face, edge):
    box(ax,x,y,w,h,face=face,edge=edge)
    txt(ax,x+w/2,y+h*.32,caption,11.8,bold=True)
    txt(ax,x+w/2,y+h*.73,symbol,13.2)


def field_contours(ax, x, y, scale, color, second=False):
    """Level sets of a scalar Gaussian mixture on a 2D slice of a local field."""
    axis=np.linspace(-1.35,1.35,65)
    u,v=np.meshgrid(axis,axis)
    if second:
        f=.8*np.exp(-((u+.35)**2/.50+(v-.25)**2/.28))+.56*np.exp(-((u-.34)**2/.20+(v+.42)**2/.44))
    else:
        f=.8*np.exp(-((u+.38)**2/.32+(v+.12)**2/.35))+.67*np.exp(-((u-.36)**2/.44+(v-.22)**2/.16))
    ax.contourf(x+scale*u,y+scale*v,f,levels=[.16,.39,.63,.88,1.5],
                colors=[color]*4,alpha=.15,zorder=3)
    ax.contour(x+scale*u,y+scale*v,f,levels=[.16,.39,.63],colors=[color],linewidths=1.1,zorder=4)


def overlap_detail(ax):
    # Two differently located neighbor contributions after their alignment at i.
    x0,y0,w,h=473,359,944,123
    outline=box(ax,x0,y0,w,h,face="#FBFCFD",edge="#A1ADB5",rounding=7,lw=.9)
    outline.set_linestyle((0,(4,3)))
    outline.set_zorder(.5)
    ax.plot([1048,1048],[318,359],ls=(0,(3,3)),color="#9AA9B2",lw=1,zorder=1)
    txt(ax,495,395,"平方产生的交叉项",14.5,bold=True,ha="left")
    txt(ax,495,432,r"$2\gamma_\ell\, f_j(x)f_k(x)$",16.5,ha="left")
    for cx, color, label in ((785,TEAL,r"$f_j$"),(993,BLUE,r"$f_k$")):
        txt(ax,cx,461,label,13,color=color)
    q=np.linspace(-2.8,2.8,121)
    u,v=np.meshgrid(q,q)
    f=np.exp(-(((u+.35)/.89)**2+((v+.22)/.65)**2)/2)
    g=np.exp(-(((u-.50)/.77)**2+((v-.14)/.86)**2)/2)
    def levels(cx, values, color, fill):
        coords=(cx+37*u,406+21*v)
        lev=[.15,.40,.7,1.01] if fill else [.23,.5,.76]
        if fill:
            ax.contourf(*coords,values,levels=lev,colors=[color]*3,alpha=.29,zorder=4)
        ax.contour(*coords,values,levels=lev[:3],colors=[color],linewidths=1.25,zorder=5)
    levels(785,f,TEAL,True)
    levels(993,g,BLUE,True)
    txt(ax,889,407,r"$\times$",21)
    path(ax,[(1075,406),(1120,406)])
    cx=1238
    levels(cx,f,TEAL,False)
    levels(cx,g,BLUE,False)
    # Fill only levels of the product to show where the two fields coincide.
    ax.contourf(cx+37*u,406+21*v,f*g,levels=[.29,.46,.6,1.01],
                colors=["#F7DFAC","#F1C77C","#DCA55A"],zorder=6)
    ax.contour(cx+37*u,406+21*v,f*g,levels=[.29,.46],colors=[AMBER],linewidths=.85,zorder=7)
    txt(ax,cx,461,"同一位置的空间重叠",11.5,color=MUTED)


def draw_interaction(ax):
    # State and geometry at the input of one block. The long upper wire is the residual.
    for y,j,color,alt in ((161,"i",TEAL,False),(280,"j",BLUE,True)):
        field_contours(ax,449,y-2,33,color,alt)
        txt(ax,449,y+46,rf"$h_{{{j}}}^{{(\ell-1)}}(x)$",15,color=color)
    path(ax,[(491,161),(659,161)])
    path(ax,[(515,161),(515,85),(1367,85),(1367,182)])
    junction(ax,515,161)
    txt(ax,958,70,"自身场残差",12,color=MUTED)
    module(ax,659,131,114,60,"自身通道混合",r"$W_{\rm self}$",PALE,BLUE)
    module(ax,519,250,116,60,"平移到原子 i",r"$x-d_{ij}$",CREAM,AMBER)
    path(ax,[(491,280),(519,280)])
    module(ax,659,250,114,60,"邻居通道混合",r"$c_{ij}\, W_{\rm nbr}$",PALE,BLUE)
    path(ax,[(635,280),(659,280)])
    path(ax,[(773,280),(812,280)])
    op(ax,835,280,r"$\Sigma$",20,16)
    txt(ax,835,323,r"$j\in\mathcal{N}(i)$",11.4,color=MUTED)
    path(ax,[(857,280),(908,280),(908,213)])
    path(ax,[(773,161),(908,161),(908,183)])
    op(ax,908,198,"+")
    path(ax,[(922,198),(1124,198)])
    txt(ax,1008,175,r"$m_i(x)$",15)
    path(ax,[(957,198),(957,280),(983,280)])
    junction(ax,957,198)
    module(ax,983,247,132,68,"逐通道平方",r"$\gamma_\ell\odot m_i^{\odot 2}$",CREAM,AMBER)
    path(ax,[(1115,280),(1139,280),(1139,213)])
    op(ax,1139,198,"+")
    path(ax,[(1153,198),(1191,198)])
    module(ax,1191,168,112,60,"高斯卷积",r"$K_{\tau_\ell} * u_i$",LIGHT,TEAL)
    path(ax,[(1303,198),(1352,198)])
    op(ax,1367,198,"+")
    path(ax,[(1381,198),(1463,198)])
    txt(ax,1436,169,r"$h_i^{(\ell)}(x)$",15,color=TEAL)
    txt(ax,577,331,r"$d_{ij}=r_j-r_i$",11.8,color=MUTED)
    txt(ax,717,331,r"$c_{ij}$ 余弦截断",11.8,color=MUTED)
    txt(ax,1173,221,r"$u_i$",12.5,color=MUTED)
    overlap_detail(ax)


def draw_overview(ax):
    """Model sketch. The ball-and-stick projection is from rMD17 aspirin, frame 0."""
    def write(x, y, text, size=13, *, bold=False, color=INK, ha="center"):
        return txt(ax, x, y, text, size, bold=bold, color=color, ha=ha)

    def flow(x0, y0, x1, y1):
        path(ax, [(x0, y0), (x1, y1)])

    # PCA-oriented projection (x, y, depth), rounded to 0.01 Å after rotation.
    atoms = [
        (6,-2.06,-1.15,.45), (6,-1.37,1.54,-.29), (6,-2.97,-.21,.04),
        (6,-2.67,1.03,-.47), (6,3.24,1.14,-.33), (6,-.71,-.70,.49),
        (6,-.35,.62,.21), (8,1.30,-1.37,1.57), (8,1.59,-.04,-1.70),
        (8,.03,-2.87,.20), (6,.38,-1.62,.79), (6,1.90,.65,-.67),
        (8,1.01,1.10,.28), (1,.65,-3.47,.66), (1,-2.22,-2.14,.68),
        (1,-.95,2.54,-.41), (1,-4.06,-.54,.11), (1,-3.56,1.57,-.84),
        (1,3.31,1.61,.72), (1,3.50,1.91,-1.06), (1,3.98,.37,-.43)]
    bonds = [(2,0),(3,1),(3,2),(5,0),(6,1),(6,5),(10,5),(10,7),(10,9),
             (11,4),(11,8),(12,6),(12,11),(13,9),(14,0),(15,1),(16,2),
             (17,3),(18,4),(19,4),(20,4)]
    xy = np.array([[169 + 23*x, 149 + 23*y] for _,x,y,_ in atoms])
    colors = {1:("#E4E9EB","#88969C"), 6:("#426473","#274856"), 8:("#D67259","#A34932")}
    for i,j in bonds:
        pts = xy[[i,j]]
        ax.plot(*pts.T, color="#83959B", linewidth=4.2, solid_capstyle="round", zorder=1)
        mid = pts.mean(0)
        for k in (i,j):
            ax.plot(*np.array([xy[k],mid]).T, color=colors[atoms[k][0]][0],
                    lw=2.75, solid_capstyle="round", zorder=2)
    for k in sorted(range(len(atoms)), key=lambda k: atoms[k][3]):
        element = atoms[k][0]
        fill, border = colors[element]
        rad = {1:4.7,6:8.1,8:8.3}[element]
        ax.add_patch(Circle(xy[k],rad,facecolor=fill,edgecolor=border,lw=.72,zorder=3))
        ax.add_patch(Circle(xy[k]+[-.24*rad,-.26*rad],.24*rad,fc="white",alpha=.23,
                            ec="none",zorder=3.1))

    def plate(y, name, sub, fill, edge):
        # Compact oblique plates share the same vertical data path.
        v = np.array([[42,y-31],[279,y-31],[300,y+31],[63,y+31]])
        ax.add_patch(Polygon(v[[2,3]].tolist()+[(67,y+35),(304,y+35)],fc=edge,
                             ec=edge,alpha=.34,lw=.6,zorder=2))
        ax.add_patch(Polygon(v,facecolor=fill,edgecolor=edge,linewidth=1.5,zorder=3))
        write(171, y-8, name, size=14.3,bold=True)
        write(171, y+14, sub, size=10.8,color=MUTED)

    write(170,231,r"原子种类 $Z$  ·  坐标 $R$",13.2)
    flow(171,248,171,273)
    plate(307,"高斯场嵌入",r"$\sigma_0=0.60$ Å","#E8F1FB",BLUE)
    flow(171,344,171,379)
    plate(413,"场交互层 1","512 通道 · 4 Å 邻域","#DEF3EB",TEAL)
    flow(171,450,171,511)
    write(181,480,r"完整场 $h_i^{(1)}(x)$",11.6,ha="left",color=TEAL)
    plate(546,"场交互层 2","512 通道 · 4 Å 邻域","#DEF3EB",TEAL)
    flow(171,583,171,631)
    write(183,605,r"$h_i^{(2)}(x)$",11.8,ha="left",color=TEAL)
    plate(666,"多尺度读出","按元素生成原子能量","#FFF1D5",AMBER)
    flow(171,705,171,750)
    write(171,778,r"$E=b+\sum_i\varepsilon_i$",17.5,bold=True)
    flow(171,808,171,830)
    write(171,854,r"$F_i=-\nabla_{r_i} E$",16.5)


def draw_readout(ax):
    """Trace the actual Gaussian probes, normalized feature groups and element head."""
    blue, azure = "#366CA5", "#E8F1FB"
    green, mint = "#157F73", "#DEF3EB"
    ochre, honey = "#B57522", "#FFF1D5"
    muted = "#526574"

    def stage(x, y, w, h, face, edge):
        box(ax, x, y, w, h, face=face, edge=edge, rounding=7, lw=1.35)

    def channel_glyph(x, y, mode):
        # Three miniature grids distinguish concatenation, upper triangle, and outer product.
        if mode == "linear":
            for col, color in enumerate([blue, "#6D98BD", "#78AFA5", "#D0A364"]):
                ax.add_patch(Rectangle((x + 5 * col, y - 8), 4, 16, facecolor=color,
                                       edgecolor="none", zorder=4))
            return
        for row in range(4):
            for col in range(4):
                active = mode == "cross" or col >= row
                ax.add_patch(Rectangle((x + 5 * col, y - 10 + 5 * row), 4, 4,
                                       facecolor=(green if mode == "upper" else ochre) if active else "white",
                                       edgecolor="#B8C8CC", linewidth=.3, zorder=4))

    # The first two sampling paths share their source field.
    txt(ax, 437, 622, r"$h_i^{(2)}(x)$", 14)
    for dx, dy, w, h, rot in [(-8, 3, 51, 33, -22), (3, -7, 39, 29, -44),
                              (11, 8, 32, 22, 22)]:
        ax.add_patch(Ellipse((437 + dx, 696 + dy), w, h, angle=rot, facecolor=mint,
                             edgecolor=green, linewidth=1.05, alpha=.85))
    ax.add_patch(Circle((437, 696), 3, facecolor=green, edgecolor="none", zorder=4))
    path(ax, [(464, 696), (481, 696)], arrow=False)
    path(ax, [(481, 696), (481, 635), (502, 635)])
    path(ax, [(481, 696), (481, 751), (502, 751)])
    junction(ax, 481, 696)

    stage(502, 604, 138, 62, azure, blue)
    txt(ax, 571, 624, "中心取值", 12, bold=True)
    txt(ax, 571, 648, r"$g_0=h_i^{(2)}(0)$", 12)
    stage(502, 714, 138, 74, azure, blue)
    txt(ax, 571, 734, "高斯探针", 12, bold=True)
    txt(ax, 571, 763, r"$g_s=(K_s*h_i^{(2)})(0)$", 11)
    txt(ax, 571, 808, "探针宽度（Å）", 10, color=muted)
    txt(ax, 571, 829, "0.25 · 0.50 · 0.85", 11, color=muted)

    # The center goes directly to normalization and feeds the subtraction from above.
    path(ax, [(640, 635), (759, 635)])
    path(ax, [(672, 635), (672, 681), (691, 681), (691, 731)])
    junction(ax, 672, 635)
    path(ax, [(640, 751), (670, 751)])
    ax.add_patch(Circle((691, 751), 19, facecolor="white", edgecolor=INK, linewidth=1.55))
    txt(ax, 691, 750, r"$-$", 19)
    path(ax, [(711, 751), (759, 751)])
    txt(ax, 715, 790, r"$g_s-g_0$", 13, color=muted)

    stage(759, 602, 117, 182, mint, green)
    txt(ax, 817.5, 668, "按元素", 13, bold=True)
    txt(ax, 817.5, 695, "标准化", 13, bold=True)
    txt(ax, 817.5, 727, r"$\mu_Z,\;\sigma_Z$", 13, color=muted)
    path(ax, [(876, 698), (901, 698)], arrow=False)
    junction(ax, 901, 698)

    # There are three distinct families of columns in the deployed readout.
    branch_specs = [
        (626, "linear", "线性项", r"$H,\,D_f,\,D_m,\,D_c$", azure, blue),
        (705, "upper", "中心 × 中心", r"$H_a H_b\quad(a\leq b)$", mint, green),
        (784, "cross", "中心 × 中尺度", r"$H_a(D_m)_b\quad(\forall\,a,b)$", honey, ochre),
    ]
    for y, mode, head, math_label, face, edge in branch_specs:
        path(ax, [(901, 698), (901, y), (925, y)])
        stage(925, y - 30, 203, 60, face, edge)
        channel_glyph(938, y, mode)
        txt(ax, 1041, y - 11, head, 11, bold=True)
        txt(ax, 1041, y + 12, math_label, 12)
        path(ax, [(1128, y), (1162, y)])

    stage(1162, 596, 63, 218, "#F2F5F6", "#789098")
    txt(ax, 1193.5, 684, "拼接", 12, bold=True)
    txt(ax, 1193.5, 713, r"$\Phi_i$", 15)
    path(ax, [(1225, 698), (1257, 698)])
    stage(1257, 661, 126, 74, honey, ochre)
    txt(ax, 1320, 683, "分元素加权", 12, bold=True)
    txt(ax, 1320, 713, r"$w_{z_i}^{\mathsf{T}}\Phi_i$", 13)
    path(ax, [(1383, 698), (1420, 698)])
    txt(ax, 1444, 695, r"$\varepsilon_i$", 19)
    txt(ax, 1440, 732, "原子能量", 10, color=muted)


def section(ax, x, y, letter, title):
    txt(ax,x,y,letter,23,bold=True,ha="left")
    txt(ax,x+37,y+1,title,17.7,bold=True,ha="left")


def plot(folder):
    matplotlib.rcParams.update({"pdf.fonttype":3,"mathtext.fontset":"dejavusans",
                                "axes.unicode_minus":False,"savefig.facecolor":"white"})
    fig=plt.figure(figsize=(15,9),facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,1500),ylim=(900,0),aspect="equal")
    ax.axis("off")
    ax.plot([368,368],[18,875],color="#ADB7BE",ls=(0,(3,3)),lw=1)
    ax.plot([389,1473],[510,510],color="#ADB7BE",ls=(0,(3,3)),lw=1)
    section(ax,27,32,"a","AtomField")
    section(ax,394,32,"b","场交互层")
    txt(ax,1467,33,r"$\ell=1,2$　·　各层独立学习参数",11.8,color=MUTED,ha="right")
    section(ax,394,543,"c","多尺度能量读出")
    draw_overview(ax)
    # Mark the selected block and readout on the stack with the destination panel's letter.
    for y,letter,color in ((413,"b",TEAL),(666,"c",AMBER)):
        ax.plot([292,325],[y,y],lw=1.4,color=color,zorder=4)
        ax.add_patch(Circle((336,y),11,facecolor="white",edgecolor=color,lw=1.35,zorder=5))
        txt(ax,336,y-1,letter,10.7,bold=True,color=color)
    draw_interaction(ax)
    draw_readout(ax)
    folder.mkdir(parents=True,exist_ok=True)
    stem=folder/"atomfield_c512_architecture"
    fig.savefig(stem.with_suffix(".png"),dpi=180)
    fig.savefig(stem.with_suffix(".pdf"),metadata={
        "Title":"AtomField | 两层局部三维场网络、单层交互与多尺度读出",
        "Subject":"rMD17 aspirin. Original AtomField diagrams. Layout reference: ViSNet, Nature Communications Fig. 1 (doi:10.1038/s41467-023-43720-2)."})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=FOLDER)
    plot(parser.parse_args().out)
