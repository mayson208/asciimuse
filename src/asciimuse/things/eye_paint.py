"""A close-up of an eye between petals, worked out for every dot like a photograph through a macro lens.

Places are in dots of a 1120 x 1400 sheet, y down, so curves can be traced and checked by eye.
Colours are linear light. The lamp stands to the upper right, low over the skin.
"""
import numpy as np

STEP = 100.0       # the curves below have a point every 100 dots, starting at x = -200
LID_TOP = (490, 442, 403, 380, 371, 378, 405, 452, 528, 603, 652, 690, 716, 736, 750, 760)
LID_LOW = (470, 505, 560, 620, 662, 690, 702, 696, 672, 655, 668, 698, 722, 740, 752, 761)
CREASE = (400, 345, 296, 250, 231, 233, 252, 292, 348, 413, 490, 565, 632, 690, 735, 770)


def curve(knots, x):
    """A smooth line through the points. The same sum as `curve` in the drawing step."""
    k = np.asarray(knots, float)
    u = np.clip((np.asarray(x, float) + 200) / STEP, 0, len(k) - 1.001)
    i = u.astype(int)
    f = u - i
    a, b, c, d = (k[np.clip(i + j, 0, len(k) - 1)] for j in (-1, 0, 1, 2))
    return b + .5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


# Petals from back to front: outline, where they grow from, the way their veins run, how far they slide when they close.
PETALS = (
    # top right, deep in shadow
    ([(462, -60), (458, 60), (466, 170), (482, 232), (540, 252), (640, 262), (700, 330), (770, 410), (900, 395), (1180, 380),
      (1190, -60)], (900, -200), (-.55, .83), (-250, 240)),
    # the small fold that catches the light
    ([(628, 262), (640, 320), (668, 392), (690, 398), (800, 378), (840, 330), (760, 262), (690, 246)], (820, 200), (-.7, .7),
     (-230, 220)),
    # right
    ([(800, 385), (812, 440), (880, 505), (980, 575), (1105, 642), (1200, 690), (1200, 320), (1000, 335), (860, 360)],
     (1300, 380), (-.93, .30), (-330, 60)),
    # bottom left
    ([(-60, 960), (0, 930), (55, 908), (150, 922), (232, 908), (262, 960), (285, 1040), (330, 1200), (340, 1480), (-60, 1480)],
     (100, 1600), (.05, -1), (120, -360)),
    # bottom right, the lit upper side
    ([(640, 830), (690, 792), (800, 786), (900, 792), (1000, 830), (1180, 930), (1200, 1200), (900, 1000)], (1400, 1200),
     (-.9, -.35), (-330, -300)),
    # bottom right, the front
    ([(606, 852), (628, 812), (664, 790), (720, 800), (860, 850), (1000, 892), (1200, 968), (1200, 1500), (1000, 1400),
      (760, 1050)], (1300, 1500), (-.75, -.62), (-300, -330)),
    # bottom middle
    ([(272, 1042), (300, 1000), (360, 960), (408, 905), (440, 868), (520, 866), (560, 890), (640, 912), (720, 945), (800, 985),
      (880, 1020), (980, 1120), (1130, 1262), (1200, 1500), (380, 1500), (330, 1290), (292, 1150)], (800, 1700),
     (-.42, -.90), (-60, -420)),
)


def _round(points, n=4):
    """Softens the corners of an outline."""
    p = np.asarray(points, float)
    a, b, c, d = (np.roll(p, j, 0)[:, None] for j in (1, 0, -1, -2))
    f = (np.arange(n) / n)[None, :, None]
    return (b + .5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))).reshape(-1, 2)


def _glsl():
    n = len(LID_TOP)
    out = [f"const float {name}[{n}]=float[{n}]({','.join(f'{v:.1f}' for v in k)});"
           for name, k in (("K_TOP", LID_TOP), ("K_LOW", LID_LOW), ("K_FOLD", CREASE))]
    points, first, boxes = [], [0], []
    for outline, *_ in PETALS:
        # Ends beyond the sheet reach much further out, so a sliding petal never shows a cut end.
        far = [(x + 480 * (x >= 1180) - 420 * (x <= -60), y + 520 * (y >= 1480) - 420 * (y <= -60)) for x, y in outline]
        around = _round(far)
        boxes.append((*around.min(0), *around.max(0)))
        points += [tuple(p) for p in around]
        first.append(len(points))
    m = len(PETALS)
    out.append(f"const vec2 EDGE[{len(points)}]=vec2[{len(points)}]({','.join(f'vec2({x:.1f},{y:.1f})' for x, y in points)});")
    out.append(f"const int FIRST[{m + 1}]=int[{m + 1}]({','.join(map(str, first))});")
    out.append(f"const vec4 BOX[{m}]=vec4[{m}]({','.join('vec4(' + ','.join(f'{v:.1f}' for v in b) + ')' for b in boxes)});")
    for name, i in (("ROOT", 1), ("ALONG", 2), ("SHUT", 3)):
        out.append(f"const vec2 {name}[{m}]=vec2[{m}]({','.join(f'vec2({p[i][0]:.2f},{p[i][1]:.2f})' for p in PETALS)});")
    out.append(f"#define PETALS {m}\n#define KNOTS {n}")
    return "\n".join(out) + "\n"


EYE = _glsl() + """
uniform float u_lift, u_pupil, u_bloom, u_petals; uniform vec2 u_gaze; uniform vec3 u_skin, u_iris, u_petal;

#define CURVE(name,K) float name(float x){ float u=clamp((x+200.)/100.,0.,float(KNOTS)-1.001); int i=int(u); float f=u-float(i); \\
  float a=K[max(i-1,0)],b=K[i],c=K[min(i+1,KNOTS-1)],d=K[min(i+2,KNOTS-1)]; return b+.5*f*(c-a+f*(2.*a-5.*b+4.*c-d+f*(3.*(b-c)+d-a))); }
CURVE(openTop,K_TOP)
CURVE(openLow,K_LOW)
CURVE(fold,K_FOLD)

float sq(float x){ return x*x; }
float dome(vec2 p,vec2 at,vec2 r){ vec2 d=(p-at)/r; return exp(-dot(d,d)); }
vec2 h2(vec2 p){ vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973)); q+=dot(q,q.yzx+33.33); return fract((q.xx+q.yz)*q.zy); }
float n2(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h2(i).x,h2(i+vec2(1,0)).x,f.x),mix(h2(i+vec2(0,1)).x,h2(i+vec2(1,1)).x,f.x),f.y); }
float f2(vec2 p){ return n2(p)*.5+n2(p*2.03+7.)*.27+n2(p*4.1+3.)*.15+n2(p*8.3+1.)*.08; }

// Real skin is tiny plates with grooves between them. Gives the distance to the nearest groove.
float plates(vec2 p){ vec2 i=floor(p), f=fract(p); float a=9.,b=9.;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec2 g=vec2(x,y), r=g+h2(i+g)*.9-f; float d=dot(r,r); if(d<a){ b=a; a=d; } else b=min(b,d); }
  return sqrt(b)-sqrt(a); }

float lidTop(float x,float k){ float a=openTop(x), b=openLow(x)-4.; return mix(b,min(a,b),k); }

// The way the skin is stretched: across the folds of the lid.
vec2 grainWay(vec2 p){ float s=(fold(p.x+8.)-fold(p.x-8.))/16.; return normalize(vec2(1.,s)); }

float skinHeight(vec2 q,vec2 way,float rough){
  vec2 r=vec2(dot(q,way),dot(q,vec2(-way.y,way.x)));
  float lines=n2(vec2(r.x*.020,r.y*.21)+n2(q*.03)*2.)*.55+n2(vec2(r.x*.05+r.y*.05,r.y*.34)+9.)*.45;       // long fine creases
  float cross_=n2(vec2(r.x*.24+r.y*.10,r.y*.035)+4.);                                                     // creases across them
  float cell=smoothstep(.0,.42,plates(q*vec2(.150,.172)+n2(q*.05)*1.4));
  return (lines*1.05+cross_*.80)*rough+cell*.34*(.4+rough*.6)+n2(q*.30)*.30+n2(q*.62)*.26+n2(q*1.1)*.16;
}

vec3 skinAt(vec2 p,float k,out float shine){
  float top=lidTop(p.x,k), low=openLow(p.x), cr=fold(p.x);
  // When the lid comes down its skin comes with it.
  vec2 q=p; q.y-=(top-openTop(p.x))*smoothstep(cr,openTop(p.x),p.y)*step(p.y,(top+low)*.5);
  vec2 way=grainWay(p); float onLid=smoothstep(cr-3.,cr+5.,p.y)*step(p.y,top+3.);
  float right=smoothstep(330.,760.,p.x);
  float rough=mix(.45,1.35,right*smoothstep(120.,-60.,p.y-top)); float e=1.4;
  float h0=skinHeight(q,way,rough), hx=skinHeight(q+vec2(e,0),way,rough), hy=skinHeight(q+vec2(0,e),way,rough);
  vec2 slope=vec2(hx-h0,hy-h0)/e;
  // Broad light: how much of the lamp reaches each part of the face.
  float light=.38+.10*f2(p*.006);
  light+=.72*dome(p,vec2(770,500),vec2(230,110))+.46*dome(p,vec2(480,215),vec2(230,75))+.52*dome(p,vec2(980,660),vec2(250,120));
  light+=.50*dome(p,vec2(620,800),vec2(340,85))+.16*dome(p,vec2(250,70),vec2(260,110));
  light-=.24*smoothstep(330.,-60.,p.x)*smoothstep(130.,330.,p.y)*smoothstep(900.,600.,p.y);
  // The lid is a ball: it turns away from the lamp towards the lashes.
  float v=clamp((p.y-cr)/max(top-cr,1.),0.,1.);
  light*=mix(1.,mix(1.02,.50,smoothstep(.15,1.,v)),onLid*(1.-.45*right));
  light*=1.-.50*exp(-sq((p.y-cr)/3.2))*smoothstep(1000.,780.,p.x)-.20*exp(-sq((p.y-cr-9.)/15.));
  light*=1.+.16*exp(-sq((p.y-cr+16.)/11.));
  float cr2=cr-34.-10.*sin(p.x*.008); light*=1.-.10*exp(-sq((p.y-cr2)/2.6))*smoothstep(300.,480.,p.x)*smoothstep(860.,700.,p.x);
  // The dark hollow behind the inner corner.
  vec2 c=p-vec2(772,628); c=vec2(c.x*.86+c.y*.51,-c.x*.51+c.y*.86); light*=1.-.80*exp(-sq(c.x/118.)-sq(c.y/30.));
  vec2 c2=p-vec2(655,560); c2=vec2(c2.x*.76+c2.y*.65,-c2.x*.65+c2.y*.76); light*=1.-.72*exp(-sq(c2.x/90.)-sq(c2.y/24.));
  // Below the eye: the edge of the lid, a soft fold, the bag.
  float d=p.y-low; float under=step(0.,d)*smoothstep(880.,700.,p.x);
  light*=1.+under*(.18*exp(-sq((d-7.)/7.))-.24*exp(-sq((d-26.-.02*p.x)/9.))+.12*exp(-sq((d-58.)/24.))-.12*exp(-sq((d-98.-.03*p.x)/15.)));
  light*=1.+.5*(f2(q*.021)-.5);
  float relief=dot(slope,vec2(-.86,.52)); float sharp_=.42+.58*smoothstep(-60.,60.,900.-length((p-vec2(980,560))*vec2(1.,1.35))-120.); float facing=clamp(1.+relief*3.1*sharp_,.30,1.9);
  // Red goes further under the skin than blue, so shadows are warm.
  vec3 tone=u_skin*(1.+vec3(.12,.20,.22)*(f2(q*.013+5.)-.5)*2.);
  tone=mix(tone,tone*vec3(1.05,.80,.76),exp(-max(d,0.)/16.)*under+.5*exp(-sq((p.y-cr)/12.))+.45*dome(p,vec2(735,655),vec2(110,60)));
  vec3 lit=pow(max(vec3(light),0.),vec3(1.25,1.40,1.46))*1.22*mix(vec3(1),vec3(facing),vec3(.75,.95,1.));
  vec3 col=tone*lit+u_skin*vec3(.030,.016,.014);
  // Oil on the tops of the plates: hundreds of tiny glints where the lamp grazes the skin.
  float glint=pow(clamp(relief*1.05+.30,0.,1.),5.)*(.35+.65*n2(q*.5+3.));
  float grazed=dome(p,vec2(745,500),vec2(230,105))*1.35+.60*dome(p,vec2(500,215),vec2(200,52))+.32*dome(p,vec2(930,620),vec2(190,90))+.22*dome(p,vec2(640,775),vec2(240,55))+.03;
  shine=glint*grazed; col+=vec3(1.,.80,.62)*shine*2.1;
  vec2 dc=floor(q*.16); vec2 r=h2(dc); float dust=step(.972,r.x)*smoothstep(1.5,.2,length(q-(dc+.2+.6*h2(dc+7.))/.16));
  col+=vec3(1.,.86,.62)*dust*(.25+.75*r.y)*.55*smoothstep(.12,.5,light);
  // The place where the lashes grow is dark and a little wet.
  col*=1.-.55*exp(-max(top-p.y,0.)/7.)*step(p.y,top+1.)*smoothstep(820.,700.,p.x);
  return col;
}

vec3 ballAt(vec2 p,float k){
  float top=lidTop(p.x,k), low=openLow(p.x);
  vec2 at=vec2(422,531)+u_gaze*vec2(95.,55.);
  vec2 e=(p-at)/vec2(188.,176.); e=vec2(e.x*.97+e.y*.24,-e.x*.24+e.y*.97); float r=length(e);
  // The white: grey and warm, never white, darker to the sides because it is round.
  vec3 white=mix(vec3(.205,.125,.104),vec3(.110,.062,.052),smoothstep(150.,-60.,p.x));
  white*=.72+.62*smoothstep(400.,600.,p.y)*smoothstep(760.,600.,p.y); white*=.93+.14*f2(p*.018);
  float v1=1.-abs(n2(p*vec2(.012,.045)+f2(p*.02)*3.)*2.-1.), v2=1.-abs(n2(p*vec2(.03,.085)+f2(p*.035)*3.+7.)*2.-1.);
  white=mix(white,vec3(.20,.045,.035),(pow(v1,22.)*.30+pow(v2,26.)*.22)*smoothstep(300.,60.,p.x));
  white=mix(white,vec3(.40,.20,.165),smoothstep(585.,650.,p.x)*smoothstep(560.,640.,p.y));
  // The lens: a printed pattern of dots over a dark brown iris, with a soft black rim.
  vec2 g=vec2(e.x*.99-e.y*.10,e.x*.10+e.y*.99)*20.5; vec2 gi=fract(g)-.5; float ink=smoothstep(.20,.42,length(gi)*mix(1.25,.72,smoothstep(.35,1.02,r)));
  float a=atan(e.y,e.x); float thread=.55+.9*n2(vec2(a*16.,r*3.))*n2(vec2(a*41.,r*5.)+4.);
  float left=smoothstep(.15,-.85,e.x)*smoothstep(.45,.75,r)*smoothstep(1.02,.86,r);
  vec3 iris=u_iris*thread*(.30+.55*smoothstep(.30,.70,r)+3.6*left+.35*smoothstep(.0,.9,e.y)*smoothstep(1.,.6,r));
  iris*=mix(.30,1.,ink); iris*=1.-.85*smoothstep(.84,1.0,r); iris=mix(vec3(.0016,.0020,.0026),iris,smoothstep(u_pupil-.04,u_pupil+.07,r));
  iris+=vec3(.020,.021,.027)*smoothstep(.1,.9,dot(e,normalize(vec2(.8,.6))))*smoothstep(1.,.6,r)*.35;         // the room, very faint
  float jag=n2(floor(vec2(a*34.,1.)))*.035; float body=smoothstep(1.035+jag,.965+jag,r);
  vec3 col=mix(white*(1.-.42*smoothstep(1.16,1.,r)),iris,body);
  // Shade of the upper lid and lashes, soft at its edge.
  float u=p.y-top; col*=1.-.86*exp(-max(u,0.)/17.); col*=1.-.42*exp(-max(u,0.)/62.);
  col*=1.-.35*exp(-max(low-p.y,0.)/9.);
  // A window in the reflection, with lashes across it.
  vec2 w=p-(vec2(491,500)+u_gaze*vec2(62.,34.)); vec2 s=vec2(w.x*.86+w.y*.50,-w.x*.36+w.y*.93);
  s.x+=5.*(n2(vec2(w.y*.06,2.))-.5); float pane=smoothstep(2.2,-1.6,max(abs(s.x)-33.+s.y*.16,abs(s.y)-22.+3.*sin(s.x*.06)));
  float bars=smoothstep(.35,.9,abs(sin(w.x*.16+w.y*.10+1.5*sin(w.y*.05)))); 
  vec3 glass=mix(vec3(.30,.37,.33),vec3(.86,.86,.80),smoothstep(-.4,.7,n2(w*.055)+w.x*.012))*(.45+.55*bars);
  col=mix(col,glass,pane*smoothstep(2.,16.,u));
  // Tears along the lower lid, and the wet corner.
  float wet=exp(-sq((low-p.y-5.)/2.6)); col+=vec3(.55,.50,.50)*wet*(.06+.55*smoothstep(.62,.80,n2(vec2(p.x*.045,3.)))*smoothstep(500.,640.,p.x));
  vec2 t=p-vec2(628,657); t=vec2(t.x*.97-t.y*.24,t.x*.24+t.y*.97); col+=vec3(.85,.88,.88)*smoothstep(1.,.45,length(t/vec2(23.,5.)))*(.55+.45*n2(p*.2))*k;
  t=p-vec2(657,650); col+=vec3(1.,.66,.52)*smoothstep(1.,.1,length(t/vec2(12.,7.)))*n2(p*.35)*k;
  return col;
}

// Distance to the edge of petal i, below zero inside.
float petalEdge(int i,vec2 p){
  int a=FIRST[i], b=FIRST[i+1]; float d=1e9, s=1.;
  for(int n=a,m=b-1;n<b;m=n,n++){ vec2 e=EDGE[m]-EDGE[n], w=p-EDGE[n]; vec2 q=w-e*clamp(dot(w,e)/dot(e,e),0.,1.); d=min(d,dot(q,q));
    bvec3 c=bvec3(p.y>=EDGE[n].y,p.y<EDGE[m].y,e.x*w.y>e.y*w.x); if(all(c)||all(not(c))) s=-s; }
  return s*sqrt(d);
}

vec3 petalAt(int i,vec2 p,float d){
  vec2 al=ALONG[i], ac=vec2(-al.y,al.x); vec2 q=p-ROOT[i]; float len=dot(q,al), side=dot(q,ac);
  // Veins fan out from where the petal grows.
  float fan=side/(len+500.)*900.; float in_=max(-d,0.);
  float vein=n2(vec2(fan*.050,len*.004)+float(i)*9.)*.5+n2(vec2(fan*.125,len*.007)+3.)*.32+n2(vec2(fan*.33,len*.012)+5.)*.20;
  float vein2=n2(vec2((fan+1.6)*.050,len*.004)+float(i)*9.)*.5+n2(vec2((fan+1.6)*.125,len*.007)+3.)*.32+n2(vec2((fan+1.6)*.33,len*.012)+5.)*.20;
  float slope=(vein2-vein)/1.6; float wave=f2(vec2(fan*.006,len*.0035)+float(i)*3.7);
  float light=.40+.40*(wave-.45), gl=0., pink=0.;
  if(i==0){ light+=.14*dome(p,vec2(620,110),vec2(120,170))+.10*dome(p,vec2(760,190),vec2(90,60))-.22*dome(p,vec2(850,300),vec2(300,60))-.32*smoothstep(70.,0.,p.x-452.)-.10*smoothstep(700.,1100.,p.x); gl=.18; }
  if(i==1){ light+=.40*dome(p,vec2(652,300),vec2(34,80))+.10; pink=.55*dome(p,vec2(655,300),vec2(26,60)); gl=.5; }
  if(i==2){ light+=.52*dome(p,vec2(1030,540),vec2(130,56))+.24*dome(p,vec2(880,430),vec2(80,45))-.32*smoothstep(400.,345.,p.y); pink=.55*dome(p,vec2(1040,560),vec2(120,42)); gl=.9; }
  if(i==3){ light+=.12*dome(p,vec2(190,945),vec2(90,40))-.34*smoothstep(130.,-20.,p.x)*smoothstep(960.,1150.,p.y)-.08; pink=.12*dome(p,vec2(190,940),vec2(70,40)); gl=.35+.9*dome(p,vec2(290,1290),vec2(40,110)); light+=.26*dome(p,vec2(290,1300),vec2(34,120)); }
  if(i==4){ light+=.50*dome(p,vec2(960,850),vec2(250,60)); pink=.45*dome(p,vec2(960,840),vec2(230,46)); gl=.2; }
  if(i==5){ light+=.10*dome(p,vec2(760,850),vec2(100,40))+.16*dome(p,vec2(1010,960),vec2(170,60))-.36*exp(-sq((p.y-1010.-(p.x-900.)*.92)/70.))-.22*smoothstep(70.,0.,length(p-vec2(615,865))); gl=.35+.8*dome(p,vec2(710,835),vec2(60,34)); }
  if(i==6){ light+=.32*dome(p,vec2(560,940),vec2(110,50))+.18*dome(p,vec2(430,1060),vec2(80,90))+.30*exp(-sq(side_(p)/42.))*smoothstep(1020.,1180.,p.y)-.08*smoothstep(700.,1000.,p.x); pink=.60*dome(p,vec2(600,935),vec2(66,28))+.14*dome(p,vec2(430,1050),vec2(60,80)); gl=.4+1.2*dome(p,vec2(430,1040),vec2(90,110))+.8*dome(p,vec2(540,930),vec2(80,60))+.7*exp(-sq(side_(p)/46.))*smoothstep(980.,1120.,p.y); }
  // The rim turns away, and a little light shines through it.
  light*=.62+.38*smoothstep(0.,26.,in_); light+=.05*exp(-in_/3.);
  light*=1.+slope*2.1+(vein-.5)*.26; light=max(light,.02);
  vec3 deep=u_petal*vec3(.24,.40,.60), mid=u_petal, hot=mix(u_petal,vec3(1.,.20,.15),.55)*1.35;
  vec3 col=mix(deep,mid*.86,smoothstep(.05,.46,light)); col=mix(col,hot,smoothstep(.45,1.10,light)); col=mix(col,vec3(1.,.27,.21),clamp(pink,0.,1.)*.62*(.7+.6*vein));
  col*=.30+.80*smoothstep(.18,.95,light);
  // Velvet: every cell of the petal is a tiny bump that can flash.
  vec2 cq=p*.36+n2(p*.09)*1.5; float b0=n2(cq)+.6*n2(cq*2.3+4.), bx=n2(cq+vec2(.35,0))+.6*n2((cq+vec2(.35,0))*2.3+4.), by=n2(cq+vec2(0,.35))+.6*n2((cq+vec2(0,.35))*2.3+4.);
  float rel=dot(vec2(bx-b0,by-b0),vec2(-.8,.6)); col*=1.+rel*.55;
  float patch_=smoothstep(.46,.84,f2(vec2(fan*.018,len*.010)+7.)+.10*(vein-.5)); float flash_=pow(clamp(rel*1.8+.18,0.,1.),4.)*gl*(.04+1.9*patch_)*smoothstep(.10,.45,light)*(.4+1.2*smoothstep(-.03,.06,slope));
  col+=vec3(1.,.40,.32)*flash_*2.4;
  return col;
}

void main(){
  vec2 p=vec2(560.+local.x*560.,700.-local.y*560.); float k=u_lift;
  float top=lidTop(p.x,k), low=openLow(p.x); float shine; vec3 col;
  // Which petal lies on top here, and how close the others are.
  int hit=-1; float hd=0., shade=1.; vec2 hp=p;
  if(u_petals>0.) for(int i=0;i<PETALS;i++){
    float late=clamp(u_bloom*1.5-float(i)*.07,0.,1.); late=late*late*(3.-2.*late);
    float breath=sin(u_time*.7+float(i)*1.9)*3.5; vec2 q=p-SHUT[i]*(1.-late)*.95-ALONG[i]*breath; 
    float turn=(1.-late)*.22*(i%2==0?1.:-1.)+.006*sin(u_time*.55+float(i)*2.3); vec2 rq=q-ROOT[i]; q=ROOT[i]+vec2(rq.x*cos(turn)-rq.y*sin(turn),rq.x*sin(turn)+rq.y*cos(turn));
    // Most places are far from most petals, so those are skipped.
    if(q.x<BOX[i].x-60.||q.x>BOX[i].z+60.||q.y<BOX[i].y-60.||q.y>BOX[i].w+60.) continue;
    float d=petalEdge(i,q)+(n2(q*.016+float(i)*5.)-.5)*9.+(n2(q*.10)-.5)*1.6;
    if(d>0.&&d<70.) shade*=1.-.55*smoothstep(38.,-12.,petalEdge(i,q+vec2(16.,-20.)));
    if(d<0.){ hit=i; hd=d; hp=q; shade=1.; }
  }
  if(hit>=0) col=petalAt(hit,hp,hd)*mix(vec3(1),vec3(shade),.8);
  else {
    float px=1.1, in_=smoothstep(-px,px,p.y-top)*smoothstep(-px,px,low-p.y)*smoothstep(700.,690.,p.x);
    col=in_<1.?skinAt(p,k,shine):vec3(0); if(in_>0.) col=mix(col,ballAt(p,k),in_);
    // The wet rim of the lower lid.
    float d=p.y-low; float rim=smoothstep(-2.,1.,d)*smoothstep(13.,6.,d)*smoothstep(720.,640.,p.x)*smoothstep(-60.,60.,p.x);
    col=mix(col,col*vec3(1.16,1.06,1.04)+vec3(.018,.010,.009),rim*.6); col+=vec3(.8,.62,.55)*rim*pow(n2(p*vec2(.10,.3)),6.)*.5;
    col*=mix(vec3(1),vec3(shade)*vec3(1.08,.86,.84),.92); if(shade<1.) col+=u_petal*.030*(1.-shade);
  }
  o_col=vec4(max(col,0.),1); o_nd=vec4(0,0,1,length(u_eye-w)); o_aux=vec4(u_birth,float(u_kind),0,1);
}
"""
# The bright ridge that runs down the middle petal.
EYE = EYE.replace("// Distance to the edge", "float side_(vec2 p){ return p.x-(470.+(p.y-1000.)*.52); }\n\n// Distance to the edge", 1)
