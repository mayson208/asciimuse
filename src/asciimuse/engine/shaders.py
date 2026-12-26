"""The small programs that run on the graphics card, one per step of drawing a frame."""

HEAD = "#version 330\n"

NOISE = """
float hash(vec3 p){ p=fract(p*.3183099+vec3(.1,.2,.3)); p*=17.; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
float vnoise(vec3 x){ vec3 i=floor(x), f=fract(x); f=f*f*(3.-2.*f);
  return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z); }
float fbm(vec3 p){ float a=.5,s=0.; for(int i=0;i<5;i++){ s+=a*vnoise(p); p=p*2.03+vec3(7.1,3.3,1.7); a*=.5; } return s; }
"""

FULL_VS = HEAD + """
out vec2 uv;
void main(){ uv=vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position=vec4(uv*2.-1.,0,1); }
"""

# --- 1. solid shapes ---------------------------------------------------------------------------
MESH_VS = HEAD + """
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in vec3 in_fx;
uniform mat4 u_vp, u_model, u_light;
uniform float u_time, u_wind; uniform vec3 u_lean;
out vec3 w, n, c, local; out vec4 lp; out float glow;
void main(){
  vec4 p=u_model*vec4(in_pos,1);
  float s=in_fx.y, ph=in_fx.z;
  float gust=sin(u_time*1.7+p.x*.9+ph)+.5*sin(u_time*3.1+p.z*1.7+ph*2.1)+.8*sin(u_time*.6-p.x*.35);
  p.xyz+=vec3(gust*.6+.5,-abs(gust)*.12,cos(u_time*1.3+ph)*.3)*s*u_wind;
  p.xyz+=u_lean*max(p.y,0.)*max(p.y,0.);
  w=p.xyz; n=mat3(u_model)*in_nrm; c=in_col; glow=in_fx.x; local=in_pos;
  lp=u_light*p; gl_Position=u_vp*p;
}
"""

MESH_FS = HEAD + NOISE + """
in vec3 w, n, c, local; in vec4 lp; in float glow;
uniform sampler2DShadow u_shadow;
uniform vec3 u_eye, u_sun, u_suncol, u_amb, u_ground, u_rimcol, u_fogcol;
uniform float u_dim, u_fog, u_soft, u_shine, u_glow, u_birth, u_outline, u_toon, u_foglow, u_edge;
uniform int u_kind, u_nl, u_marks; uniform vec2 u_yr; uniform vec3 u_lp[8]; uniform vec4 u_lc[8];
layout(location=0) out vec4 o_col; layout(location=1) out vec4 o_nd; layout(location=2) out vec4 o_aux;
float shade(vec3 N){
  vec3 q=lp.xyz/lp.w*.5+.5; if(q.x<0.||q.x>1.||q.y<0.||q.y>1.||q.z>1.) return 1.;
  float b=.002+.006*(1.-max(dot(N,u_sun),0.)), s=0.;
  for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++) s+=texture(u_shadow,vec3(q.xy+vec2(x,y)*.0011,q.z-b));
  return s/9.;
}
void main(){
  vec3 hot=vec3(0);
  if(u_birth<1.){
    if(u_kind==3){ float k=vnoise(w*5.)*.7+.3*vnoise(w*13.); float e=u_birth*1.15-k; if(e<0.) discard; hot=vec3(3.5,1.4,.35)*smoothstep(.13,0.,e); }
    if(u_kind==4){ float h=(local.y-u_yr.x)/max(u_yr.y-u_yr.x,1e-4); float e=u_birth*1.06-h+.02*sin(w.x*9.+w.z*7.); if(e<0.) discard; hot=(c+.25)*3.*smoothstep(.07,0.,e); }
    if(u_kind==5 && hash(floor(gl_FragCoord.xyx))>u_birth) discard;
  }
  vec3 V=normalize(u_eye-w), N=dot(n,n)>1e-12?normalize(n):V; if(dot(N,V)<0.) N=-N;
  float sh=shade(N);
  float d=dot(N,u_sun); float lit=max((d+u_soft)/(1.+u_soft),0.);
  lit*=mix(1.,sh,smoothstep(-.1,.25,d+u_soft*.5));
  if(u_toon>0.) lit=mix(lit, smoothstep(.28,.4,lit)*.62+smoothstep(.72,.82,lit)*.38, u_toon);
  vec3 col=c*(u_suncol*lit+mix(u_ground,u_amb,N.y*.5+.5));
  vec3 H=normalize(u_sun+V);
  col+=u_suncol*sh*pow(max(dot(N,H),0.),40.)*u_shine*1.6;
  float rim=pow(1.-max(dot(N,V),0.),3.); col+=u_edge*u_rimcol*rim*(.35+.65*max(N.y*.5+.5,0.))*(.35+c);
  for(int i=0;i<u_nl;i++){ vec3 L=u_lp[i]-w; float r=length(L); float a=1./(1.+r*r/(u_lc[i].w*u_lc[i].w)*6.); a*=smoothstep(3.,0.,r/u_lc[i].w);
    col+=(c+.03)*u_lc[i].rgb*a*max((dot(N,L/r)+.3)/1.3,0.); }
  col+=c*(glow+u_glow)+hot;
  float z=length(u_eye-w); float f=1.-exp(-pow(z*u_fog,1.5)); 
  col*=1.-u_dim*mix(.75,1.,clamp(-w.y*.4,0.,1.)); float hf=exp(-abs(w.y)*u_foglow); f=clamp(f*mix(1.,hf,step(.001,u_foglow)),0.,1.);
  col=mix(col,u_fogcol,f*(1.-min(glow*.35,.7)));
  if(!(dot(col,col)<1e8)) col=vec3(0);      // one broken point must not black out the glow around it
  o_col=vec4(col,1); o_nd=vec4(N,z); o_aux=vec4(u_birth,float(u_kind),u_outline*(1.-f),float(u_marks));
}
"""

# What a thing with its own drawing step starts from. It fills in o_col, o_nd and o_aux.
PAINT_HEAD = HEAD + NOISE + """
in vec3 w, n, c, local; in vec4 lp; in float glow;
uniform vec3 u_eye; uniform float u_birth, u_time; uniform int u_kind;
layout(location=0) out vec4 o_col; layout(location=1) out vec4 o_nd; layout(location=2) out vec4 o_aux;
"""

SHADOW_VS = HEAD + """
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in vec3 in_fx;
uniform mat4 u_model, u_light;
void main(){ gl_Position=u_light*u_model*vec4(in_pos,1); }
"""
SHADOW_FS = HEAD + "void main(){}"

# --- 2. points of light, drawn as small streaks so rain and sparks have direction --------------
DOTS_VS = HEAD + """
in vec3 in_pos; in float in_size; in vec3 in_col;
uniform mat4 u_vp, u_model; uniform float u_px; uniform vec3 u_stretch;
out vec3 v_c; out vec4 v_a, v_b; out float v_s;
void main(){ vec4 p=u_model*vec4(in_pos,1); v_a=u_vp*p; v_b=u_vp*(p+vec4(u_stretch,0)); v_c=in_col; v_s=in_size; gl_Position=v_a; }
"""
DOTS_GS = HEAD + """
layout(points) in; layout(triangle_strip, max_vertices=4) out;
in vec3 v_c[]; in vec4 v_a[], v_b[]; in float v_s[];
uniform float u_px, u_least; uniform vec2 u_res;
out vec3 c; out vec2 q; out float depth;
void main(){
  if(v_a[0].w<.05||v_b[0].w<.05||v_s[0]<=0.) return;
  vec2 a=v_a[0].xy/v_a[0].w*u_res*.5, b=v_b[0].xy/v_b[0].w*u_res*.5;
  float raw=v_s[0]*u_px/v_a[0].w; float r=max(raw,1.6*u_least); float dim=min(raw/r,1.); dim=mix(dim,1.,.35);
  vec2 d=b-a; float l=length(d); vec2 x=l>.01?d/l:vec2(1,0), y=vec2(-x.y,x.x);
  c=v_c[0]*dim; depth=v_a[0].w;
  vec2 k[4]=vec2[4](a-x*r-y*r,a-x*r+y*r,b+x*r-y*r,b+x*r+y*r);
  vec2 e[4]=vec2[4](vec2(-1,-1),vec2(-1,1),vec2(1,-1),vec2(1,1));
  for(int i=0;i<4;i++){ gl_Position=vec4(k[i]/(u_res*.5)*v_a[0].w,v_a[0].z,v_a[0].w); q=e[i]; EmitVertex(); }
  EndPrimitive();
}
"""
DOTS_FS = HEAD + """
in vec3 c; in vec2 q; in float depth; uniform float u_solid, u_fog; uniform vec3 u_fogcol; out vec4 o;
void main(){ float a=smoothstep(1.,.1,length(q)); float f=1.-exp(-pow(depth*u_fog,1.5));
  vec3 k=mix(c,u_solid>0.?u_fogcol:vec3(0),f*.8); o=vec4(k*a,a*u_solid); }
"""

# --- 3. the sky and anything else painted behind the shapes ------------------------------------
SKY_FS = HEAD + NOISE + """
in vec2 uv; uniform mat4 u_inv; uniform vec3 u_eye, u_top, u_low, u_cloudcol, u_shadecol, u_moondir, u_mooncol;
uniform float u_time, u_stars, u_clouds, u_moon, u_flash, u_scale, u_aurora, u_drift; uniform vec3 u_flashdir;
layout(location=0) out vec4 o_col; layout(location=1) out vec4 o_nd; layout(location=2) out vec4 o_aux;
float dens(vec3 p){ return fbm(p)-.5; }
void main(){
  vec4 h=u_inv*vec4(uv*2.-1.,1,1); vec3 d=normalize(h.xyz/h.w-u_eye);
  float y=clamp(d.y*1.4+.05,0.,1.); vec3 col=mix(u_low,u_top,pow(y,.6));
  if(u_stars>0.){ vec3 g=d*90.; vec3 i=floor(g), f=fract(g)-.5; float s=hash(i);
    float tw=.6+.4*sin(u_time*(1.+3.*hash(i+3.))+s*40.);
    if(s>1.-.035*u_stars) col+=vec3(.8,.9,1.)*tw*smoothstep(.34,.05,length(f))*(.4+1.8*hash(i+9.))*smoothstep(-.05,.15,d.y); }
  if(u_moon>0.){ float m=acos(clamp(dot(d,u_moondir),-1.,1.)); float r=.085*u_moon;
    float disk=smoothstep(r,r*.92,m); float cr=fbm(d*22.); col=mix(col,u_mooncol*(1.1-.6*smoothstep(.42,.6,cr)),disk);
    col+=u_mooncol*(.20*exp(-m*7./u_moon)+.3*exp(-m*22./u_moon))*(1.-disk); }
  if(u_aurora>0.){ float a=0.; for(int i=0;i<3;i++){ float fi=float(i); float x=d.x/(.3+abs(d.z))*2.+fi*1.7; float c=.32+.1*fi+.09*sin(x*1.7+u_time*.3+fi)+.07*vnoise(vec3(x*2.,u_time*.2,fi));
      a+=smoothstep(0.,.02,d.y-c)*exp(-(d.y-c)*7.)*(.4+.6*vnoise(vec3(x*14.,u_time*.6,fi))); }
    col+=mix(vec3(.1,1.,.5),vec3(.5,.2,1.),clamp((d.y-.3)*2.5,0.,1.))*a*u_aurora; }
  if(u_clouds>0.&&d.y>-.02){ vec3 p=vec3(d.x,d.y*2.1,d.z)*2.6*u_scale/(.35+max(d.y,0.))*.6+vec3(u_time*.035*u_drift,0,u_time*.012*u_drift);
    float n=dens(p)+.36*(u_clouds-.5); float a=smoothstep(.02,.2,n);
    float l=clamp((n-dens(p+vec3(.12,.2,.0)))*3.2+.5,0.,1.);
    vec3 cc=mix(u_shadecol,u_cloudcol,l);
    float fd=max(dot(normalize(d+.0001),u_flashdir),0.); cc+=vec3(.75,.8,1.2)*u_flash*(pow(fd,14.)*2.6+.22)*(.25+n*3.2);
    col=mix(col,cc,a*smoothstep(-.02,.1,d.y)); }
  col+=vec3(.4,.45,.8)*u_flash*.10;
  o_col=vec4(col,1); o_nd=vec4(0,0,0,1000); o_aux=vec4(1,0,0,1);
}
"""

# --- 4. outlines, soft corner shadow and exposure ----------------------------------------------
SHADE_FS = HEAD + """
in vec2 uv; uniform sampler2D u_col, u_nd, u_aux; uniform float u_exposure, u_ao, u_unit, u_ink, u_sky, u_neat; uniform int u_ss; uniform ivec2 u_cell; out vec4 o;
ivec2 last; float far(ivec2 p){ return texelFetch(u_nd,clamp(p,ivec2(0),last),0).w; }
// How much of a line this dot holds. Only the part in front gets one, where the depth bends away from a flat plane
// or the surface folds. A tilted wall does not bend, so it stays clean.
float inner(ivec2 p, vec4 g){
  ivec2 x=ivec2(u_ss,0), y=ivec2(0,u_ss); float bend=max(far(p-x)+far(p+x),far(p-y)+far(p+y))-2.*g.w;
  vec4 r=texelFetch(u_nd,clamp(p+x,ivec2(0),last),0), u=texelFetch(u_nd,clamp(p+y,ivec2(0),last),0);
  float fold=max((1.-dot(r.xyz,g.xyz))*step(abs(r.w-g.w)/g.w,.03),(1.-dot(u.xyz,g.xyz))*step(abs(u.w-g.w)/g.w,.03));
  return max(smoothstep(.006,.022,bend/g.w),.8*smoothstep(.25,.6,fold));
}
// A dark gap behind whatever is in front, about one letter wide. The front itself is never darkened.
float gap(ivec2 p, float z){
  float most=0.; for(int i=0;i<8;i++){ float an=float(i)*.7854; ivec2 k=ivec2(round(vec2(cos(an),sin(an))*vec2(u_cell)*vec2(.95,.6)));
    float slope=clamp(far(p-k)-z,0.,.02*z); most=max(most,smoothstep(.010,.030,(z-far(p+k)-slope)/z));
    most=max(most,.75*smoothstep(.035,.070,(z-far(p+k*2)-slope*2.)/z)); }     // further in front, wider gap
  return most;
}
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy), m=textureSize(u_nd,0)-1; last=m;
  float line=0., drawn=0.; vec3 c=texelFetch(u_col,p,0).rgb; vec4 g=texelFetch(u_nd,p,0); vec4 a=texelFetch(u_aux,p,0);
  if(g.w<999.){
    float e=0.; ivec2 k[4]=ivec2[4](ivec2(2,0),ivec2(-2,0),ivec2(0,2),ivec2(0,-2));
    for(int i=0;i<4;i++){ vec4 q=texelFetch(u_nd,clamp(p+k[i]*u_ss,ivec2(0),m),0);
      float dz=(q.w-g.w)/g.w; e=max(e,smoothstep(.012,.05,-dz)); e=max(e,.55*smoothstep(.35,.9,1.-dot(q.xyz,g.xyz))*step(abs(dz),.05)); }
    if(u_neat>0.){ drawn=a.w>0.? inner(p,g)*a.z : 0.; c*=1.-.9*gap(p,g.w)*a.z; } else c*=1.-.8*e*a.z;
    line=e*a.z;
    float occ=0.; float r=u_unit/g.w; float s=fract(sin(dot(vec2(p),vec2(12.99,78.23)))*43758.5)*6.28;
    for(int i=0;i<10;i++){ float t=s+float(i)*2.4; float rr=r*sqrt((float(i)+.5)/10.);
      vec4 q=texelFetch(u_nd,clamp(p+ivec2(vec2(cos(t),sin(t))*rr),ivec2(0),m),0); float dz=g.w-q.w; occ+=smoothstep(.01,.12,dz)*smoothstep(.9,.3,dz); }
    c*=1.-u_ao*occ/10.;
  }
  c*=u_exposure; float l=max(c.r,max(c.g,c.b)); float k=l>.6? .6+.55*(1.-exp(-(l-.6)*1.1)) : l; c*=k/max(l,1e-5);
  // Ink works the other way round: shade and outlines get dense letters, light stays paper.
  if(u_ink>0.){ float m=max(c.r,max(c.g,c.b)); float shade=pow(clamp(1.-(dot(c,vec3(.3,.55,.15))*.65+m*.35),0.,1.),1.5);
    float amount=g.w<999.? max(.06+1.0*shade,line*1.1) : u_sky>0.? shade*.55 : min(m*1.5,.9);
    o=vec4(c,amount); return; }
  o=vec4(c,u_neat>0.?drawn:1.);
}
"""

# --- 5. choosing a letter for every cell -------------------------------------------------------
CELL_FS = HEAD + """
uniform sampler2D u_img, u_aux, u_glyph, u_prev; uniform ivec2 u_sub; uniform int u_n, u_first, u_mode, u_nwords, u_cols;
uniform float u_hold, u_sharp, u_floor, u_gain, u_mixed, u_ink; uniform sampler2D u_words;
layout(location=0) out vec4 o; layout(location=1) out vec4 o_aux;
void main(){
  ivec2 cell=ivec2(gl_FragCoord.xy), b=cell*u_sub; vec4 L[8]; vec3 sum=vec3(0), wsum=vec3(0); float ws=0.; vec4 aux=vec4(1,0,0,0); float best=0.;
  for(int y=0;y<8;y++)for(int x=0;x<4;x++){
    ivec2 q=b+ivec2(x*u_sub.x/4,y*u_sub.y/8); vec4 pic=texture(u_img,(vec2(b)+(vec2(x,y)+.5)*vec2(u_sub)/vec2(4,8))/vec2(textureSize(u_img,0))); vec3 c=pic.rgb; float l=dot(c,vec3(.3,.5,.2)); l=mix(l,max(c.r,max(c.g,c.b)),.5); if(u_ink>0.) l=pic.a;
    L[y][x]=pow(max(l,0.),.6); sum+=c; float w=(u_ink>0.?max(c.r,max(c.g,c.b)):l*l)+1e-4; wsum+=c*w; ws+=w;
    vec4 a=texelFetch(u_aux,q,0); if(a.y>0.&&a.x<1.) aux=a; }
  vec3 avg=mix(sum/32.,wsum/ws,.6);
  float m=0.; for(int i=0;i<8;i++) m+=dot(L[i],vec4(1)); m/=32.;
  float tone=clamp((m-u_floor)*u_gain,0.,1.);
  for(int i=0;i<8;i++) L[i]=clamp(tone*.62+(L[i]-m)*u_sharp*.62,0.,1.);
  float glyph=0.;
  // Flat areas may use any letter of about the right weight, so they read as writing, not as a pattern.
  float edge=0.; for(int i=0;i<8;i++){ vec4 d=L[i]-tone*.62; edge+=dot(d,d); } edge/=32.; float loose=u_mixed*exp(-edge*60.);
  if(tone>.015){
    if(u_mode==1){ int k=(cell.x+(textureSize(u_prev,0).y-1-cell.y)*(u_cols+7))%u_nwords; glyph=texelFetch(u_words,ivec2(k,0),0).r; }
    else {
      float prev=texelFetch(u_prev,cell,0).a, bs=1e9, ps=1e9;
      for(int g=u_first;g<u_first+u_n;g++){ float s=0., mg=0.; for(int i=0;i<8;i++){ vec4 G=texelFetch(u_glyph,ivec2(i,g),0); vec4 d=L[i]-G; s+=dot(d,d); mg+=dot(G,vec4(1)); }
        float dm=tone*.62-mg/32.; s=s/32.*(1.-min(loose*8.,.9))+dm*dm*(2.2+loose*60.)+loose*fract(sin(dot(vec3(cell,g),vec3(12.9898,78.233,37.719)))*43758.5453); if(s<bs){ bs=s; glyph=float(g); } if(float(g)==prev) ps=s; }
      if(ps<bs+u_hold) glyph=prev;
    }
  }
  o=vec4(avg,glyph); o_aux=vec4(aux.x,aux.y,tone,1);
}
"""

# --- 5b. the "glow" look: big clear letters on black. Lines where parts meet, a weight for the light -------
SIGN_FS = HEAD + """
uniform sampler2D u_img, u_nd, u_aux, u_paux, u_prev, u_words; uniform ivec2 u_sub; uniform int u_steps, u_lines, u_nwords; uniform float u_hold, u_line;
uniform int u_ramp[60], u_draw[7];
// The sign for a line that runs this way. A slash in the font really stands at 63 degrees, not 45.
int lying(vec2 along, float y, float part){
  float an=atan(abs(along.y),abs(along.x)); if(an>1.33) return u_draw[0];
  if(an<.46) return abs(y)<.8? u_draw[2] : y>0.? u_draw[part>.62?4:1] : u_draw[part>.62?3:2];
  return along.x*along.y>0.? u_draw[5] : u_draw[6]; }
layout(location=0) out vec4 o; layout(location=1) out vec4 o_aux;
float hash(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
void main(){
  ivec2 cell=ivec2(gl_FragCoord.xy), b=cell*u_sub; vec3 c[32]; float d[32], e[32]; float lo=1e6, hi=0.; vec4 aux=vec4(1,0,0,0); vec3 all=vec3(0); float solid=0., mark=1.;
  for(int i=0;i<32;i++){ ivec2 q=b+ivec2((i%4)*u_sub.x/4+u_sub.x/8,(i/4)*u_sub.y/8+u_sub.y/16); vec4 pic=texelFetch(u_img,q,0); c[i]=max(pic.rgb,0.); e[i]=pic.a; vec4 n=texelFetch(u_nd,q,0); d[i]=n.w;
    vec4 a=texelFetch(u_aux,q,0); if(n.w<lo) mark=abs(a.w); lo=min(lo,n.w); hi=max(hi,n.w); if(n.w<999.) solid+=1.; all+=c[i]; if(a.y>0.&&a.x<1.) aux=a; if(n.w<999.&&u_line>0.) aux.z=max(aux.z,a.z); }
  // The part in front owns the cell. Where it stops inside the cell, the letter becomes a line.
  float cut=lo<999.? lo*1.045+.02 : 1e9; vec3 sum=vec3(0); float m=0.; vec2 to=vec2(0); vec3 top=vec3(0); float tm=0.;
  for(int i=0;i<32;i++) if(d[i]<=cut||lo>999.){ vec2 p=vec2(float(i%4)-1.5,float(i/4)-3.5); sum+=c[i]; m+=1.; to+=p; float l=max(c[i].r,max(c[i].g,c[i].b)); if(l>tm){ tm=l; top=c[i]; } }
  // Lines inside a shape: the dots that hold one vote on where it lies and which way it runs.
  vec4 before=texelFetch(u_paux,cell,0); float v=0.; vec2 mid=vec2(0); vec3 hue=vec3(0), j=vec3(0);
  for(int i=0;i<32;i++) if(e[i]>.25&&d[i]<999.){ v+=e[i]; mid+=e[i]*vec2(float(i%4)-1.5,float(i/4)-3.5); hue+=c[i]*e[i]; }
  mid/=max(v,1e-4);
  for(int i=0;i<32;i++) if(e[i]>.25&&d[i]<999.){ vec2 p=vec2(float(i%4)-1.5,float(i/4)-3.5)-mid; j+=e[i]*vec3(p.x*p.x,p.x*p.y,p.y*p.y); }
  float sure=length(vec2(j.x-j.z,2.*j.y))/max(j.x+j.z,1e-4);
  // Where folds lie closer together than letters, lines would only be scratches. There the light does the work.
  float crowd=0.; ivec2 most=textureSize(u_img,0)-1;
  for(int y=0;y<6;y++)for(int x=0;x<8;x++) crowd+=texelFetch(u_img,clamp(b+ivec2((vec2(x,y)-vec2(2.,1.5)+.5)*vec2(u_sub)*vec2(.625,.5)),ivec2(0),most),0).a;
  crowd/=48.;
  vec3 mine=sum/max(m,1.); float part=m/32.; int sign_=0; float lum=max(mine.r,max(mine.g,mine.b));
  bool edge=lo<999.&&part>.14&&part<.86&&aux.z>.3;
  // Points of light that lie in the dark count by their brightest spot.
  if(solid<1.){ mine=mix(all/32.,top,.75); lum=max(mine.r,max(mine.g,mine.b)); }
  float l=pow(clamp(lum,0.,1.4),.62), step_=clamp((l-.10)/.80,0.,1.)*float(u_steps);
  bool drew=before.z<-1.5, within=!edge&&lo<999.&&lum<.8&&v<15.&&sure>.55&&v>(drew?2.6:3.4)&&crowd<(drew?.27:.23);
  if(within){ mine=max(mine,hue/v); lum=max(mine.r,max(mine.g,mine.b)); }
  float old=before.w; 
  // Two steps of light share a letter weight, so a round shape shows a few clear bands instead of speckle.
  float level=old>1.5&&abs(step_-old)<1.+u_hold? old : max(2.*floor(step_*.5+.5),1.); if(step_<.35) level=0.;
  if(edge&&lum>.012){
    vec2 g=to/max(m,1.); sign_=lying(vec2(-g.y,g.x),g.y,part); level=max(level,3.);
  } else if(within&&lum>.012){
    float an=.5*atan(2.*j.y,j.x-j.z); sign_=lying(vec2(cos(an),sin(an)),mid.y,.5); level=max(level,3.);
  } else if(level>0.){
    int k=int(level)-1; sign_=u_ramp[(int(mark+.5)-1)*30+min(k,9)*3+int(hash(vec2(cell))*2.999)];
    if(u_nwords>1&&level>=float(u_steps)-3.) sign_=int(texelFetch(u_words,ivec2((cell.x+(1000-cell.y)*7)%u_nwords,0),0).r);
  }
  o=vec4(mine,float(sign_)); o_aux=vec4(aux.x,aux.y,sign_>0&&edge?-1.:sign_>0&&within?-2.:l,level);
}
"""

# --- 6. drawing the letters, each one its own little card so they can fly -----------------------
GLYPH_VS = HEAD + """
uniform sampler2D u_cells, u_caux; uniform ivec2 u_grid; uniform float u_time, u_end; uniform int u_endkind;
uniform int u_nw; uniform vec4 u_wave[6];
out vec2 q; flat out vec3 col; flat out float glyph, tone, bg;
float h(float n){ return fract(sin(n*12.9898)*43758.5453); }
void main(){
  ivec2 cell=ivec2(gl_InstanceID%u_grid.x,gl_InstanceID/u_grid.x); vec4 c=texelFetch(u_cells,cell,0), a=texelFetch(u_caux,cell,0);
  vec2 g=vec2(u_grid), pos=vec2(cell)+.5; float id=float(gl_InstanceID); col=c.rgb; glyph=c.a; tone=a.z; bg=1.; float vis=1.;
  vec2 asp=vec2(1,2);
  if(a.x<1.){
    if(a.y==1.){ float k=clamp(a.x*1.7-h(id)*.7,0.,1.); float e=1.-pow(1.-k,3.); float an=h(id+3.)*6.283+(1.-e)*2.5; float r=(1.-e)*(.25+h(id+7.)*.9)*g.x*.5;
      pos+=vec2(cos(an),sin(an)*.5)*r; vis=smoothstep(0.,.25,k); col*=1.+1.5*(1.-e); bg=e; }
    if(a.y==2.){ float order=(1.-float(cell.y)/g.y)*.97+float(cell.x)/g.x*.03; float e=a.x*1.02-order; vis=step(0.,e); if(e>=0.&&e<.012){ col=col*2.+.35; glyph=-1.; } }
  }
  for(int i=0;i<u_nw;i++){ vec2 d=(pos-u_wave[i].xy)*asp; float r=length(d); float e=(r-u_wave[i].z)/(3.+u_wave[i].z*.12); float f=exp(-e*e)*u_wave[i].w; pos+=d/max(r,.01)/asp*f*3.; col*=1.+f*1.2; }
  if(u_end>0.){ float r=h(id+1.);
    if(u_endkind==1) vis*=step(u_end*1.02,r+.0001)*1.;
    if(u_endkind==2){ float k=clamp(u_end*1.6-r*.6,0.,1.); vec2 d=(pos-g*.5)*asp; float an=atan(d.y,d.x)+(h(id+5.)-.5)*1.4; pos+=vec2(cos(an),sin(an)*.5)*k*k*g.x*.9; pos.y-=k*k*4.; vis*=1.-smoothstep(.55,1.,k); bg*=1.-min(k*5.,1.); } }
  vec2 e=vec2(gl_VertexID&1,gl_VertexID>>1); q=e; bg*=step(.5,vis);
  col*=vis; vec2 p=(pos-.5+e)/g*2.-1.; if(vis<=0.) p=vec2(-5);
  gl_Position=vec4(p,0,1);
}
"""
GLYPH_FS = HEAD + """
in vec2 q; flat in vec3 col; flat in float glyph, tone, bg; uniform sampler2D u_atlas; uniform float u_nglyph, u_neat, u_fill, u_words, u_ink, u_lift; uniform vec3 u_mono; uniform vec2 u_cellpx; out vec4 o;
void main(){
  float a=glyph<0.?1.: glyph<.5?0.: texture(u_atlas,vec2((glyph+clamp(q.x,.002,.998))/u_nglyph,1.-q.y)).r;
  float m=max(col.r,max(col.g,col.b)); vec3 hue=col/max(m,1e-4); float b=pow(m,mix(u_lift,1.,u_words))*1.55;
  if(u_mono.r+u_mono.g+u_mono.b>0.) hue=mix(u_mono,vec3(1),smoothstep(.75,1.3,m)*.6);
  if(u_neat>0.){
    // Strong flat colour: the hue is pushed, the light comes in clear steps. Lines are lighter than what they surround.
    vec3 h=hue; float g=dot(h,vec3(.3,.59,.11)); h=clamp(mix(vec3(g),h,1.30),0.,1.);
    bool line=tone<0.; float k=line? .55+.45*pow(m,.4) : .20+1.05*smoothstep(.12,.95,tone);
    if(line) h=mix(h,vec3(1),tone<-1.5?.22:.42); h=mix(h,vec3(1),.55*smoothstep(1.02,1.25,tone));
    float band=smoothstep(.02,.10,q.y)*smoothstep(.98,.90,q.y); vec3 c=h*k*a*1.05+(line?vec3(0):h*u_fill*smoothstep(.45,1.,tone)*band*(1.-a)); o=vec4(c,max(a,bg)); return; }
  if(u_ink>0.){ vec3 wash=pow(col,vec3(.68)), pen=mix(vec3(.035,.03,.05),col*.45,.6); float w=u_fill*smoothstep(0.,.12,tone)*bg, k=a+w*(1.-a); o=vec4(mix(wash,pen,a/max(k,1e-4)),k); return; }
  vec3 c=hue*b*a+col*u_fill*smoothstep(.15,.7,tone)*bg*(1.-a); o=vec4(c,max(a,bg));
}
"""

# --- 6b. the "code" look: the picture stays whole and numbers lie on top of it -----------------
# Each number says how bright its spot is, 1 to 9. The darkest spots stay empty.
LEVEL_FS = HEAD + """
uniform sampler2D u_img, u_aux, u_prev; uniform vec2 u_grid; out vec4 o;
const float AT[9]=float[9](.105,.145,.205,.285,.345,.390,.470,.600,.800);
void main(){
  vec2 cell=floor(gl_FragCoord.xy); vec3 c=vec3(0); vec4 a=vec4(1,0,0,0);
  for(int y=0;y<7;y++)for(int x=0;x<5;x++){ vec2 q=(cell+(vec2(x,y)+.5)/vec2(5,7))/u_grid; c+=texture(u_img,q).rgb; vec4 b=texture(u_aux,q); if(b.y>0.&&b.x<1.) a=b; }
  c/=35.; float l=pow(max(dot(c,vec3(.2126,.7152,.0722)),0.),1./2.2);
  float old=texelFetch(u_prev,ivec2(cell),0).a, now=0.;
  // A number only changes when the light clearly has, so it does not flicker.
  for(int i=0;i<9;i++) if(l>AT[i]+(old>=float(i+1)?-.006:.006)) now=float(i+1);
  if(a.x<1.&&fract(sin(dot(cell,vec2(12.9898,78.233)))*43758.5)>a.x*1.05) now=0.;
  o=vec4(c,now);
}
"""
CODE_FS = HEAD + """
in vec2 uv; uniform sampler2D u_img, u_level, u_digits; uniform vec2 u_grid, u_res; uniform float u_time, u_grain, u_see, u_end; uniform vec3 u_bg;
uniform int u_nw; uniform vec4 u_wave[6]; out vec4 o;
float h(vec3 p){ p=fract(p*.1031); p+=dot(p,p.zyx+31.32); return fract((p.x+p.y)*p.z); }
vec3 lin(vec3 c){ return pow(c,vec3(2.2)); }
void main(){
  vec2 p=uv; float push=0.;
  for(int i=0;i<u_nw;i++){ vec2 d=(p-u_wave[i].xy)*vec2(1,u_res.y/u_res.x); float r=length(d); float e=(r-u_wave[i].z)/(.015+u_wave[i].z*.12); float f=exp(-e*e)*u_wave[i].w; p-=d/max(r,.001)*f*.02; push+=f; }
  vec3 pic=texture(u_img,p).rgb; vec2 g=p*u_grid, cell=floor(g); vec4 L=texelFetch(u_level,ivec2(clamp(cell,vec2(0),u_grid-1.)),0);
  float n=L.a; vec3 dig=n<2.5?vec3(.40,.20,.66):n<3.5?vec3(.55,.25,.68):n<4.5?vec3(.80,.28,.44):n<5.5?vec3(.86,.38,.42):n<6.5?vec3(.90,.76,.60):n<7.5?vec3(.94,.83,.68):vec3(.98,.93,.84);
  // On strong colours the numbers take a light version of that colour.
  float hi=max(L.r,max(L.g,L.b)), lo=min(L.r,min(L.g,L.b)), sat=smoothstep(.80,.97,(hi-lo)/max(hi,1e-4))*smoothstep(.006,.03,hi);
  if(n<5.5) dig=mix(dig,pow(L.rgb/max(hi,1e-4),vec3(.45))*.62+vec3(.30,.10,.14),sat*.85);
  vec2 f=fract(g); float a=n<.5?0.:texture(u_digits,vec2((n-1.+clamp(f.x,.01,.99))/9.,1.-f.y)).r;
  float fine=(h(vec3(floor(uv*u_res),floor(u_time*12.)))-.5)+.6*(h(vec3(floor(uv*u_res*.5),floor(u_time*12.)+9.))-.5);
  float m=pow(max(dot(pic,vec3(.3,.6,.1)),0.),.4545);
  vec3 show=pow(max(pic,0.),vec3(.4545))+fine*u_grain*(.35+1.3*m*(1.-.6*m));
  show=mix(show,dig,a*u_see*(n<3.5?.72:1.)); show+=push*.12;
  vec3 c=lin(max(show,0.)); if(u_end>0.&&h(vec3(cell,3.))<u_end*1.02) c=u_bg;
  o=vec4(c,2);
}
"""

# --- 6c. loose letters: any place, any angle, so they can follow a body or fly -----------------------
LOOSE_VS = HEAD + """
in vec3 in_at; in vec3 in_way; in vec3 in_col; in vec2 in_kind;
uniform mat4 u_vp, u_model; uniform float u_px, u_end, u_least; uniform vec2 u_res; uniform vec3 u_eye;
out vec2 q; flat out vec3 col; flat out float glyph, far;
float h(float n){ return fract(sin(n*12.9898)*43758.5453); }
void main(){
  vec4 w=u_model*vec4(in_at,1), p=u_vp*w; vec2 s=p.xy/p.w*u_res*.5; vec2 x=vec2(1,0);
  if(dot(in_way,in_way)>1e-9){ vec4 e=u_vp*(u_model*vec4(in_at+in_way*.02,1)); vec2 d=e.xy/e.w*u_res*.5-s; if(dot(d,d)>1e-6) x=normalize(d); }
  if(x.x<0.) x=-x;                                   // never upside down
  float id=float(gl_InstanceID), size=max(in_kind.x*u_px/p.w,u_least); col=in_col; glyph=in_kind.y; far=length(w.xyz-u_eye);
  if(u_end>0.){ float k=clamp(u_end*1.5-h(id)*.5,0.,1.); s+=vec2(h(id+1.)-.5,h(id+2.)-.5)*k*k*u_res.x*.35; col*=1.-k; }
  vec2 e=vec2(gl_VertexID&1,gl_VertexID>>1); q=e; vec2 o=(e-.5)*vec2(size,size*2.); s+=x*o.x+vec2(-x.y,x.x)*o.y;
  gl_Position=p.w<.05||glyph<.5? vec4(-5,-5,0,1) : vec4(s/(u_res*.5),0,1);
}
"""
LOOSE_FS = HEAD + """
in vec2 q; flat in vec3 col; flat in float glyph, far; uniform sampler2D u_atlas, u_nd; uniform float u_nglyph; uniform vec2 u_res; out vec4 o;
void main(){ float a=texture(u_atlas,vec2((glyph+clamp(q.x,.01,.99))/u_nglyph,1.-q.y)).r; if(texture(u_nd,gl_FragCoord.xy/u_res).w<far-.03) discard; o=vec4(col*a,a); }
"""

# --- 7. glow and finish -------------------------------------------------------------------------
DOWN_FS = HEAD + """
in vec2 uv; uniform sampler2D u_t; uniform vec2 u_px; uniform float u_cut; out vec4 o;
void main(){ vec3 s=vec3(0); float ws=0.; for(int x=-1;x<=2;x++)for(int y=-1;y<=2;y++){ vec2 d=vec2(x,y)-.5; float w=exp(-dot(d,d)*.5); s+=texture(u_t,uv+d*u_px).rgb*w; ws+=w; }
  s/=ws; float l=max(s.r,max(s.g,s.b)); if(u_cut>0.) s*=smoothstep(u_cut*.3,u_cut*1.6,l); o=vec4(s,1); }
"""
UP_FS = HEAD + """
in vec2 uv; uniform sampler2D u_t; uniform vec2 u_px; uniform float u_k; out vec4 o;
void main(){ vec3 s=texture(u_t,uv).rgb*4.; vec2 d=u_px; for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++) if(x!=0||y!=0) s+=texture(u_t,uv+vec2(x,y)*d).rgb*(x*y==0?2.:1.); o=vec4(s/16.*u_k,1); }
"""
TRAIL_FS = HEAD + """
in vec2 uv; uniform sampler2D u_now, u_old; uniform float u_keep; out vec4 o;
void main(){ o=vec4(max(texture(u_now,uv).rgb,texture(u_old,uv).rgb*u_keep),1); }
"""
FINAL_FS = HEAD + """
in vec2 uv; uniform sampler2D u_let, u_bloom, u_trail; uniform vec3 u_bg, u_tint; uniform float u_glow, u_trails, u_time, u_scan, u_curve, u_ink, u_vig, u_glitch, u_flash, u_invert, u_clear; uniform vec2 u_res; out vec4 o;
float h(float n){ return fract(sin(n*91.7)*43758.5); }
void main(){
  vec2 p=uv; if(u_curve>0.){ vec2 c=p*2.-1.; c*=1.+u_curve*dot(c.yx,c.yx)*vec2(1,1); p=c*.5+.5; if(p.x<0.||p.x>1.||p.y<0.||p.y>1.){ o=vec4(u_bg*.4,1); return; } }
  float sh=0.; if(u_glitch>0.){ float r=floor(p.y*34.), k=floor(u_time*18.); if(h(r+k*7.)<u_glitch*.55) p.x+=(h(r*3.+k)-.5)*.16*u_glitch; sh=.008*u_glitch; }
  vec4 L=texture(u_let,p); vec3 c=L.rgb; if(sh>0.){ c.r=texture(u_let,p+vec2(sh,0)).r; c.b=texture(u_let,p-vec2(sh,0)).b; }
  vec3 bl=texture(u_bloom,p).rgb; float bm=max(bl.r,max(bl.g,bl.b)); bl*=bm/(bm+u_clear+1e-5);          // faint haze falls away, so black stays black
  if(u_ink>0.){ vec3 paper=u_bg*(1.-.03*h(dot(floor(p*u_res),vec2(1.3,7.1)))); o=vec4(pow(clamp(mix(paper,L.rgb/max(L.a,1e-3),clamp(L.a,0.,1.)),0.,1.),vec3(1./2.2)),1); float v=length(uv-.5); o.rgb*=1.-.18*v*v; return; }
  c+=bl*u_glow+texture(u_trail,p).rgb*u_trails*.5;
  c+=u_bg*(1.-clamp(L.a*.5,0.,1.));
  if(u_scan>0.) c*=1.-u_scan*(.5+.5*cos(p.y*u_res.y*3.14159*2./4.));
  float v=length((uv-.5)*vec2(.9,1.)); c*=1.-u_vig*smoothstep(.35,.85,v);
  c+=u_flash; c=mix(c,1.-clamp(c,0.,1.),u_invert);
  c=c/(1.+max(max(c.r,max(c.g,c.b))-1.,0.)*.8)+max(max(c.r,max(c.g,c.b))-1.,0.)*.12;
  o=vec4(pow(clamp(c,0.,1.),vec3(1./2.2)),1);
}
"""
