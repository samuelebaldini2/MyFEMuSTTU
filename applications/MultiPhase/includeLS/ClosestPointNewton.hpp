#pragma once
// Reference-cell closest point solver for tensor Q2 (QUAD9/HEX27).
// Independently implemented from the constrained Newton formulation of
// CAMCoS 9 (2014), 107-141, doi:10.2140/camcos.2014.9.107.
// No FEMuS, MPI or external dependencies. No polynomial extrapolation.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>
#include <numeric>
namespace closest_point {
using Point=std::array<double,3>;
inline double dot(const Point&a,const Point&b,unsigned d){double s=0;for(unsigned i=0;i<d;++i)s+=a[i]*b[i];return s;}
inline Point sub(const Point&a,const Point&b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
inline double norm(const Point&a,unsigned d){return std::sqrt(dot(a,a,d));}
inline unsigned pow3(unsigned d){return d==3?27:d==2?9:d==1?3:1;}
struct Options {double tolerance=2.e-12; unsigned maxIterations=40,maxBacktracks=18, samples=3, startsPerFace=2; double maxStep=0.75;};
struct Result {
  bool valid=false,stationary=false; // stationary on the reported stratum, not a global certificate
  Point xi{{0,0,0}},x{{0,0,0}};
  double distance=std::numeric_limits<double>::infinity(), levelResidual=0, kktResidual=0;
  unsigned fixed=0, iterations=0;
  unsigned cell=std::numeric_limits<unsigned>::max();
};
struct Evaluation {double g=0;Point dg{{0,0,0}},x{{0,0,0}};double G[3][3]={},J[3][3]={},H[3][3][3]={};};
// Tensor index i+3*j+9*k, coordinates -1,0,1 in each direction.
// Use FromNodal to adapt any FEMuS local ordering without assuming it.
struct Cell {
  unsigned dim; std::vector<double> g;std::vector<Point> X; double scale=0,h=0;
  Point lo{{0,0,0}},hi{{0,0,0}};
  std::vector<Point> seeds;
  Cell(unsigned d,std::vector<double> values,std::vector<Point> coords):dim(d),g(std::move(values)),X(std::move(coords)){
    if((d!=2&&d!=3)||g.size()!=pow3(d)||X.size()!=g.size())throw std::invalid_argument("Expected QUAD9/HEX27");
    for(unsigned i=0;i<g.size();++i){if(!std::isfinite(g[i]))throw std::invalid_argument("nonfinite level set");scale=std::max(scale,std::abs(g[i]));for(unsigned a=0;a<d;++a)if(!std::isfinite(X[i][a]))throw std::invalid_argument("nonfinite geometry");}
    if(!(scale>0))throw std::invalid_argument("identically zero cell");
    // Bounding box of Bernstein control points encloses the entire mapped cell.
    for(unsigned a=0;a<d;++a){std::vector<double> v(g.size());for(unsigned i=0;i<v.size();++i)v[i]=X[i][a];bernstein(v,d);auto mm=std::minmax_element(v.begin(),v.end());lo[a]=*mm.first;hi[a]=*mm.second;}
    h=norm(sub(hi,lo),d);if(!(h>0)||!std::isfinite(h))throw std::invalid_argument("degenerate cell");
    for(double&v:g)v/=scale;
    if(dim==2)for(auto& p:X)p[2]=0.;
  }
  static Cell FromNodal(unsigned d,const std::vector<Point>&ref,const std::vector<Point>&x,const std::vector<double>&v){
    const unsigned n=pow3(d);if(ref.size()!=n||x.size()!=n||v.size()!=n)throw std::invalid_argument("nodal sizes");std::vector<double> z(n);std::vector<Point> y(n);std::vector<bool> used(n,false);
    for(unsigned i=0;i<n;++i){unsigned k=0,s=1;for(unsigned a=0;a<d;++a,s*=3){long j=std::lround(ref[i][a]+1);if(j<0||j>2||std::abs(ref[i][a]+1-j)>1.e-10)throw std::invalid_argument("reference nodes must be -1,0,1");k+=s*unsigned(j);}if(used[k])throw std::invalid_argument("duplicate node");used[k]=true;z[k]=v[i];y[k]=x[i];}return Cell(d,z,y);
  }
  static void bernstein(std::vector<double>&v,unsigned d){for(unsigned a=0,s=1;a<d;++a,s*=3)for(unsigned i=0;i<v.size();i+=3*s)for(unsigned j=0;j<s;++j)v[i+j+s]=2*v[i+j+s]-.5*(v[i+j]+v[i+j+2*s]);}
  bool mayCut()const{auto v=g;bernstein(v,dim);auto m=std::minmax_element(v.begin(),v.end());return *m.first<=0&&*m.second>=0;}
  double lowerBound(const Point&q)const{double s=0;for(unsigned a=0;a<dim;++a){double t=std::max(0.,std::max(lo[a]-q[a],q[a]-hi[a]));s+=t*t;}return std::sqrt(s);}
  Evaluation eval(const Point&p)const{
    double b[3][3]={},db[3][3]={};const double ddb[3]={1,-2,1};
    for(unsigned a=0;a<dim;++a){double t=p[a];b[a][0]=.5*t*(t-1);b[a][1]=1-t*t;b[a][2]=.5*t*(t+1);db[a][0]=t-.5;db[a][1]=-2*t;db[a][2]=t+.5;}
    Evaluation E;E.x=X[0];for(unsigned i=0;i<g.size();++i){unsigned j[3]={i%3,(i/3)%3,(i/9)%3};double B=1;for(unsigned a=0;a<dim;++a)B*=b[a][j[a]];E.g+=g[i]*B;for(unsigned a=0;a<dim;++a)E.x[a]+=(X[i][a]-X[0][a])*B;
      for(unsigned a=0;a<dim;++a){double D=db[a][j[a]];for(unsigned k=0;k<dim;++k)if(k!=a)D*=b[k][j[k]];E.dg[a]+=g[i]*D;for(unsigned k=0;k<dim;++k)E.J[k][a]+=(X[i][k]-X[0][k])*D;
        for(unsigned c=0;c<dim;++c){double DD=a==c?ddb[j[a]]:db[a][j[a]]*db[c][j[c]];for(unsigned k=0;k<dim;++k)if(k!=a&&k!=c)DD*=b[k][j[k]];E.G[a][c]+=g[i]*DD;for(unsigned k=0;k<dim;++k)E.H[k][a][c]+=(X[i][k]-X[0][k])*DD;}}
    }return E;
  }
  static std::vector<double> roots(double l,double m,double r){double a=.5*(l+r)-m,b=.5*(r-l),c=m;double s=std::max({std::abs(a),std::abs(b),std::abs(c)});if(s==0)return {-1,0,1};a/=s;b/=s;c/=s;const double eps=32*std::numeric_limits<double>::epsilon();std::vector<double> out;
    auto add=[&](double x){if(std::isfinite(x)&&x>=-1-eps&&x<=1+eps)out.push_back(std::max(-1.,std::min(1.,x)));};
    if(std::abs(a)<=eps){if(std::abs(b)>eps)add(-c/b);return out;}double disc=b*b-4*a*c;if(disc< -eps*(b*b+std::abs(4*a*c)))return out;double t=-.5*(b+std::copysign(std::sqrt(std::max(0.,disc)),b));if(t==0)add(-b/(2*a));else{add(t/a);add(c/t);}return out;
  }
  // Exact roots on tensor fibers. Not a certified sampler for enclosed/tiny cuts.
  void sample(unsigned n=3){if(n<2)throw std::invalid_argument("sample resolution");seeds.clear();for(unsigned a=0;a<dim;++a){unsigned count=dim==2?n:n*n;for(unsigned i=0;i<count;++i){Point p{{0,0,0}};unsigned k=i;for(unsigned b=0;b<dim;++b)if(b!=a){p[b]=-1.+2.*(k%n)/(n-1);k/=n;}p[a]=-1;double l=eval(p).g;p[a]=0;double m=eval(p).g;p[a]=1;double r=eval(p).g;for(double z:roots(l,m,r)){p[a]=z;addSeed(p);}}}}
  void addSeed(Point p){for(unsigned a=0;a<dim;++a)if(!std::isfinite(p[a])||p[a]<-1||p[a]>1)throw std::invalid_argument("seed outside reference cell");for(const auto& s:seeds)if(norm(sub(s,p),dim)<1.e-12)return;seeds.push_back(p);}
};
inline bool linearSolve(double A[4][4],double b[4],unsigned n,double x[4]){double s=0;for(unsigned i=0;i<n;++i)for(unsigned j=0;j<n;++j)s=std::max(s,std::abs(A[i][j]));if(!(s>0))return false;for(unsigned i=0;i<n;++i){unsigned p=i;for(unsigned j=i+1;j<n;++j)if(std::abs(A[j][i])>std::abs(A[p][i]))p=j;if(std::abs(A[p][i])<1.e-14*s)return false;for(unsigned j=i;j<n;++j)std::swap(A[i][j],A[p][j]);std::swap(b[i],b[p]);for(unsigned k=i+1;k<n;++k){double f=A[k][i]/A[i][i];for(unsigned j=i+1;j<n;++j)A[k][j]-=f*A[i][j];b[k]-=f*b[i];}}
  for(int i=int(n)-1;i>=0;--i){double t=b[i];for(unsigned j=i+1;j<n;++j)t-=A[i][j]*x[j];x[i]=t/A[i][i];if(!std::isfinite(x[i]))return false;}return true;
}
struct KKT {double F[4]={},A[4][4]={},merit=0;Evaluation e;};
inline KKT system(const Cell&c,const Point&q,const Point&p,double lambda,const unsigned*free,unsigned n,bool constrained,bool quasi=false){KKT k;k.e=c.eval(p);const auto&e=k.e;Point r=sub(e.x,q);double h2=c.h*c.h;for(unsigned i=0;i<n;++i){unsigned a=free[i];for(unsigned z=0;z<c.dim;++z)k.F[i]+=e.J[z][a]*r[z]/h2;if(constrained)k.F[i]+=lambda*e.dg[a];for(unsigned j=0;j<n;++j){unsigned b=free[j];for(unsigned z=0;z<c.dim;++z)k.A[i][j]+=(e.J[z][a]*e.J[z][b]+(quasi?0:r[z]*e.H[z][a][b]))/h2;if(constrained&&!quasi)k.A[i][j]+=lambda*e.G[a][b];}if(constrained)k.A[i][n]=k.A[n][i]=e.dg[a];}if(constrained)k.F[n]=e.g;for(unsigned i=0;i<n+unsigned(constrained);++i)k.merit+=k.F[i]*k.F[i];return k;}
inline bool minimum(const KKT&k,unsigned n,bool constrained){ // tangent-space Hessian test
  double a[3][3]={};unsigned m=n;double T[3][3]={};
  if(!constrained){for(unsigned i=0;i<n;++i)T[i][i]=1;}else{Point g{{0,0,0}};for(unsigned i=0;i<n;++i)g[i]=k.A[i][n];double gn=norm(g,n);if(gn<1.e-14)return false;for(unsigned i=0;i<n;++i)g[i]/=gn;m=0;for(unsigned j=0;j<n&&m<n-1;++j){Point v{{0,0,0}};v[j]=1;for(unsigned i=0;i<n;++i)v[i]-=g[j]*g[i];for(unsigned l=0;l<m;++l){double s=0;for(unsigned i=0;i<n;++i)s+=T[i][l]*v[i];for(unsigned i=0;i<n;++i)v[i]-=s*T[i][l];}double z=norm(v,n);if(z>1.e-8){for(unsigned i=0;i<n;++i)T[i][m]=v[i]/z;++m;}}}
  double scale=1;for(unsigned i=0;i<m;++i)for(unsigned j=0;j<m;++j){for(unsigned a0=0;a0<n;++a0)for(unsigned b=0;b<n;++b)a[i][j]+=T[a0][i]*k.A[a0][b]*T[b][j];scale=std::max(scale,std::abs(a[i][j]));} // all principal minors of shifted symmetric matrix
  for(unsigned i=0;i<m;++i)a[i][i]+=1.e-10*scale;
  for(unsigned i=0;i<m;++i){if(a[i][i]<=0)return false;for(unsigned j=i+1;j<m;++j)for(unsigned z=i+1;z<m;++z)a[j][z]-=a[j][i]*a[i][z]/a[i][i];}return true;
}
inline void consider(Result&best,const Cell&c,const Point&q,const Point&p,bool stat,unsigned fixed,unsigned it,double res,const Options&o){auto e=c.eval(p);if(!std::isfinite(e.g)||std::abs(e.g)>o.tolerance)return;double d=norm(sub(e.x,q),c.dim);if(!std::isfinite(d))return;if(!best.valid||d<best.distance-8*std::numeric_limits<double>::epsilon()*c.h||(std::abs(d-best.distance)<=8*std::numeric_limits<double>::epsilon()*c.h&&stat&&!best.stationary)){best.valid=true;best.stationary=stat;best.xi=p;best.x=e.x;best.distance=d;best.levelResidual=std::abs(e.g);best.kktResidual=res;best.fixed=fixed;best.iterations=it;}}
// Optional diagnostics do not change the Newton acceptance rules.
enum class PolishStop { Converged, DegenerateGradient, Nonfinite, SecondOrder,
                        IterationLimit, Singular, LineSearch };
struct PolishDiagnostics {
  PolishStop stop=PolishStop::Nonfinite;
  unsigned outsideTrials=0;
  bool finalOutside=false;
};
// Newton on one stratum (fixed reference coordinates are exactly +/-1).
inline void polish(const Cell&c,const Point&q,Point p,const unsigned*free,unsigned n,bool constrained,Result&best,const Options&o,PolishDiagnostics* report=nullptr){
  if(report) *report=PolishDiagnostics{};
  auto stop=[&](PolishStop why){if(report)report->stop=why;};
  auto init=system(c,q,p,0,free,n,constrained);double lambda=0,gg=0;if(constrained){for(unsigned i=0;i<n;++i){lambda-=init.F[i]*init.e.dg[free[i]];gg+=init.e.dg[free[i]]*init.e.dg[free[i]];}if(gg<1.e-28){stop(PolishStop::DegenerateGradient);return;}lambda/=gg;}
  for(unsigned it=0;it<=o.maxIterations;++it){auto k=system(c,q,p,lambda,free,n,constrained);if(!std::isfinite(k.merit)){stop(PolishStop::Nonfinite);return;}double res=std::sqrt(k.merit);if(res<=o.tolerance&&std::abs(k.e.g)<=o.tolerance){if(minimum(k,n,constrained)){consider(best,c,q,p,true,c.dim-n,it,res,o);stop(PolishStop::Converged);}else stop(PolishStop::SecondOrder);return;}if(it==o.maxIterations){stop(PolishStop::IterationLimit);return;}
    bool accepted=false,solved=false,outside=false;for(unsigned mode=0;mode<2&&!accepted;++mode){auto K=mode?system(c,q,p,lambda,free,n,constrained,true):k;double rhs[4]={},step[4]={};unsigned size=n+unsigned(constrained);for(unsigned i=0;i<size;++i)rhs[i]=-K.F[i];if(!linearSolve(K.A,rhs,size,step))continue;solved=true;double a=1.;for(unsigned i=0;i<n;++i)if(std::abs(step[i])>o.maxStep)a=std::min(a,o.maxStep/std::abs(step[i]));
      for(unsigned bt=0;bt<=o.maxBacktracks;++bt,a*=.5){Point t=p;bool inside=true;for(unsigned i=0;i<n;++i){unsigned j=free[i];t[j]+=a*step[i];if(t[j]<-1-1.e-14||t[j]>1+1.e-14)inside=false;t[j]=std::max(-1.,std::min(1.,t[j]));}if(!inside){outside=true;if(report)++report->outsideTrials;continue;}double l=lambda+(constrained?a*step[n]:0);auto trial=system(c,q,t,l,free,n,constrained);if(trial.merit<k.merit){p=t;lambda=l;accepted=true;break;}}
    }if(!accepted){if(report)report->finalOutside=outside;stop(solved?PolishStop::LineSearch:PolishStop::Singular);return;}
  }
}
// Enumerate interiors, faces, edges and vertices; choose smallest feasible result.
// Multiple initial guesses are local, not an exhaustive global minimization.
inline Result ClosestPoint(const Cell&c,const Point&q,const Options&o={}){
  if(!(o.tolerance>0)||!(o.maxStep>0)||o.startsPerFace==0||o.samples<2)throw std::invalid_argument("invalid closest-point options");
  for(unsigned a=0;a<c.dim;++a)if(!std::isfinite(q[a]))throw std::invalid_argument("nonfinite query");
  Result best;for(unsigned code=0;code<pow3(c.dim);++code){unsigned k=code,n=0,free[3]={};Point base{{0,0,0}};for(unsigned a=0;a<c.dim;++a){unsigned t=k%3;k/=3;if(t==1)free[n++]=a;else base[a]=t==0?-1:1;}
    if(n==0){consider(best,c,q,base,true,c.dim,0,0,o);continue;}
    // Check whether the entire stratum is zero by its tensor Q2 nodes.
    bool zero=true;for(unsigned i=0;i<pow3(n);++i){Point p=base;unsigned j=i;for(unsigned a=0;a<n;++a){p[free[a]]=int(j%3)-1;j/=3;}if(std::abs(c.eval(p).g)>32*std::numeric_limits<double>::epsilon()){zero=false;break;}}
    if(zero){polish(c,q,base,free,n,false,best,o);continue;}
    if(n==1){Point p=base;unsigned a=free[0];p[a]=-1;double l=c.eval(p).g;p[a]=0;double m=c.eval(p).g;p[a]=1;double r=c.eval(p).g;for(double t:Cell::roots(l,m,r)){p[a]=t;consider(best,c,q,p,true,c.dim-1,0,0,o);}continue;}
    std::vector<std::pair<double,Point>> candidates;for(const auto&p:c.seeds){bool match=true;for(unsigned a=0;a<c.dim;++a){bool f=false;for(unsigned j=0;j<n;++j)f|=free[j]==a;if(!f&&std::abs(p[a]-base[a])>1.e-12)match=false;}if(match){Point t=p;for(unsigned a=0;a<c.dim;++a){bool f=false;for(unsigned j=0;j<n;++j)f|=free[j]==a;if(!f)t[a]=base[a];}double d=norm(sub(c.eval(t).x,q),c.dim);candidates.push_back({d,t});consider(best,c,q,t,false,c.dim-n,0,std::numeric_limits<double>::infinity(),o);}}
    std::sort(candidates.begin(),candidates.end(),[](const std::pair<double,Point>&a,const std::pair<double,Point>&b){return a.first<b.first;});for(unsigned i=0;i<std::min<unsigned>(o.startsPerFace,candidates.size());++i)polish(c,q,candidates[i].second,free,n,true,best,o);
    if(candidates.empty())polish(c,q,base,free,n,true,best,o);
  }return best;
}
// Caller supplies potentially relevant cells (e.g. retrieved using marker element IDs).
// Safe Bernstein AABB pruning given a valid feasible upper bound.
inline Result Search(const std::vector<Cell>&cells,const Point&q,const Options&o={}){Result best;std::vector<std::pair<double,unsigned>> order;for(unsigned i=0;i<cells.size();++i)order.push_back({cells[i].lowerBound(q),i});std::sort(order.begin(),order.end());for(auto v:order){if(best.valid&&v.first>best.distance+1.e-12*cells[v.second].h)break;auto r=ClosestPoint(cells[v.second],q,o);if(r.valid&&(!best.valid||r.distance<best.distance)){r.cell=v.second;best=r;}}return best;}
// Reusable cell BVH. Keep the cell array unchanged for this object's lifetime.
class SearchIndex {
  struct Node {Point lo{{0,0,0}},hi{{0,0,0}};unsigned begin=0,end=0;int left=-1,right=-1;};
  const std::vector<Cell>& cells_;unsigned dim_=0;std::vector<unsigned> ids_;std::vector<Node> nodes_;
  int build(unsigned a,unsigned b){Node n;n.begin=a;n.end=b;n.lo=cells_[ids_[a]].lo;n.hi=cells_[ids_[a]].hi;
    for(unsigned i=a+1;i<b;++i)for(unsigned d=0;d<dim_;++d){n.lo[d]=std::min(n.lo[d],cells_[ids_[i]].lo[d]);n.hi[d]=std::max(n.hi[d],cells_[ids_[i]].hi[d]);}
    int k=int(nodes_.size());nodes_.push_back(n);if(b-a>4){unsigned d=0;for(unsigned j=1;j<dim_;++j)if(n.hi[j]-n.lo[j]>n.hi[d]-n.lo[d])d=j;unsigned m=a+(b-a)/2;std::nth_element(ids_.begin()+a,ids_.begin()+m,ids_.begin()+b,[&](unsigned i,unsigned j){return cells_[i].lo[d]+cells_[i].hi[d]<cells_[j].lo[d]+cells_[j].hi[d];});int l=build(a,m),r=build(m,b);nodes_[k].left=l;nodes_[k].right=r;}return k;}
  double bound(const Node&n,const Point&q)const{double s=0;for(unsigned d=0;d<dim_;++d){double v=std::max(0.,std::max(n.lo[d]-q[d],q[d]-n.hi[d]));s+=v*v;}return std::sqrt(s);}
  void visit(int k,const Point&q,const Options&o,Result&best,double upper)const{const Node&n=nodes_[k];double scale=0;for(unsigned d=0;d<dim_;++d)scale=std::max(scale,std::max(std::abs(n.lo[d]),std::abs(n.hi[d])));double pad=1.e-12*std::max(scale,1.e-30);if(bound(n,q)>std::min(best.distance,upper)+pad)return;
    if(n.left>=0){int a=n.left,b=n.right;if(bound(nodes_[a],q)>bound(nodes_[b],q))std::swap(a,b);visit(a,q,o,best,upper);visit(b,q,o,best,upper);return;}
    for(unsigned i=n.begin;i<n.end;++i){unsigned j=ids_[i];const auto& c=cells_[j];if(c.lowerBound(q)>std::min(best.distance,upper)+pad)continue;auto r=ClosestPoint(c,q,o);if(r.valid&&(!best.valid||r.distance<best.distance)){r.cell=j;best=r;}}
  }
public:
  explicit SearchIndex(const std::vector<Cell>& cells):cells_(cells),ids_(cells.size()){if(cells.empty())return;dim_=cells.front().dim;for(const auto&c:cells)if(c.dim!=dim_)throw std::invalid_argument("mixed dimensions");std::iota(ids_.begin(),ids_.end(),0u);build(0,ids_.size());}
  // upper must be a feasible distance bound, not a distance to an off-interface marker.
  Result search(const Point&q,const Options&o={},double upper=std::numeric_limits<double>::infinity())const{Result r;if(!nodes_.empty())visit(0,q,o,r,upper);return r;}
};
} // namespace closest_point
