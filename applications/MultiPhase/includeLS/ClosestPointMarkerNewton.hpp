#pragma once
#include "ClosestPointNewton.hpp"

// Marker-seeded, in-element specialization of the constrained closest-point Newton method.
// No independent sampling and no extrapolation of the Q2 polynomial.
namespace closest_point_reinit {
using closest_point::Point;
using closest_point::Cell;
using closest_point::Options;
using closest_point::Result;

// Invert the marker's physical position on its KNOWN parent cell.
// Coordinates and residuals are scaled with the cell diameter.
inline bool MarkerReference(const Cell& c, const Point& marker, Point& xi) {
  using namespace closest_point;
  xi={{0.,0.,0.}};
  const double tol=std::max(2.e-12*c.h,
      16.*std::numeric_limits<double>::epsilon()*std::max(c.h,norm(marker,c.dim)));
  for(unsigned it=0;it<=40;++it) {
    auto e=c.eval(xi); Point r=sub(e.x,marker);
    double error=norm(r,c.dim);
    if(!std::isfinite(error)) return false;
    if(error<=tol) return true;
    if(it==40) return false;
    double A[4][4]={},b[4]={},dx[4]={};
    for(unsigned i=0;i<c.dim;++i) {
      b[i]=-r[i]/c.h;
      for(unsigned j=0;j<c.dim;++j) A[i][j]=e.J[i][j]/c.h;
    }
    if(!linearSolve(A,b,c.dim,dx)) return false;
    bool accepted=false;
    for(double a=1.;a>=std::ldexp(1.,-18);a*=.5) {
      Point trial=xi;
      for(unsigned j=0;j<c.dim;++j)
        trial[j]=std::max(-1.,std::min(1.,xi[j]+a*dx[j]));
      if(norm(sub(c.eval(trial).x,marker),c.dim)<error) {
        xi=trial; accepted=true; break;
      }
    }
    if(!accepted) return false;
  }
  return false;
}

enum class Status { InvalidSeed=0, NotConverged=1, Converged=2 };
struct Attempt { Status status=Status::InvalidSeed; Result result; closest_point::PolishDiagnostics diagnostics; };
inline Attempt PolishMarker(const Cell& c,const Point& query,const Point& marker,
                            const Options& options={}) {
  Attempt a; Point xi;
  if(!MarkerReference(c,marker,xi)) return a;
  // Marker generator guarantees a relative root residual of order 1e-12.
  // Reject inconsistent marker/element associations rather than polish them.
  if(std::abs(c.eval(xi).g)>std::max(1.e-9,100.*options.tolerance)) return a;
  a.status=Status::NotConverged;
  const unsigned free[3]={0,1,2};
  // Full KKT system, not just a root test or a face-restricted stationarity test.
  closest_point::polish(c,query,xi,free,c.dim,true,a.result,options,&a.diagnostics);
  if(a.result.valid && a.result.stationary && a.result.fixed==0)
    a.status=Status::Converged;
  return a;
}

// Only proper boundary strata are visited. The returned candidate is a
// stationary point on its stratum (or an isolated edge/vertex root), not
// a certificate of stationarity on the complete piecewise interface.
// Caller supplies a cell sampled once at recovery time, not an advection cloud.
inline Result BoundaryClosestPoint(const Cell& c,const Point& q,const Options& o={}) {
  using namespace closest_point;
  Result best;
  for(unsigned code=0;code<pow3(c.dim);++code) {
    unsigned k=code,n=0,free[3]={}; Point base{{0.,0.,0.}};
    for(unsigned d=0;d<c.dim;++d) {
      const unsigned t=k%3;k/=3;
      if(t==1)free[n++]=d;else base[d]=t==0?-1.:1.;
    }
    if(n==c.dim)continue;
    if(n==0){consider(best,c,q,base,true,c.dim,0,0.,o);continue;}
    bool zero=true;
    for(unsigned i=0;i<pow3(n);++i) {
      Point p=base;unsigned j=i;
      for(unsigned a=0;a<n;++a){p[free[a]]=int(j%3)-1;j/=3;}
      if(c.eval(p).g!=0.){zero=false;break;}
    }
    if(zero) {
      // Whole stratum is interface: minimize distance without equality constraint.
      // Multiple starts also cover curved isoparametric edges/faces.
      for(unsigned i=0;i<pow3(n);++i){Point p=base;unsigned j=i;
        for(unsigned a=0;a<n;++a){p[free[a]]=int(j%3)-1;j/=3;}
        polish(c,q,p,free,n,false,best,o);
      }
      continue;
    }
    if(n==1) {
      Point p=base;const unsigned a=free[0];
      p[a]=-1.;const double l=c.eval(p).g;p[a]=0.;const double m=c.eval(p).g;p[a]=1.;const double r=c.eval(p).g;
      for(double t:Cell::roots(l,m,r)){p[a]=t;consider(best,c,q,p,true,c.dim-1,0,0.,o);}
      continue;
    }
    // HEX27 faces: use only verified fiber roots on this face as starts.
    std::vector<std::pair<double,Point>> candidates;
    for(const Point& seed:c.seeds) {
      Point p=seed;bool match=true;
      for(unsigned d=0;d<c.dim;++d) {
        bool movable=false;for(unsigned a=0;a<n;++a)movable|=free[a]==d;
        if(!movable){if(std::abs(p[d]-base[d])>1.e-12)match=false;p[d]=base[d];}
      }
      if(match&&std::abs(c.eval(p).g)<=o.tolerance)candidates.push_back({norm(sub(c.eval(p).x,q),c.dim),p});
    }
    std::sort(candidates.begin(),candidates.end(),[](const std::pair<double,Point>& a,const std::pair<double,Point>& b){return a.first<b.first;});
    for(unsigned i=0;i<std::min<unsigned>(o.startsPerFace,candidates.size());++i)
      polish(c,q,candidates[i].second,free,n,true,best,o);
    if(candidates.empty())polish(c,q,base,free,n,true,best,o);
  }
  return best;
}

// Strict improvement; the sign is supplied separately by the original Psi.
// Never create a zero DOF from a nonzero original value.
inline bool AcceptDistance(double candidate,double backup,double original) {
  return std::isfinite(candidate) && candidate>=0. && candidate<backup &&
         (candidate>0. || original==0.);
}
} // namespace closest_point_reinit
