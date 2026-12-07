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
struct Attempt { Status status=Status::InvalidSeed; Result result; };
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
  closest_point::polish(c,query,xi,free,c.dim,true,a.result,options);
  if(a.result.valid && a.result.stationary && a.result.fixed==0)
    a.status=Status::Converged;
  return a;
}

// Strict improvement; the sign is supplied separately by the original Psi.
// Never create a zero DOF from a nonzero original value.
inline bool AcceptDistance(double candidate,double backup,double original) {
  return std::isfinite(candidate) && candidate>=0. && candidate<backup &&
         (candidate>0. || original==0.);
}
} // namespace closest_point_reinit
