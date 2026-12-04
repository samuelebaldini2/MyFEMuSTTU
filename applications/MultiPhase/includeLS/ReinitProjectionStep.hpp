#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace reinit_projection {
using Point = std::array<double,3>;

inline double WallTolerance(double lo,double hi) {
  return 128.*std::numeric_limits<double>::epsilon()*std::max({std::abs(lo),std::abs(hi),hi-lo});
}

inline bool Inside(const Point& x,unsigned dim,const std::vector<double>& lo,const std::vector<double>& hi) {
  for(unsigned d=0;d<dim;++d) {
    if(!std::isfinite(x[d])) return false;
    if(!lo.empty() && (x[d]<lo[d]-WallTolerance(lo[d],hi[d]) || x[d]>hi[d]+WallTolerance(lo[d],hi[d]))) return false;
  }
  return true;
}

inline bool Different(const Point& a,const Point& b,unsigned dim) {
  for(unsigned d=0;d<dim;++d) if(a[d]!=b[d]) return true;
  return false;
}

// Use the old absolute tolerance as a ceiling, not a license to accept a
// residual comparable to the local level-set amplitude.
inline double ResidualTolerance(double scale,double absoluteTolerance) {
  return std::min(absoluteTolerance,1.e-10*scale);
}

// One safeguarded normal Newton trial. At a box wall only outward components
// are removed; inward motion remains admissible. A trial is NOT convergence.
inline bool MakeTrial(const Point& current,Point gradient,double value,double scale,double h,unsigned dim,const std::vector<double>& lo,const std::vector<double>& hi,Point& trial) {
  trial=current;
  if(!Inside(current,dim,lo,hi) || !std::isfinite(value) || !std::isfinite(scale) || scale<=0. || !std::isfinite(h) || h<=0. || value==0.) return false;
  Point base=current;
  const double sign=value>0.?1.:-1.;
  for(unsigned d=0;d<dim;++d) {
    if(!std::isfinite(gradient[d])) return false;
    if(lo.empty()) continue;
    const double tol=WallTolerance(lo[d],hi[d]);
    if(std::abs(base[d]-lo[d])<=tol) { base[d]=lo[d]; if(sign*gradient[d]>0.) gradient[d]=0.; }
    else if(std::abs(base[d]-hi[d])<=tol) { base[d]=hi[d]; if(sign*gradient[d]<0.) gradient[d]=0.; }
  }
  double norm=0.;
  for(unsigned d=0;d<dim;++d) norm=std::hypot(norm,gradient[d]);
  if(!std::isfinite(norm) || norm<=0. || static_cast<long double>(norm)*h<=64.L*std::numeric_limits<double>::epsilon()*scale) return false;
  Point direction={{0.,0.,0.}};
  long double length=std::min(static_cast<long double>(std::abs(value))/norm,0.5L*h);
  for(unsigned d=0;d<dim;++d) {
    direction[d]=-sign*(gradient[d]/norm);
    if(!lo.empty()) {
      if(direction[d]>0.) length=std::min(length,(static_cast<long double>(hi[d])-base[d])/direction[d]);
      else if(direction[d]<0.) length=std::min(length,(static_cast<long double>(lo[d])-base[d])/direction[d]);
    }
  }
  if(!(length>0.) || !std::isfinite(length)) return false;
  for(unsigned d=0;d<dim;++d) {
    trial[d]=static_cast<double>(static_cast<long double>(base[d])+length*direction[d]);
    if(!lo.empty()) trial[d]=std::max(lo[d],std::min(hi[d],trial[d]));
  }
  if(!Inside(trial,dim,lo,hi) || !Different(current,trial,dim)) { trial=current; return false; }
  return true;
}

inline Point Backtrack(const Point& base,const Point& full,double fraction,unsigned dim) {
  Point p=base;
  for(unsigned d=0;d<dim;++d) p[d]=static_cast<double>((1.L-fraction)*base[d]+static_cast<long double>(fraction)*full[d]);
  return p;
}

} // namespace reinit_projection
