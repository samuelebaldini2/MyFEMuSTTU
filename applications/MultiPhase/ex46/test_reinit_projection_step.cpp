#include "../includeLS/ReinitProjectionStep.hpp"
#include <cassert>
#include <iostream>
#include <random>
using namespace reinit_projection;
int main() {
  const std::vector<double> lo={0.,0.,0.}, hi={.1,.1,.1};
  Point x={{0.,.03,.05}}, g={{1.,1.,0.}}, y;
  assert(MakeTrial(x,g,.001,.01,.01,3,lo,hi,y));
  assert(y[0]==0. && y[1]<x[1]);
  assert(MakeTrial(x,{{-1.,0.,0.}},.001,.01,.01,3,lo,hi,y));
  assert(y[0]>0.);
  assert(!MakeTrial(x,{{1.,0.,0.}},.001,.01,.01,3,lo,hi,y));
  assert(!MakeTrial(x,{{0.,0.,0.}},.001,.01,.01,3,lo,hi,y));
  assert(!MakeTrial(x,{{1.e-30,0.,0.}},.001,.01,.01,3,lo,hi,y));
  x={{.0001,.03,.05}};
  assert(MakeTrial(x,{{1.,0.,0.}},.01,.01,.01,3,lo,hi,y));
  assert(y[0]==0.);
  x={{.05,.05,.05}};
  assert(MakeTrial(x,{{1.,1.,1.}},1.,1.,.01,3,lo,hi,y));
  double dist=0.; for(unsigned d=0;d<3;++d) dist=std::hypot(dist,x[d]-y[d]);
  assert(dist<=.005+1.e-16);
  const auto retry=Backtrack(x,y,.5,3);
  for(unsigned d=0;d<3;++d) assert(std::abs(retry[d]-.5*(x[d]+y[d]))<1.e-16);
  assert(ResidualTolerance(.01,1.e-6)==1.e-12);
  std::mt19937 gen(1234); std::uniform_real_distribution<double> u(0.,.1), v(-10.,10.);
  for(unsigned i=0;i<100000;++i) {
    x={{u(gen),u(gen),u(gen)}}; g={{v(gen),v(gen),v(gen)}};
    if(i%3==0)x[(i/3)%3]=0.;
    if(i%7==0)x[(i/7)%3]=.1;
    double value=v(gen);
    if(!MakeTrial(x,g,value,10.,.01,3,lo,hi,y)) continue;
    double norm=0., descent=0.;
    for(unsigned d=0;d<3;++d) { assert(y[d]>=lo[d]&&y[d]<=hi[d]); norm=std::hypot(norm,y[d]-x[d]); descent+=g[d]*(y[d]-x[d]); }
    assert(norm<=.005+1.e-15); assert(value*descent<=1.e-14);
  }
  std::cout<<"Safeguarded reinit step tests passed\n";
}
