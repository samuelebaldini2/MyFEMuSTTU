#include "../includeLS/utils/TwoPhaseBoundarySignCore.hpp"
#include <cassert>
#include <iostream>
#include <random>

using namespace boundary_transport;

static Scalar Eval(const Row& v, Scalar x, Scalar y) {
  const auto a = QuadraticLagrange(x), b = QuadraticLagrange(y);
  const unsigned ix[9] = {0,1,1,0,2,1,2,0,2}, iy[9] = {0,0,1,1,0,2,1,2,2};
  Scalar result = 0;
  for(unsigned k = 0; k < 9; ++k) result += v[k]*a[ix[k]]*b[iy[k]];
  return result;
}

int main() {
  const auto rows = TraceControlRows(2);
  assert(rows.size() == 144 && TraceControlRows(1).size() == 12);
  // Each row maps the constant polynomial exactly to itself.
  for(const auto& r : rows) { Scalar s = 0; for(auto a : r) s += a; assert(std::abs(s-1.L) < 1.e-16L); }
  std::mt19937 gen(31); std::uniform_real_distribution<double> dist(-1.,1.);
  for(unsigned trial = 0; trial < 100; ++trial) {
    Row v = {}; for(auto& a : v) a = dist(gen);
    Scalar lo = 1.e10L, hi = -lo;
    for(const auto& r : rows) { Scalar b = 0; for(unsigned k = 0; k < 9; ++k) b += r[k]*v[k]; lo = std::min(lo,b); hi = std::max(hi,b); }
    for(unsigned i = 0; i <= 40; ++i) for(unsigned j = 0; j <= 40; ++j) { const Scalar u = Eval(v,Scalar(i)/40,Scalar(j)/40); assert(u >= lo-1.e-15L && u <= hi+1.e-15L); }
  }
  // Q2 with all negative nodes and all negative edges, but an interior positive island.
  // Concave one-dimensional overshoot in x times a bubble in y, plus negative background.
  Row v = {{-1.L,-1.L,-1.L,-1.L,-1.L,-1.L,-1.L,-3.L,-.01L}};
  assert(Eval(v,.7L,.5L) > 0);
  for(unsigned i = 0; i <= 100; ++i) { const Scalar t = Scalar(i)/100; assert(Eval(v,t,0) < 0 && Eval(v,t,1) < 0 && Eval(v,0,t) < 0 && Eval(v,1,t) < 0); }
  std::vector<Inequality> constraints;
  for(const auto& r : rows) {
    Inequality c; c.rhs = 1.e-8L; c.tolerance = 1.e-12L;
    for(unsigned k = 0; k < 9; ++k) { c.rhs += r[k]*v[k]; c.row[k] = -r[k]; }
    constraints.push_back(c);
  }
  Correction x; assert(ProjectInequalities(constraints,x));
  for(unsigned k = 0; k < 9; ++k) v[k] += x[k];
  for(unsigned i = 0; i <= 100; ++i) for(unsigned j = 0; j <= 100; ++j) assert(Eval(v,Scalar(i)/100,Scalar(j)/100) < 0);
  // Two constraints share a DOF; minimum-norm projection should give x=1, y=1.
  Inequality a,b; a.row[0] = 1; a.row[1] = 1; a.rhs = 2; a.tolerance = 1.e-12L;
  b.row[0] = 1; b.rhs = 1; b.tolerance = 1.e-12L;
  constraints = {a,b}; assert(ProjectInequalities(constraints,x)); assert(std::abs(x[0]-1) < 1.e-10L && std::abs(x[1]-1) < 1.e-10L);
  Inequality frozen; frozen.rhs = 1.; frozen.tolerance = 1.e-12L;
  constraints = {frozen}; assert(!ProjectInequalities(constraints,x));
  // Local contact: negative source cells under a wall, with a cut cell only
  // near one end. The remote face is protected even though the wall is mixed.
  const PhaseBox left = {{{0.,0.,0.}},{{1.,1.,1.}},-1};
  const PhaseBox middle = {{{1.,0.,0.}},{{2.,1.,1.}},0};
  const PhaseBox right = {{{2.,0.,0.}},{{3.,1.,1.}},1};
  const PhaseBoxTree tree({left,middle,right});
  const PhaseBox f = {{{.2,.2,1.}},{{.4,.4,1.}},0};
  const std::array<double,3> zero = {{0.,0.,0.}}, drift = {{.6,0.,0.}};
  assert(tree.Phase(ContactHalo(f,3,.2,zero)) == -1);
  assert(tree.Phase(ContactHalo(f,3,.2,drift)) == 0);
  const PhaseBox contact = {{{1.1,.2,1.}},{{1.3,.4,1.}},0};
  assert(tree.Phase(ContactHalo(contact,3,.2,zero)) == 0);
  const PhaseBox positive = {{{2.4,.2,1.}},{{2.6,.4,1.}},0};
  assert(tree.Phase(ContactHalo(positive,3,.2,zero)) == 1);
  const PhaseBox missing = {{{4.,0.,0.}},{{5.,1.,1.}},0};
  assert(tree.Phase(missing) == 0);
  assert(PhaseBoxTree({}).Phase(f) == 0);
  // Exercise the internal BVH nodes, comparing against direct overlap scans.
  std::vector<PhaseBox> many;
  for(unsigned i = 0; i < 100; ++i)
    many.push_back({{{double(i),0.,0.}},{{double(i+1),1.,1.}},i < 40 ? -1 : i < 60 ? 0 : 1});
  const PhaseBoxTree big(many);
  for(unsigned i = 0; i < 1000; ++i) {
    const double x0 = 50.*(dist(gen)+1.), x1 = x0+5.*(dist(gen)+1.);
    PhaseBox q = {{{x0,0.,0.}},{{x1,1.,1.}},0};
    int expected = 0; bool found = false;
    for(const auto& c : many) if(Intersects(c,q)) {
      if(!c.phase || (found && c.phase != expected)) { expected = 0; break; }
      expected = c.phase; found = true;
    }
    assert(big.Phase(q) == expected);
  }
  std::cout << "boundary sign core tests passed\n";
}
