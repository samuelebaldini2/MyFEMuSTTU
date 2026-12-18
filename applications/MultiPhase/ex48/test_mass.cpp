#include "ColorTransport.hpp"
#include "Reconstruction.hpp"
#include "WeightedArea.hpp"
#include <iostream>

using namespace ex48;

static void check(bool valid, const char* message) {
  if (!valid) throw std::runtime_error(message);
}

template<class Function>
static Field sample(Grid g, Function f) {
  Field field(g.nodes());
  for (unsigned j = 0; j <= 2*g.ny; ++j)
    for (unsigned i = 0; i <= 2*g.nx; ++i)
      field[g.node(i,j)] = f(i*g.hx/2., j*g.hy/2.);
  return field;
}

static double bubble(double x, double y) {
  return .0625 - (x-.5)*(x-.5) - (y-.5)*(y-.5);
}

static void testCuts() {
  const Grid g{1,1,1.};
  const auto ids = g.element(0);
  const auto circle = integrate(sample(g, bubble), ids, Moments::Nodal);
  const double pi = std::acos(-1.);
  check(std::abs(circle.fraction - pi/16.) < 1.e-11, "Interior circle area");
  check(std::abs(std::accumulate(circle.jacobian.begin(), circle.jacobian.end(), 0.) + pi)
        < 1.e-9, "Coarea normalization");
  const auto scalar = integrateArea(g, sample(g, bubble), true);
  check(std::abs(scalar.area - pi/16.) < 1.e-11, "H00 circle");
  check(std::abs(scalar.slope + pi) < 1.e-9, "Delta00 circle");
  // Same-sign samples can still hide two interior roots.
  const auto thin = sample(g, [](double x, double) { return .01 - (x-.25)*(x-.25); });
  check(std::abs(integrate(thin, ids, Moments::Volume).fraction-.2) < 1.e-11, "Interior strip");
  for (int axis = 0; axis < 2; ++axis) {
    auto field = sample(g, [=](double x, double y) {
      if (axis) std::swap(x,y);
      return .037*(.19 + .51*x*x + .04*x*x*y*y - y);
    });
    const auto cut = integrate(field, ids, Moments::Nodal);
    const auto scalarCut = integrate(field, ids, Moments::UniformShift);
    check(std::abs(cut.fraction - scalarCut.fraction) < 1.e-11, "H00 vs Q2");
    const double sum = std::accumulate(cut.jacobian.begin(), cut.jacobian.end(), 0.);
    check(std::abs(sum - scalarCut.shiftDerivative) < 1.e-9, "Delta00 vs Q2 nodal sum");
    for (unsigned i = 0; i < 9; ++i) {
      const double eps = 1.e-7;
      const double value = field[ids[i]];
      field[ids[i]] = value - eps;
      const double plus = integrate(field, ids, Moments::Volume).fraction;
      field[ids[i]] = value + eps;
      const double minus = integrate(field, ids, Moments::Volume).fraction;
      field[ids[i]] = value;
      check(std::abs(cut.jacobian[i] - (plus-minus)/(2*eps)) < 1.e-7, "Q2 Jacobian");
    }
  }
}

static void testReconstruction() {
  const Grid g{8,16,.125};
  auto exact = sample(g, bubble);
  const auto target = fractions(g, exact);
  const Reconstruction inverse(g);
  check(std::abs(area(g, target) - std::acos(-1.)/16.) < 1.e-11, "RB1 area");
  auto star = sample(g, [](double x, double y) { return bubble(x,y) + 2.e-5*x*y; });
  auto trial = star;
  correctArea(g, trial, area(g,target), Correction::Off);
  check(trial == star, "Disabled correction changed Psi");
  const auto global = correctArea(g, trial, area(g,target), Correction::Global);
  check(global.iterations == 0 && global.closureSteps > 0, "Global control ran local iterations");
  check(std::abs(area(g,fractions(g,trial))-area(g,target)) <= 1.e-12, "Global control area");
  for (unsigned i = 0; i < g.nodes(); ++i)
    check(trial[i] == star[i]-global.shift, "Nonuniform global shift");
  auto guarded = star;
  const auto accepted = inverse.correct(guarded, target, Correction::Guarded);
  check(accepted.localConverged && !accepted.rolledBack, "Converged update rolled back");
  const auto info = inverse.correct(star, target);
  check(guarded == star, "Guard changed converged Newton result");
  std::cout << "RB1 manufactured perturbation, max residual " << info.before.maximum
            << " -> " << info.after.maximum << ", iterations " << info.iterations << '\n';
  check(info.before.maximum > 1.e-5 && info.localConverged, "Local Newton solve");
  check(std::abs(area(g, fractions(g, star))-area(g,target)) < 1.e-12, "Corrected area");
  auto incompatible = target;
  incompatible[0] += .001;
  auto failed = sample(g, [](double x, double y) { return bubble(x,y) + 2.e-5*x*y; });
  auto reference = failed;
  correctArea(g, reference, area(g,incompatible), Correction::Global);
  const auto retry = inverse.correct(failed, incompatible, Correction::Guarded);
  check(retry.iterations && retry.rolledBack && !retry.localConverged, "Missing local rollback");
  check(failed == reference, "Rollback left a partial local correction");
  const auto fallback = inverse.correct(exact, incompatible);
  check(!fallback.localConverged && fallback.closureSteps > 0, "Incompatible target not reported");
  check(std::abs(area(g, fractions(g, exact))-area(g,incompatible)) < 1.e-12, "Area closure");
}

static void testFluxes(Grid g) {
  const ColorTransport transport(g);
  auto psi = sample(g,bubble);
  auto c = fractions(g,psi);
  const auto initial = c;
  const double mass = area(g,c);
  Field zero(g.nodes());
  transport.advance(c,zero,zero,psi,psi,.01);
  check(c == initial, "Stationary bubble");
  auto u = sample(g, [](double x, double y) { return x*(1.-x)*(1.-y); });
  auto v = sample(g, [](double x, double y) { return (2.*x-1.)*y*(2.-y); });
  Field full(g.cells(),1.);
  transport.advance(full,u,v,Field(g.nodes(),1.),Field(g.nodes(),1.),.01);
  for (double value : full) check(std::abs(value-1.) < 1.e-12, "Constant preservation");
  for (unsigned t = 0; t < 10; ++t) {
    const unsigned steps = transport.advance(c,u,v,psi,psi,t ? .005 : .5);
    if (!t) check(steps > 1, "CFL subcycling");
    for (double value : c) check(value >= -1.e-12 && value <= 1.+1.e-12, "Color bounds");
    check(std::abs(area(g,c) - mass) < 1.e-13, "Face cancellation");
  }
  check(measure(g, c, initial).maximum > 1.e-3, "Missing phase transport");
}

static void testSpaceTime() {
  const Grid one{1,1,1.};
  const auto trace = [&](auto f) {
    auto field = sample(one,f);
    Field values;
    for (auto k : one.element(0)) values.push_back(field[k]);
    return values;
  };
  const auto wedge = trace([](double s, double t) { return 1.6*(t-.5)-s; });
  check(std::abs(phaseFlux(wedge,1.,1.,1.)-.2) < 1.e-12, "Late face crossing");
  // For u(s) = 1 - 2s + 3s^2 the same triangle has all three moments.
  const double exact = .2*(1.-2*.8/3.+3*.8*.8/6.);
  check(std::abs(phaseFlux(wedge,1.,.75,2.)-exact) < 1.e-12, "Q2 face moments");
  const auto strip = trace([](double, double t) { return .01-(t-.25)*(t-.25); });
  check(std::abs(phaseFlux(strip,1.,1.,1.)-.2) < 1.e-12, "Hidden temporal crossing");

  const Grid g{64,64,1./64.,2./64.};
  const unsigned ratio = 4;
  const Grid coarse{16,16,g.hx*ratio,g.hy*ratio};
  const SpaceTimeFlux transport(g,ratio);
  // A full phase must remain full even when the input velocity has divergence.
  auto u = sample(g, [](double x, double y) { return x*(1.-x)*y*(2.-y); });
  auto v = sample(g, [](double x, double y) { return (x-.3)*y*(2.-y); });
  Field full(g.nodes(),1.), volumes(coarse.cells(),coarse.cellArea());
  transport.advance(volumes,full,full,u,v,.01);
  for (double volume : volumes)
    check(std::abs(volume-coarse.cellArea()) < 1.e-13,"Balanced face means");

  // Curl of a C1 piecewise Q2 streamfunction. Closed box with constant
  // vertical velocity on a neighborhood of the entire moving circle.
  const auto sx = [](double x) { return std::max(0.,std::abs(x-.5)-.25); };
  const auto sy = [](double y) { return std::max(0.,std::abs(y-1.)-.75); };
  u = sample(g,[&](double x,double y) {
    const double f = x-.5-std::copysign(8*sx(x)*sx(x),x-.5);
    return .15*f*std::copysign(32*sy(y),y-1.);
  });
  v = sample(g,[&](double x,double y) { return .15*(1.-16*sx(x))*(1.-16*sy(y)*sy(y)); });
  const auto disk = [&](double dy) {
    return sample(g,[=](double x,double y) {
      return .105*.105-(x-.5)*(x-.5)-(y-.8-dy)*(y-.8-dy);
    });
  };
  auto start = disk(0.);
  const double a = integrateArea(g,start).area;
  WeightedArea method(g,ratio,start,a);
  const double dt = .025;
  auto moved = advect(g,start,u,v,dt);
  auto b = method.afterAdvection(start,moved,u,v,dt,true);
  check(b.correction.before.l1 < 1.e-11 && b.temporalL1 < 1.e-11, "Translation flux");
  check(std::abs(b.transported-a) < 1.e-13, "Face cancellation");
  for (auto& x : u) x *= -1.;
  for (auto& y : v) y *= -1.;
  auto back = advect(g,moved,u,v,dt);
  b = method.afterAdvection(moved,back,u,v,dt,true);
  check(b.correction.after.l1 < 1.e-11, "Reverse translation");
  // Equal and opposite defects are invisible to scalar closure.
  auto displaced = disk(.0005);
  b = method.afterReinit(displaced,true);
  check(std::abs(b.correction.before.total-a) < 1.e-12 &&
        b.correction.after.l1 < b.scalar.l1 && b.maxLocalShift > 0., "Signed reinit correction");
  Field zero(g.nodes());
  auto still = displaced;
  b = method.afterAdvection(displaced,still,zero,zero,.01,true);
  check(b.correction.before.l1 < 1.e-12, "Reinit counted twice");
  for (auto& x : still) x -= 1.e-5;
  b = method.afterAdvection(displaced,still,zero,zero,.01,true);
  check(std::abs(b.correction.after.total-a) <= areaTolerance, "Weighted scalar closure");
}

// A smooth solenoidal velocity on the 1 x 2 box, followed by its
// negative. The exact return map is the identity even for a deformed disk.
static void testReversal() {
  const Grid g{64,64,1./64.,2./64.};
  auto u = sample(g, [](double x, double y) { return x*(1.-x)*(1.-y); });
  auto v = sample(g, [](double x, double y) { return .5*(2*x-1.)*y*(2.-y); });
  const auto start = sample(g,bubble);
  const auto original = fractions(g,start);
  const double a = area(g,original);
  for (auto mode : {Correction::Off, Correction::Global, Correction::Weighted}) {
    WeightedArea method(g,4,start,a);
    auto psi = start;
    for (unsigned n = 0; n < 40; ++n) {
      if (n == 20) {
        for (auto& x : u) x *= -1.;
        for (auto& y : v) y *= -1.;
      }
      auto next = advect(g,psi,u,v,.01);
      if (mode == Correction::Weighted) method.afterAdvection(psi,next,u,v,.01);
      else correctArea(g,next,a,mode);
      psi.swap(next);
    }
    const auto error = measure(g,fractions(g,psi),original);
    std::cout << "Reversal " << modeName(mode) << " area drift " << error.total-a
              << " integrated fraction difference " << error.l1 << '\n';
    check(error.l1 < 1.e-3, "Large reversal shape error");
    if (mode != Correction::Off)
      check(std::abs(error.total-a) <= areaTolerance, "Area error after reversal");
    for (auto& x : u) x *= -1.;
    for (auto& y : v) y *= -1.;
  }
}

int main() {
  testReversal();
  testSpaceTime();
  testCuts();
  testFluxes({8,16,.125});
  const Grid rectangle{16,16,1./16.,2./16.};
  testFluxes(rectangle);
  const auto target = fractions(rectangle,sample(rectangle,bubble));
  check(std::abs(area(rectangle,target)-std::acos(-1.)/16.) < 1.e-11, "Rectangular RB area");
  auto trial = sample(rectangle, [](double x, double y) { return bubble(x,y) - 1.e-6; });
  Reconstruction(rectangle).correct(trial,target);
  check(std::abs(area(rectangle,fractions(rectangle,trial))-area(rectangle,target)) < 1.e-12,
        "Rectangular correction");
  testReconstruction();
  std::cout << "ex48 mass tests passed\n";
}
