#include "ColorTransport.hpp"
#include "Reconstruction.hpp"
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

int main() {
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
