#pragma once

// Geometry/support diagnostics only.  No FEMuS, PETSc, global dense matrices,
// or component-size limits are used by this header.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace unsupported_phase_cleanup {

typedef std::uint64_t Id;
static const std::size_t npos = std::numeric_limits<std::size_t>::max();

struct Options {
  double thetaRoot = 1.e-3;
  unsigned maxGPDistance = 4u;
  // Squared, normalized lower bound for the critical pressure-mean coupling.
  double meanMin = 1.e-8;
  double relativeTolerance = 1.e-10;
  // Zero means the adapter chooses the physical-volume allowance.  A failed
  // support test is NEVER converted to a retention by this allowance.
  double maxComponentVolume = 0.;
};

struct PressureMomentQuality {
  bool valid = false;
  unsigned n = 0;
  double volume = 0.;
  std::array<double, 2> phaseVolume = {{0., 0.}};
  std::array<double, 2> alpha = {{0., 0.}};
  std::array<double, 2> theta = {{0., 0.}};
  std::string reason;
};

// The arrays are ordinary fixed-size element moments (n <= 8), never a dense
// cluster matrix.  Entries use row-major order.  All three matrices must use
// the same coarse pressure basis, geometry and integration measure.
PressureMomentQuality EvaluatePressureMoments(
    const std::vector<double>& full,
    const std::array<std::vector<double>, 2>& phase,
    unsigned n, double relativeTolerance = 1.e-10);

struct CellSummary {
  Id id = 0;
  unsigned nativeLevel = 0;
  double categoricalC = 0.5;
  double volume = 0.;
  std::array<double, 2> phaseVolume = {{0., 0.}};
  std::array<double, 2> theta = {{0., 0.}};
  std::array<double, 2> pressureReferenceMass = {{0., 0.}};
  std::array<bool, 2> present = {{false, false}};
  // Geometry IDs in the independent Q1 space; phases are grouped separately.
  std::vector<Id> pressureIndependentDofs;
  // Coarse face-neighbor cell IDs.  Analyze applies the actual GP eligibility:
  // both native levels equal flowLevel, both phases present, at least one cut.
  std::vector<Id> neighbors;
};

enum RejectionReason {
  NoQuantitativeRoot = 1u,
  GPDistanceExceeded = 2u,
  MeanCouplingUnavailable = 4u,
  MeanCouplingTooWeak = 8u,
  RemovalVolumeExceeded = 16u
};

struct PhaseComponent {
  unsigned phase = 0;
  Id id = 0;
  std::vector<std::size_t> cellIndices;
  std::vector<std::size_t> meanGroups;
  bool hasPureRoot = false;
  bool hasQuantitativeRoot = false;
  bool geometricPass = false;
  double volume = 0.;
  double bestTheta = 0.;
  std::size_t maximumGPDistance = npos;
  unsigned reasons = 0;
};

struct MeanGroup {
  unsigned phase = 0;
  Id id = 0;
  std::vector<std::size_t> cellIndices;
  bool hasPureBulk = false;
  double referenceMass = 0.;
};

struct Analysis {
  std::vector<CellSummary> cells;
  std::vector<PhaseComponent> components;
  std::vector<MeanGroup> meanGroups;
  std::array<std::vector<std::size_t>, 2> componentOfCell;
  std::array<std::vector<std::size_t>, 2> meanGroupOfCell;
};

Analysis Analyze(const std::vector<CellSummary>& cells, unsigned flowLevel,
                 const Options& options);

struct MeanLoad {
  std::size_t group = npos;
  // Actual constrained pressure-to-velocity load C*q.  Dirichlet velocity
  // entries have been eliminated and hanging entries condensed by the adapter.
  std::map<Id, double> values;
};

struct MeanResult {
  std::vector<bool> resolved;
  std::vector<double> diagonal;
  std::vector<double> offDiagonalSum;
  std::vector<double> lowerBound;
};

// Dupper must be a positive diagonal MAJORIZER of the selected positive
// velocity energy, not merely its diagonal.  The adapter may construct it as
// a sum of absolute element row sums after constraints.  Gershgorin bounds
// include overlapping mean loads and are intentionally conservative.
MeanResult EvaluateMeanCoupling(const Analysis& analysis,
    const std::vector<MeanLoad>& loads,
    const std::map<Id, double>& Dupper, const Options& options);

struct Removal {
  unsigned phase = 0; // 0: Psi > 0 / P1; 1: Psi < 0 / P2.
  Id component = 0;
  std::vector<Id> cells;
  double volume = 0.;
  unsigned reasons = 0;
  bool overVolumeLimit = false;
};

struct Decision {
  std::vector<Removal> removals;
  std::vector<std::size_t> retainedComponents;
  std::array<double, 2> proposedRemovalVolume = {{0., 0.}};
};

Decision Decide(const Analysis& analysis, const MeanResult& means,
                const Options& options);

namespace detail {

inline bool Finite(double x) { return std::isfinite(x); }
inline bool IsCut(double c) { return std::abs(c - 0.5) < 0.1; }
inline bool IsPure(const CellSummary& c, unsigned phase) {
  return phase == 0 ? c.categoricalC > 0.9 : c.categoricalC < 0.1;
}
inline void ValidateOptions(const Options& o) {
  if (!Finite(o.thetaRoot) || o.thetaRoot <= 0. || o.thetaRoot > 1. ||
      !Finite(o.meanMin) || o.meanMin <= 0. ||
      !Finite(o.relativeTolerance) || o.relativeTolerance <= 0. ||
      o.relativeTolerance >= 1.e-2 || !Finite(o.maxComponentVolume) ||
      o.maxComponentVolume < 0.)
    throw std::invalid_argument("Invalid unsupported-phase cleanup options");
}

class UnionFind {
 public:
  explicit UnionFind(std::size_t n) : parent_(n), rank_(n, 0) {
    for (std::size_t i = 0; i < n; ++i) parent_[i] = i;
  }
  std::size_t Find(std::size_t i) {
    while (parent_[i] != i) {
      parent_[i] = parent_[parent_[i]];
      i = parent_[i];
    }
    return i;
  }
  void Join(std::size_t a, std::size_t b) {
    a = Find(a); b = Find(b);
    if (a == b) return;
    if (rank_[a] < rank_[b]) std::swap(a, b);
    parent_[b] = a;
    if (rank_[a] == rank_[b]) ++rank_[a];
  }
 private:
  std::vector<std::size_t> parent_;
  std::vector<unsigned> rank_;
};

inline long double MinEigenvalue(std::vector<long double> a, unsigned n) {
  if (n == 1) return a[0];
  for (unsigned sweep = 0; sweep < 100u; ++sweep) {
    long double scale = 0., off = 0.;
    for (unsigned i = 0; i < n; ++i) {
      scale = std::max(scale, std::abs(a[i*n+i]));
      for (unsigned j = i+1; j < n; ++j)
        off = std::max(off, std::abs(a[i*n+j]));
    }
    if (off <= 64.L*std::numeric_limits<long double>::epsilon()*
                   std::max(scale, std::numeric_limits<long double>::min())) {
      long double answer = a[0];
      for (unsigned i = 1; i < n; ++i) answer = std::min(answer, a[i*n+i]);
      return answer;
    }
    for (unsigned p = 0; p < n; ++p) for (unsigned q = p+1; q < n; ++q) {
      const long double apq = a[p*n+q];
      if (apq == 0.) continue;
      const long double tau = (a[q*n+q]-a[p*n+p])/(2.L*apq);
      const long double t = (tau >= 0. ? 1.L : -1.L)/
                           (std::abs(tau)+std::hypot(1.L, tau));
      const long double c = 1.L/std::sqrt(1.L+t*t), s = t*c;
      const long double app = a[p*n+p], aqq = a[q*n+q];
      a[p*n+p] = app-t*apq; a[q*n+q] = aqq+t*apq;
      a[p*n+q] = a[q*n+p] = 0.;
      for (unsigned k = 0; k < n; ++k) if (k != p && k != q) {
        const long double akp = a[k*n+p], akq = a[k*n+q];
        a[k*n+p] = a[p*n+k] = c*akp-s*akq;
        a[k*n+q] = a[q*n+k] = s*akp+c*akq;
      }
    }
  }
  throw std::runtime_error("Local pressure moment eigensolver did not converge");
}

} // namespace detail

inline PressureMomentQuality EvaluatePressureMoments(
    const std::vector<double>& full,
    const std::array<std::vector<double>, 2>& phase,
    unsigned n, double tolerance) {
  PressureMomentQuality r; r.n = n;
  if (n == 0 || n > 8 || full.size() != n*n ||
      phase[0].size() != n*n || phase[1].size() != n*n ||
      !detail::Finite(tolerance) || tolerance <= 0. || tolerance >= 1.e-2) {
    r.reason = "Invalid local pressure moment dimensions/tolerance"; return r;
  }
  long double scale = 0., volume = 0., phaseVolume[2] = {0.,0.};
  for (unsigned ij = 0; ij < n*n; ++ij) {
    if (!detail::Finite(full[ij]) || !detail::Finite(phase[0][ij]) ||
        !detail::Finite(phase[1][ij])) {
      r.reason = "Nonfinite pressure moment"; return r;
    }
    scale = std::max(scale, std::abs(static_cast<long double>(full[ij])));
    volume += full[ij];
    for (unsigned p = 0; p < 2; ++p) phaseVolume[p] += phase[p][ij];
  }
  if (!(scale > 0.) || !(volume > 0.) || !std::isfinite(volume)) {
    r.reason = "Nonpositive full-cell pressure measure"; return r;
  }
  const long double tol = tolerance;
  for (unsigned i = 0; i < n; ++i) for (unsigned j = 0; j < n; ++j) {
    const unsigned ij = i*n+j, ji = j*n+i;
    if (std::abs(static_cast<long double>(full[ij])-full[ji]) > tol*scale ||
        std::abs(static_cast<long double>(phase[0][ij])-phase[0][ji]) > tol*scale ||
        std::abs(static_cast<long double>(phase[1][ij])-phase[1][ji]) > tol*scale) {
      r.reason = "Nonsymmetric pressure moments"; return r;
    }
    if (std::abs(static_cast<long double>(phase[0][ij])+phase[1][ij]-full[ij]) >
        tol*scale) {
      r.reason = "Phase pressure moments do not complement the full cell"; return r;
    }
  }
  std::vector<long double> L(n*n, 0.);
  for (unsigned i = 0; i < n; ++i) for (unsigned j = 0; j <= i; ++j) {
    long double x = (static_cast<long double>(full[i*n+j])+full[j*n+i])/(2.L*scale);
    for (unsigned k = 0; k < j; ++k) x -= L[i*n+k]*L[j*n+k];
    if (i == j) {
      if (!(x > 128.L*std::numeric_limits<long double>::epsilon())) {
        r.reason = "Full-cell pressure moment matrix is not reliably positive definite"; return r;
      }
      L[i*n+j] = std::sqrt(x);
    } else L[i*n+j] = x/L[j*n+j];
  }
  std::vector<long double> Linv(n*n, 0.);
  for (unsigned col = 0; col < n; ++col) for (unsigned row = 0; row < n; ++row) {
    long double x = row == col ? 1.L : 0.L;
    for (unsigned k = 0; k < row; ++k) x -= L[row*n+k]*Linv[k*n+col];
    Linv[row*n+col] = x/L[row*n+row];
  }
  r.volume = static_cast<double>(volume);
  if (!detail::Finite(r.volume) || !(r.volume > 0.)) {
    r.reason = "Full-cell pressure measure exceeds the representable range"; return r;
  }
  for (unsigned p = 0; p < 2; ++p) {
    std::vector<long double> a(n*n, 0.);
    for (unsigned i = 0; i < n; ++i) for (unsigned j = 0; j < n; ++j)
      for (unsigned k = 0; k < n; ++k) for (unsigned l = 0; l < n; ++l)
        a[i*n+j] += Linv[i*n+k]*
          ((static_cast<long double>(phase[p][k*n+l])+phase[p][l*n+k])/(2.L*scale))*
          Linv[j*n+l];
    const long double minimum = detail::MinEigenvalue(a, n);
    // The complementary phase also undergoes this PSD check.  Together they
    // certify 0 <= M_phase <= M_full to the specified quadrature tolerance.
    if (!std::isfinite(minimum) || minimum < -tol || minimum > 1.L+tol ||
        phaseVolume[p] < -tol*volume || phaseVolume[p] > (1.L+tol)*volume) {
      r.reason = "Phase pressure moment is indefinite or exceeds the full cell"; return r;
    }
    r.phaseVolume[p] = static_cast<double>(std::max(0.L, std::min(volume, phaseVolume[p])));
    r.alpha[p] = r.phaseVolume[p]/r.volume;
    // Subtract the accepted numerical uncertainty, so a marginal integral
    // cannot acquire a positive support certificate by rounding/clipping.
    r.theta[p] = static_cast<double>(std::max(0.L, std::min(1.L, minimum)-tol));
  }
  r.valid = true; return r;
}

inline Analysis Analyze(const std::vector<CellSummary>& input, unsigned flowLevel,
                        const Options& options) {
  detail::ValidateOptions(options);
  Analysis a; a.cells = input;
  const std::size_t n = input.size();
  std::map<Id, std::size_t> index;
  for (std::size_t k = 0; k < n; ++k) {
    const CellSummary& c = input[k];
    if (!index.insert(std::make_pair(c.id, k)).second)
      throw std::invalid_argument("Duplicate coarse cell in cleanup graph");
    if (!detail::Finite(c.volume) || c.volume <= 0. ||
        !detail::Finite(c.categoricalC) ||
        (std::abs(c.categoricalC) > options.relativeTolerance &&
         std::abs(c.categoricalC-0.5) > options.relativeTolerance &&
         std::abs(c.categoricalC-1.) > options.relativeTolerance))
      throw std::invalid_argument("Invalid coarse cleanup cell measure/classification");
    if (detail::IsCut(c.categoricalC) && c.nativeLevel != flowLevel)
      throw std::invalid_argument("Cut cell outside the native flow level has no implemented pressure GP support path");
    if (std::abs(c.phaseVolume[0]+c.phaseVolume[1]-c.volume) >
        options.relativeTolerance*c.volume)
      throw std::invalid_argument("Coarse phase volumes do not sum to cell volume");
    for (unsigned p = 0; p < 2; ++p) {
      if (!detail::Finite(c.phaseVolume[p]) || c.phaseVolume[p] < 0. ||
          c.phaseVolume[p] > c.volume*(1.+options.relativeTolerance) ||
          !detail::Finite(c.theta[p]) || c.theta[p] < 0. || c.theta[p] > 1. ||
          !detail::Finite(c.pressureReferenceMass[p]) || c.pressureReferenceMass[p] < 0.)
        throw std::invalid_argument("Invalid coarse phase support data");
      if (c.present[p] && (c.pressureIndependentDofs.empty() ||
                          c.pressureReferenceMass[p] <= 0.))
        throw std::invalid_argument("Active phase has no independent pressure support");
    }
  }
  for (unsigned p = 0; p < 2; ++p) {
    a.componentOfCell[p].assign(n, npos); a.meanGroupOfCell[p].assign(n, npos);
    detail::UnionFind face(n), mean(n);
    std::vector<std::vector<std::size_t> > adjacency(n);
    std::map<Id, std::size_t> firstDofCell;
    for (std::size_t k = 0; k < n; ++k) {
      if (!input[k].present[p]) continue;
      for (std::size_t j = 0; j < input[k].pressureIndependentDofs.size(); ++j) {
        const Id d = input[k].pressureIndependentDofs[j];
        const std::pair<std::map<Id,std::size_t>::iterator,bool> pos =
          firstDofCell.insert(std::make_pair(d,k));
        if (!pos.second) mean.Join(k, pos.first->second);
      }
      for (std::size_t j = 0; j < input[k].neighbors.size(); ++j) {
        const std::map<Id,std::size_t>::const_iterator it = index.find(input[k].neighbors[j]);
        if (it == index.end()) throw std::invalid_argument("Unknown coarse GP face neighbor");
        const std::size_t l = it->second;
        if (l == k || !input[l].present[p] || input[k].nativeLevel != flowLevel ||
            input[l].nativeLevel != flowLevel ||
            (!detail::IsCut(input[k].categoricalC) && !detail::IsCut(input[l].categoricalC))) continue;
        face.Join(k,l); adjacency[k].push_back(l); adjacency[l].push_back(k);
      }
    }
    std::map<std::size_t, std::vector<std::size_t> > faces, means;
    for (std::size_t k = 0; k < n; ++k) if (input[k].present[p]) {
      faces[face.Find(k)].push_back(k); means[mean.Find(k)].push_back(k);
    }
    for (std::map<std::size_t,std::vector<std::size_t> >::const_iterator it = means.begin();
         it != means.end(); ++it) {
      MeanGroup g; g.phase = p; g.id = std::numeric_limits<Id>::max(); g.cellIndices = it->second;
      const std::size_t group = a.meanGroups.size();
      long double referenceMass = 0.;
      for (std::size_t j = 0; j < g.cellIndices.size(); ++j) {
        const std::size_t k = g.cellIndices[j];
        g.id = std::min(g.id, input[k].id);
        g.hasPureBulk = g.hasPureBulk || detail::IsPure(input[k], p);
        referenceMass += static_cast<long double>(input[k].pressureReferenceMass[p]);
        a.meanGroupOfCell[p][k] = group;
      }
      g.referenceMass = static_cast<double>(referenceMass);
      if (!std::isfinite(referenceMass) || !detail::Finite(g.referenceMass) || g.referenceMass <= 0.)
        throw std::invalid_argument("Invalid pressure mean reference mass");
      a.meanGroups.push_back(g);
    }
    // Components are disjoint; one distance array serves every BFS in this
    // phase.  Allocating/resetting an N-cell array per island would be quadratic.
    std::vector<std::size_t> distance(n, npos);
    for (std::map<std::size_t,std::vector<std::size_t> >::const_iterator it = faces.begin();
         it != faces.end(); ++it) {
      PhaseComponent c; c.phase = p; c.id = std::numeric_limits<Id>::max(); c.cellIndices = it->second;
      long double componentVolume = 0.;
      std::queue<std::size_t> queue;
      std::set<std::size_t> meanSet;
      for (std::size_t j = 0; j < c.cellIndices.size(); ++j) {
        const std::size_t k = c.cellIndices[j];
        c.id = std::min(c.id, input[k].id);
        componentVolume += static_cast<long double>(input[k].phaseVolume[p]);
        c.bestTheta = std::max(c.bestTheta, input[k].theta[p]);
        // Pure older AMR leaves remain supported even though no GP is
        // assembled on them.  Existing pure-root components are not pruned.
        c.hasPureRoot = c.hasPureRoot || detail::IsPure(input[k], p);
        if (detail::IsPure(input[k], p) || input[k].theta[p] >= options.thetaRoot) {
          distance[k] = 0; queue.push(k); c.hasQuantitativeRoot = true;
        }
        meanSet.insert(a.meanGroupOfCell[p][k]);
      }
      c.volume = static_cast<double>(componentVolume);
      if (!std::isfinite(componentVolume) || !detail::Finite(c.volume) || c.volume < 0.)
        throw std::overflow_error("Unsupported phase component volume exceeds the representable range");
      while (!queue.empty()) {
        const std::size_t k = queue.front(); queue.pop();
        for (std::size_t j = 0; j < adjacency[k].size(); ++j) {
          const std::size_t l = adjacency[k][j];
          if (distance[l] == npos) { distance[l] = distance[k]+1; queue.push(l); }
        }
      }
      c.maximumGPDistance = 0;
      for (std::size_t j = 0; j < c.cellIndices.size(); ++j)
        c.maximumGPDistance = std::max(c.maximumGPDistance, distance[c.cellIndices[j]]);
      if (!c.hasPureRoot) {
        if (!c.hasQuantitativeRoot) c.reasons |= NoQuantitativeRoot;
        else if (c.maximumGPDistance > options.maxGPDistance) c.reasons |= GPDistanceExceeded;
      }
      c.geometricPass = c.reasons == 0;
      c.meanGroups.assign(meanSet.begin(), meanSet.end());
      const std::size_t component = a.components.size();
      for (std::size_t j = 0; j < c.cellIndices.size(); ++j)
        a.componentOfCell[p][c.cellIndices[j]] = component;
      a.components.push_back(c);
    }
  }
  return a;
}

inline MeanResult EvaluateMeanCoupling(const Analysis& a,
    const std::vector<MeanLoad>& loads, const std::map<Id,double>& Dupper,
    const Options& options) {
  detail::ValidateOptions(options);
  const std::size_t n = a.meanGroups.size();
  MeanResult r; r.resolved.assign(n,false); r.diagonal.assign(n,0.);
  r.offDiagonalSum.assign(n,0.); r.lowerBound.assign(n,0.);
  std::map<Id,std::map<std::size_t,long double> > rows;
  for (std::size_t k = 0; k < n; ++k) if (a.meanGroups[k].hasPureBulk) {
    r.resolved[k] = true; r.lowerBound[k] = std::numeric_limits<double>::infinity();
  }
  for (std::size_t l = 0; l < loads.size(); ++l) {
    const std::size_t k = loads[l].group;
    if (k >= n) throw std::invalid_argument("Unknown pressure mean group");
    if (a.meanGroups[k].hasPureBulk) continue;
    r.resolved[k] = true;
    const long double mass = a.meanGroups[k].referenceMass;
    if (!(mass > 0.) || !std::isfinite(mass))
      throw std::invalid_argument("Invalid pressure mean normalization");
    for (std::map<Id,double>::const_iterator it = loads[l].values.begin(); it != loads[l].values.end(); ++it) {
      if (!detail::Finite(it->second)) throw std::invalid_argument("Nonfinite pressure mean load");
      if (it->second == 0.) continue;
      const std::map<Id,double>::const_iterator d = Dupper.find(it->first);
      if (d == Dupper.end() || !detail::Finite(d->second) || d->second <= 0.)
        throw std::invalid_argument("Missing positive velocity energy majorizer");
      rows[it->first][k] += static_cast<long double>(it->second)/
                          std::sqrt(static_cast<long double>(d->second))/std::sqrt(mass);
    }
  }
  std::map<std::pair<std::size_t,std::size_t>,long double> gram;
  for (std::map<Id,std::map<std::size_t,long double> >::const_iterator row = rows.begin();
       row != rows.end(); ++row)
    for (std::map<std::size_t,long double>::const_iterator i = row->second.begin(); i != row->second.end(); ++i)
      for (std::map<std::size_t,long double>::const_iterator j = i; j != row->second.end(); ++j)
        gram[std::make_pair(i->first,j->first)] += i->second*j->second;
  std::vector<long double> diagonal(n,0.), off(n,0.);
  for (std::map<std::pair<std::size_t,std::size_t>,long double>::const_iterator it = gram.begin();
       it != gram.end(); ++it) {
    const std::size_t i = it->first.first, j = it->first.second;
    if (!std::isfinite(it->second)) throw std::overflow_error("Pressure mean Gram overflow");
    if (i == j) diagonal[i] += it->second;
    else { off[i] += std::abs(it->second); off[j] += std::abs(it->second); }
  }
  for (std::size_t k = 0; k < n; ++k) if (!a.meanGroups[k].hasPureBulk) {
    r.diagonal[k] = static_cast<double>(diagonal[k]);
    r.offDiagonalSum[k] = static_cast<double>(off[k]);
    const long double padding = options.relativeTolerance*(diagonal[k]+off[k]);
    r.lowerBound[k] = static_cast<double>(diagonal[k]-off[k]-padding);
    if (!detail::Finite(r.diagonal[k]) || !detail::Finite(r.offDiagonalSum[k]) ||
        !detail::Finite(r.lowerBound[k])) throw std::overflow_error("Pressure mean diagnostic overflow");
  }
  return r;
}

inline Decision Decide(const Analysis& a, const MeanResult& means, const Options& options) {
  detail::ValidateOptions(options);
  if (means.resolved.size() != a.meanGroups.size() || means.lowerBound.size() != a.meanGroups.size())
    throw std::invalid_argument("Incomplete pressure mean diagnostic");
  Decision d;
  std::array<long double, 2> proposedVolume = {{0., 0.}};
  for (std::size_t k = 0; k < a.components.size(); ++k) {
    const PhaseComponent& c = a.components[k];
    unsigned reasons = c.reasons;
    for (std::size_t j = 0; j < c.meanGroups.size(); ++j) {
      const std::size_t m = c.meanGroups[j];
      if (a.meanGroups[m].hasPureBulk) continue;
      if (!means.resolved[m]) reasons |= MeanCouplingUnavailable;
      else if (!detail::Finite(means.lowerBound[m]) || means.lowerBound[m] < options.meanMin)
        reasons |= MeanCouplingTooWeak;
    }
    if (!reasons) { d.retainedComponents.push_back(k); continue; }
    Removal removal; removal.phase = c.phase; removal.component = c.id;
    removal.volume = c.volume; removal.reasons = reasons;
    removal.overVolumeLimit = options.maxComponentVolume > 0. && c.volume > options.maxComponentVolume;
    if (removal.overVolumeLimit) removal.reasons |= RemovalVolumeExceeded;
    for (std::size_t j = 0; j < c.cellIndices.size(); ++j)
      removal.cells.push_back(a.cells[c.cellIndices[j]].id);
    std::sort(removal.cells.begin(), removal.cells.end());
    proposedVolume[c.phase] += static_cast<long double>(c.volume);
    d.removals.push_back(removal);
  }
  for (unsigned p = 0; p < 2; ++p) {
    d.proposedRemovalVolume[p] = static_cast<double>(proposedVolume[p]);
    if (!std::isfinite(proposedVolume[p]) || !detail::Finite(d.proposedRemovalVolume[p]))
      throw std::overflow_error("Total proposed phase removal exceeds the representable range");
  }
  return d;
}

inline std::string RejectionReasons(unsigned reasons) {
  std::string s;
  const auto add = [&s](const char* word) { if (!s.empty()) s += ","; s += word; };
  if (reasons & NoQuantitativeRoot) add("no-pressure-moment-root");
  if (reasons & GPDistanceExceeded) add("gp-distance");
  if (reasons & MeanCouplingUnavailable) add("mean-unavailable");
  if (reasons & MeanCouplingTooWeak) add("mean-coupling");
  if (reasons & RemovalVolumeExceeded) add("volume-allowance");
  return s;
}

} // namespace unsupported_phase_cleanup
