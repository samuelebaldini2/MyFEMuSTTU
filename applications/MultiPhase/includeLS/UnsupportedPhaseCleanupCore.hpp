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
  // Required lower bound for the normalized, restricted reference pressure
  // operator, including full-cell mean-free fluctuations and physical means.
  double minimumSupport = 1.e-8;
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
  NoStabilizationCertificate = 1u,
  FluctuationTooWeak = 2u,
  MeanCouplingUnavailable = 4u,
  MeanCouplingTooWeak = 8u,
  RemovalVolumeExceeded = 16u,
  CombinedSupportTooWeak = 32u
};

struct PhaseComponent {
  unsigned phase = 0;
  Id id = 0;
  std::vector<std::size_t> cellIndices;
  std::vector<std::size_t> meanGroups;
  bool hasPureRoot = false;
  double volume = 0.;
  unsigned reasons = 0;
};

// The diagnostic deliberately uses the enlarged RAW Q1 nodal space. Dropping
// hanging constraints enlarges the tested space, so acceptance also controls
// the constrained fields. Never replace raw vertices by a clique of masters.
struct StabilizedCell {
  Id cell = 0;
  unsigned phase = 0;
  std::vector<Id> rawPressureDofs;
  // Actual full-cell mean-free matrix, including gamma and its physical scale.
  std::vector<double> covariance;
};

struct PressureNode {
  unsigned phase = 0;
  Id rawDof = 0;
  double referenceWeight = 0.;
  // The adapter proves that this raw increment vanishes when the supported
  // exterior/fixed independent pressure increments are held at zero.
  bool anchored = false;
};

struct PressureCoupling {
  unsigned phase = 0;
  Id rawPressureDof = 0;
  Id velocityDof = 0;
  double value = 0.;
};

struct CertificateInput {
  std::vector<StabilizedCell> cells;
  // Repeated weight and coupling records are summed before any norm is taken.
  std::vector<PressureNode> pressureNodes;
  std::vector<PressureCoupling> coupling;
  std::map<Id,double> velocityDiagonal;
};

struct CertificateBlock {
  unsigned phase = 0;
  Id id = 0;
  std::vector<Id> cells;
  std::vector<Id> rawPressureDofs;
  std::size_t freeDofs = 0;
  bool hasMean = false;
  double referenceMass = 0.;
  double alpha = 0.;
  double beta = 0.;
  double meanDiagonal = 0.;
  double meanOffDiagonalUpper = 0.;
  double numericalPenalty = 0.;
  double lowerBound = 0.;
  unsigned reasons = 0;
};

struct CertificateResult {
  std::vector<CertificateBlock> blocks;
  std::map<std::pair<unsigned,Id>,std::size_t> blockOfCell;
  double globalAlpha = std::numeric_limits<double>::infinity();
  double globalBeta = std::numeric_limits<double>::infinity();
  double couplingUpperSquared = 0.;
  double numericalPenalty = 0.;
  // lowerBound is zero if ANY block failed. retainedLowerBound describes the
  // certified principal subset only, before the mandatory geometry recheck.
  double lowerBound = std::numeric_limits<double>::infinity();
  double retainedLowerBound = std::numeric_limits<double>::infinity();
};

CertificateResult CertifyPressureSupport(const CertificateInput&, const Options&);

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

Decision DecideCertified(const Analysis&, const CertificateResult&, const Options&);

namespace detail {

inline bool Finite(double x) { return std::isfinite(x); }
inline bool IsCut(double c) { return std::abs(c - 0.5) < 0.1; }
inline bool IsPure(const CellSummary& c, unsigned phase) {
  return phase == 0 ? c.categoricalC > 0.9 : c.categoricalC < 0.1;
}
inline void ValidateOptions(const Options& o) {
  if (!Finite(o.minimumSupport) || o.minimumSupport <= 0. ||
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
        face.Join(k,l);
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
    for (std::map<std::size_t,std::vector<std::size_t> >::const_iterator it = faces.begin();
         it != faces.end(); ++it) {
      PhaseComponent c; c.phase = p; c.id = std::numeric_limits<Id>::max(); c.cellIndices = it->second;
      long double componentVolume = 0.;
      std::set<std::size_t> meanSet;
      for (std::size_t j = 0; j < c.cellIndices.size(); ++j) {
        const std::size_t k = c.cellIndices[j];
        c.id = std::min(c.id, input[k].id);
        componentVolume += static_cast<long double>(input[k].phaseVolume[p]);
        // Pure older AMR leaves remain supported even though no GP is
        // assembled on them.  Existing pure-root components are not pruned.
        c.hasPureRoot = c.hasPureRoot || detail::IsPure(input[k], p);
        meanSet.insert(a.meanGroupOfCell[p][k]);
      }
      c.volume = static_cast<double>(componentVolume);
      if (!std::isfinite(componentVolume) || !detail::Finite(c.volume) || c.volume < 0.)
        throw std::overflow_error("Unsupported phase component volume exceeds the representable range");
      c.meanGroups.assign(meanSet.begin(), meanSet.end());
      const std::size_t component = a.components.size();
      for (std::size_t j = 0; j < c.cellIndices.size(); ++j)
        a.componentOfCell[p][c.cellIndices[j]] = component;
      a.components.push_back(c);
    }
  }
  return a;
}

namespace certificate_detail {

typedef std::pair<unsigned,Id> Key;

inline double LowerDouble(long double x) {
  if (!(x > 0.)) return 0.;
  if (!std::isfinite(x)) throw std::overflow_error("Nonfinite pressure support bound");
  const double largest=std::numeric_limits<double>::max();
  if (x >= static_cast<long double>(largest)) return largest;
  const double y=static_cast<double>(x);
  return y > 0. ? std::nextafter(y,0.) : 0.;
}

inline double UpperDouble(long double x) {
  if (!(x >= 0.) || !std::isfinite(x) || x >= std::numeric_limits<double>::max())
    throw std::overflow_error("Pressure certificate scale exceeds the representable range");
  if (x == 0.) return 0.;
  return std::nextafter(static_cast<double>(x),std::numeric_limits<double>::infinity());
}

struct CovarianceFloor { long double eigenvalue=0., defect=0.; };

// Only a 4x4/8x8 ELEMENT matrix is diagonalized. Project out the known constant
// and subtract a numerical uncertainty. Roundoff in the constant kernel is
// bounded separately: R >= lambda*P - defect*I in the raw Euclidean norm.
inline CovarianceFloor LocalCovarianceFloor(const std::vector<double>& r,
    unsigned n, double tolerance) {
  tolerance=std::max(tolerance,512.*std::numeric_limits<double>::epsilon());
  if ((n!=4u && n!=8u) || r.size()!=n*n)
    throw std::invalid_argument("Mean-free covariance requires one Q1 quad/hex element");
  CovarianceFloor result;
  long double scale=0.;
  for (double value:r) {
    if (!detail::Finite(value)) throw std::invalid_argument("Nonfinite mean-free covariance");
    scale=std::max(scale,std::abs(static_cast<long double>(value)));
  }
  if (scale==0.) return result;
  std::vector<long double> symmetric(n*n,0.);
  long double maximumRowResidual=0., asymmetry=0.;
  for (unsigned i=0;i<n;++i) {
    long double sum=0., absolute=0.;
    for (unsigned j=0;j<n;++j) {
      const long double a=r[i*n+j], b=r[j*n+i];
      asymmetry=std::max(asymmetry,std::abs(a-b));
      symmetric[i*n+j]=(a+b)/(2.L*scale);
      sum+=symmetric[i*n+j]; absolute+=std::abs(symmetric[i*n+j]);
    }
    maximumRowResidual=std::max(maximumRowResidual,std::abs(sum)+
        4.L*n*std::numeric_limits<long double>::epsilon()*absolute);
  }
  if (asymmetry>tolerance*scale || maximumRowResidual>n*tolerance)
    throw std::invalid_argument("Mean-free covariance is not symmetric with a constant kernel");
  const long double unit=1.L/std::sqrt(static_cast<long double>(n));
  std::vector<long double> v(n,-unit);
  v[0]+=1.;
  long double norm=0.;for (long double x:v) norm+=x*x;
  std::vector<long double> q(n*(n-1),0.), reduced((n-1)*(n-1),0.);
  for (unsigned i=0;i<n;++i) for (unsigned j=1;j<n;++j)
    q[i*(n-1)+j-1]=(i==j?1.L:0.L)-2.L*v[i]*v[j]/norm;
  for (unsigned i=0;i<n-1;++i) for (unsigned j=0;j<n-1;++j)
    for (unsigned k=0;k<n;++k) for (unsigned l=0;l<n;++l)
      reduced[i*(n-1)+j]+=q[k*(n-1)+i]*symmetric[k*n+l]*q[l*(n-1)+j];
  const long double eigenvalue=detail::MinEigenvalue(reduced,n-1);
  if (!std::isfinite(eigenvalue) || eigenvalue < -static_cast<long double>(n)*tolerance)
    throw std::invalid_argument("Indefinite full-cell mean-free covariance");
  result.eigenvalue=std::max(0.L,eigenvalue-n*tolerance)*scale;
  // ||R-PRP|| <= 3*max_i |row_sum_i| for symmetric R. Include the
  // symmetric-part discrepancy as well; production matrices are symmetric.
  result.defect=3.L*maximumRowResidual*scale+0.5L*n*asymmetry;
  return result;
}

struct Node {
  Key key;
  long double weight=0., defect=0.;
  bool anchored=false;
};
struct Edge {
  std::size_t a=0,b=0;
  long double weight=0.;
};

inline long double Combined(long double alpha, long double beta, long double l2) {
  if (!(beta>0.)) return 0.;
  if (std::isinf(alpha)) return beta;
  return alpha*beta/(alpha+beta+l2);
}

} // namespace certificate_detail

inline CertificateResult CertifyPressureSupport(const CertificateInput& input,
                                                const Options& options) {
  detail::ValidateOptions(options);
  using namespace certificate_detail;
  const long double uncertainty=std::max(options.relativeTolerance,
      512.*std::numeric_limits<double>::epsilon());
  CertificateResult result;
  std::map<Key,std::size_t> index;
  std::vector<Node> nodes;
  for (const StabilizedCell& cell:input.cells) {
    if (cell.phase>1u || (cell.rawPressureDofs.size()!=4u && cell.rawPressureDofs.size()!=8u))
      throw std::invalid_argument("Invalid stabilized pressure cell");
    std::set<Id> unique;
    for (Id dof:cell.rawPressureDofs) {
      if (!unique.insert(dof).second) throw std::invalid_argument("Repeated raw vertex in a pressure element");
      const Key key(cell.phase,dof);
      if (!index.count(key)) { Node node;node.key=key;index[key]=nodes.size();nodes.push_back(node); }
    }
  }
  for (const PressureNode& value:input.pressureNodes) {
    if (value.phase>1u || !detail::Finite(value.referenceWeight) || value.referenceWeight<0.)
      throw std::invalid_argument("Invalid raw pressure reference weight");
    const auto found=index.find(Key(value.phase,value.rawDof));
    if (found==index.end()) continue; // Records outside the restricted space.
    Node& node=nodes[found->second];
    node.weight+=value.referenceWeight;node.anchored=node.anchored||value.anchored;
  }
  for (const Node& node:nodes)
    if (!(node.weight>0.) || !std::isfinite(node.weight))
      throw std::invalid_argument("Missing positive raw pressure reference weight");

  const std::size_t n=nodes.size();
  detail::UnionFind connectivity(n);
  std::map<std::pair<std::size_t,std::size_t>,long double> edgeWeights;
  std::set<Key> uniqueCells;
  for (const StabilizedCell& cell:input.cells) {
    if (!uniqueCells.insert(Key(cell.phase,cell.cell)).second)
      throw std::invalid_argument("Repeated stabilized pressure cell");
    const unsigned count=static_cast<unsigned>(cell.rawPressureDofs.size());
    const CovarianceFloor floor=LocalCovarianceFloor(cell.covariance,count,options.relativeTolerance);
    std::vector<std::size_t> local(count);
    for (unsigned i=0;i<count;++i) {
      local[i]=index.at(Key(cell.phase,cell.rawPressureDofs[i]));
      nodes[local[i]].defect+=floor.defect;
      connectivity.Join(local[0],local[i]);
    }
    // sum_{i<j}(p_i-p_j)^2 = n*||p-mean(p)||^2.
    if (floor.eigenvalue>0.) for (unsigned i=0;i<count;++i) for (unsigned j=i+1;j<count;++j)
      edgeWeights[std::minmax(local[i],local[j])]+=floor.eigenvalue/count;
  }
  std::map<std::size_t,std::size_t> blockIndex;
  std::vector<std::vector<std::size_t> > blockNodes;
  std::vector<std::size_t> blockOfNode(n,npos);
  for (std::size_t k=0;k<n;++k) {
    const std::size_t root=connectivity.Find(k);
    auto found=blockIndex.find(root);
    if (found==blockIndex.end()) {
      CertificateBlock block;block.phase=nodes[k].key.first;block.id=std::numeric_limits<Id>::max();
      const std::size_t number=result.blocks.size();result.blocks.push_back(block);
      blockNodes.push_back(std::vector<std::size_t>());blockIndex[root]=number;found=blockIndex.find(root);
    }
    const std::size_t b=found->second;blockOfNode[k]=b;blockNodes[b].push_back(k);
    result.blocks[b].rawPressureDofs.push_back(nodes[k].key.second);
  }
  for (const StabilizedCell& cell:input.cells) {
    const std::size_t b=blockOfNode[index.at(Key(cell.phase,cell.rawPressureDofs.front()))];
    result.blocks[b].cells.push_back(cell.cell);result.blocks[b].id=std::min(result.blocks[b].id,cell.cell);
    result.blockOfCell[Key(cell.phase,cell.cell)]=b;
  }

  // Maximum-weight spanning forest. Discarding all other nonnegative graph
  // edges remains a lower bound. No matrix with a block-sized square storage
  // is formed. The subsequent tree sums visit every node/edge once.
  std::vector<Edge> edges;edges.reserve(edgeWeights.size());
  for (const auto& item:edgeWeights) {
    if (!(item.second>0.) || !std::isfinite(item.second))
      throw std::overflow_error("Nonfinite covariance graph weight");
    Edge edge;edge.a=item.first.first;edge.b=item.first.second;edge.weight=item.second;edges.push_back(edge);
  }
  std::sort(edges.begin(),edges.end(),[](const Edge& a,const Edge& b){
    if (a.weight!=b.weight) return a.weight>b.weight;
    return std::make_pair(a.a,a.b)<std::make_pair(b.a,b.b);
  });
  detail::UnionFind treeComponents(n);
  std::vector<std::vector<std::pair<std::size_t,long double> > > tree(n);
  for (const Edge& edge:edges) if (treeComponents.Find(edge.a)!=treeComponents.Find(edge.b)) {
    treeComponents.Join(edge.a,edge.b);
    tree[edge.a].push_back(std::make_pair(edge.b,edge.weight));
    tree[edge.b].push_back(std::make_pair(edge.a,edge.weight));
  }
  std::vector<std::size_t> parent(n,npos);
  std::vector<long double> parentWeight(n,0.),subtreeMass(n,0.),outsideMass(n,0.);
  for (std::size_t b=0;b<result.blocks.size();++b) {
    CertificateBlock& block=result.blocks[b];
    std::size_t root=blockNodes[b].front();
    bool pinned=false;
    long double mass=0., penalty=0.;
    for (std::size_t k:blockNodes[b]) {
      if (nodes[k].anchored) { if (!pinned) root=k;pinned=true; }
      else {
        ++block.freeDofs;mass+=nodes[k].weight;subtreeMass[k]=nodes[k].weight;
        penalty=std::max(penalty,nodes[k].defect/nodes[k].weight);
      }
    }
    block.hasMean=!pinned && block.freeDofs>0;
    block.referenceMass=mass>0. ? UpperDouble(mass) : 0.;
    block.numericalPenalty=UpperDouble(penalty);
    if (!block.freeDofs) {
      block.alpha=block.beta=block.lowerBound=std::numeric_limits<double>::infinity();continue;
    }
    std::vector<std::size_t> order(1,root);parent[root]=root;
    for (std::size_t j=0;j<order.size();++j) for (const auto& edge:tree[order[j]])
      if (parent[edge.first]==npos) {
        parent[edge.first]=order[j];parentWeight[edge.first]=edge.second;order.push_back(edge.first);
      }
    if (order.size()!=blockNodes[b].size()) { block.reasons|=NoStabilizationCertificate;continue; }
    for (std::size_t j=order.size();j>1;--j) {
      const std::size_t k=order[j-1];
      subtreeMass[parent[k]]+=subtreeMass[k];
    }
    // Compute each complement independently. `mass-subtreeMass` can erase a
    // tiny outside mass when a heavy subtree dominates the component, making
    // the resulting alpha spuriously large. Prefix/suffix sums remain linear
    // in storage/work and avoid that subtraction entirely.
    if (!pinned) for (std::size_t k:order) {
      std::vector<std::size_t> children;
      for (const auto& edge:tree[k]) if (parent[edge.first]==k) children.push_back(edge.first);
      std::vector<long double> prefix(children.size()+1,0.),suffix(children.size()+1,0.);
      prefix[0]=outsideMass[k]+(nodes[k].anchored?0.L:nodes[k].weight);
      for (std::size_t j=0;j<children.size();++j) prefix[j+1]=prefix[j]+subtreeMass[children[j]];
      for (std::size_t j=children.size();j>0;--j) suffix[j-1]=suffix[j]+subtreeMass[children[j-1]];
      for (std::size_t j=0;j<children.size();++j) outsideMass[children[j]]=prefix[j]+suffix[j+1];
    }
    long double trace=0.;
    for (std::size_t j=1;j<order.size();++j) {
      const std::size_t k=order[j];
      if (pinned) trace+=subtreeMass[k]/parentWeight[k];
      else trace+=(subtreeMass[k]/mass)*outsideMass[k]/parentWeight[k];
    }
    // Unpinned: weighted variance=(1/M)sum_{i<j}WiWj(pi-pj)^2.
    // Tree path Cauchy bounds give trace=sum_e Wsub(M-Wsub)/(M*w_e).
    // Pinned: sum_i Wi*pi^2 <= sum_e Wsub/w_e * tree_energy.
    if (!std::isfinite(trace) || trace<0.) throw std::overflow_error("Pressure graph Poincare bound overflow");
    block.alpha=trace>0. ? LowerDouble((1.L-uncertainty)/trace) :
        std::numeric_limits<double>::infinity();
    if (!(block.alpha-block.numericalPenalty>options.minimumSupport))
      block.reasons|=FluctuationTooWeak;
  }

  // A failure of a fluctuation block is removed from the provisional
  // principal subset; the caller must reanalyze the edited physical geometry.
  for (const CertificateBlock& block:result.blocks) if (!block.reasons && block.freeDofs) {
    result.globalAlpha=std::min(result.globalAlpha,block.alpha);
    result.numericalPenalty=std::max(result.numericalPenalty,block.numericalPenalty);
  }
  const long double needed=static_cast<long double>(options.minimumSupport)+result.numericalPenalty;
  for (CertificateBlock& block:result.blocks)
    if (!block.reasons && block.freeDofs && !(block.alpha>needed)) block.reasons|=FluctuationTooWeak;
  result.globalAlpha=std::numeric_limits<double>::infinity();
  for (const CertificateBlock& block:result.blocks) if (!block.reasons && block.freeDofs)
    result.globalAlpha=std::min(result.globalAlpha,block.alpha);

  // Accumulate the signed assembled raw-pressure/independent-velocity columns
  // FIRST. Squaring element contributions separately would miss cancellation.
  std::map<Id,std::map<std::size_t,long double> > rows;
  for (const PressureCoupling& entry:input.coupling) {
    if (entry.phase>1u || !detail::Finite(entry.value))
      throw std::invalid_argument("Invalid pressure coupling record");
    const auto found=index.find(Key(entry.phase,entry.rawPressureDof));
    if (found==index.end() || nodes[found->second].anchored ||
        result.blocks[blockOfNode[found->second]].reasons) continue;
    rows[entry.velocityDof][found->second]+=entry.value;
  }
  std::vector<long double> columnSum(n,0.),diagonal(result.blocks.size(),0.),off(result.blocks.size(),0.);
  long double frobenius=0.,maximumRowSum=0.;
  for (const auto& row:rows) {
    bool nonzero=false;for (const auto& value:row.second) nonzero=nonzero||value.second!=0.;
    if (!nonzero) continue;
    const auto energy=input.velocityDiagonal.find(row.first);
    if (energy==input.velocityDiagonal.end() || !detail::Finite(energy->second) || energy->second<=0.)
      throw std::invalid_argument("Missing positive velocity reference majorizer");
    const long double rootEnergy=std::sqrt(static_cast<long double>(energy->second));
    std::map<std::size_t,long double> meanLoads;
    long double rowSum=0.;
    for (const auto& value:row.second) {
      const std::size_t k=value.first,b=blockOfNode[k];
      const long double t=value.second/rootEnergy/std::sqrt(nodes[k].weight);
      if (!std::isfinite(t)) throw std::overflow_error("Normalized pressure coupling overflow");
      rowSum+=std::abs(t);columnSum[k]+=std::abs(t);frobenius+=t*t;
      if (result.blocks[b].hasMean) meanLoads[b]+=value.second/rootEnergy;
    }
    maximumRowSum=std::max(maximumRowSum,rowSum);
    long double meanAbsoluteSum=0.;
    for (auto& value:meanLoads) {
      value.second/=std::sqrt(static_cast<long double>(result.blocks[value.first].referenceMass));
      meanAbsoluteSum+=std::abs(value.second);
    }
    // |sum_v av* bv| <= sum_v |av| |bv|. This upper-bounds every
    // Gershgorin off-diagonal row sum without ever building a Gram matrix.
    for (const auto& value:meanLoads) {
      const long double a=std::abs(value.second);
      diagonal[value.first]+=a*a;
      off[value.first]+=a*std::max(0.L,meanAbsoluteSum-a);
    }
  }
  long double maximumColumnSum=0.;for (long double x:columnSum) maximumColumnSum=std::max(maximumColumnSum,x);
  const long double l2=std::min(frobenius,maximumRowSum*maximumColumnSum)*(1.L+uncertainty);
  result.couplingUpperSquared=UpperDouble(l2);
  bool anyMean=false,anyFailure=false,anyRetainedMean=false;
  long double retainedBeta=std::numeric_limits<long double>::infinity();
  double retainedAlpha=std::numeric_limits<double>::infinity();
  for (std::size_t b=0;b<result.blocks.size();++b) {
    CertificateBlock& block=result.blocks[b];
    if (!block.reasons && block.freeDofs) {
      if (block.hasMean) {
        anyMean=true;
        block.meanDiagonal=LowerDouble(diagonal[b]);
        block.meanOffDiagonalUpper=UpperDouble(off[b]);
        const long double beta=diagonal[b]-off[b]-uncertainty*(diagonal[b]+off[b]);
        block.beta=beta>0. ? LowerDouble(beta) : 0.;
        result.globalBeta=std::min(result.globalBeta,block.beta);
        const long double bound=Combined(result.globalAlpha,block.beta,result.couplingUpperSquared);
        block.lowerBound=LowerDouble(std::max(0.L,bound*(1.L-uncertainty)-result.numericalPenalty));
        if (!(block.beta>0.)) block.reasons|=MeanCouplingTooWeak;
        else if (block.lowerBound<options.minimumSupport) block.reasons|=CombinedSupportTooWeak;
      } else {
        block.beta=std::numeric_limits<double>::infinity();
        block.lowerBound=LowerDouble(std::max(0.L,static_cast<long double>(block.alpha)-result.numericalPenalty));
        if (block.lowerBound<options.minimumSupport) block.reasons|=FluctuationTooWeak;
      }
    }
    anyFailure=anyFailure||block.reasons!=0;
    if (!block.reasons && block.freeDofs) {
      retainedAlpha=std::min(retainedAlpha,block.alpha);
      if (block.hasMean) { anyRetainedMean=true;retainedBeta=std::min(retainedBeta,static_cast<long double>(block.beta)); }
    }
  }
  if (anyRetainedMean) {
    // Reuse the more pessimistic pre-removal alpha/L. Off-diagonal bounds also
    // included rejected mean blocks, so they remain valid for this subset.
    const long double bound=Combined(result.globalAlpha,retainedBeta,result.couplingUpperSquared);
    result.retainedLowerBound=LowerDouble(std::max(0.L,bound*(1.L-uncertainty)-result.numericalPenalty));
  } else if (std::isfinite(retainedAlpha))
    result.retainedLowerBound=LowerDouble(std::max(0.L,static_cast<long double>(retainedAlpha)-result.numericalPenalty));
  result.lowerBound=anyFailure ? 0. : result.retainedLowerBound;
  if (!anyMean) result.globalBeta=std::numeric_limits<double>::infinity();
  if (!anyFailure && result.lowerBound<options.minimumSupport)
    throw std::runtime_error("Internal pressure certificate accepted an insufficient joint bound");
  return result;
}

inline Decision DecideCertified(const Analysis& analysis,
    const CertificateResult& certificate, const Options& options) {
  detail::ValidateOptions(options);
  Decision decision;
  std::array<long double,2> removed={{0.,0.}};
  for (std::size_t k=0;k<analysis.components.size();++k) {
    const PhaseComponent& component=analysis.components[k];
    unsigned reasons=0;
    if (!component.hasPureRoot) for (std::size_t cell:component.cellIndices) {
      const auto found=certificate.blockOfCell.find(std::make_pair(component.phase,analysis.cells[cell].id));
      if (found==certificate.blockOfCell.end()) { reasons|=NoStabilizationCertificate;continue; }
      if (found->second>=certificate.blocks.size()) throw std::invalid_argument("Invalid pressure certificate block index");
      const CertificateBlock& block=certificate.blocks[found->second];
      reasons|=block.reasons;
      if (!block.reasons && block.lowerBound<options.minimumSupport) reasons|=CombinedSupportTooWeak;
    }
    if (!reasons) { decision.retainedComponents.push_back(k);continue; }
    Removal removal;removal.phase=component.phase;removal.component=component.id;
    removal.volume=component.volume;removal.reasons=reasons;
    removal.overVolumeLimit=options.maxComponentVolume>0. && component.volume>options.maxComponentVolume;
    if (removal.overVolumeLimit) removal.reasons|=RemovalVolumeExceeded;
    for (std::size_t cell:component.cellIndices) removal.cells.push_back(analysis.cells[cell].id);
    std::sort(removal.cells.begin(),removal.cells.end());
    decision.removals.push_back(removal);removed[component.phase]+=component.volume;
  }
  for (unsigned phase=0;phase<2;++phase) {
    decision.proposedRemovalVolume[phase]=static_cast<double>(removed[phase]);
    if (!std::isfinite(removed[phase]) || !detail::Finite(decision.proposedRemovalVolume[phase]))
      throw std::overflow_error("Pressure certificate removal volume overflow");
  }
  return decision;
}

inline std::string RejectionReasons(unsigned reasons) {
  std::string s;
  const auto add = [&s](const char* word) { if (!s.empty()) s += ","; s += word; };
  if (reasons & NoStabilizationCertificate) add("no-fluctuation-certificate");
  if (reasons & FluctuationTooWeak) add("fluctuation-bound");
  if (reasons & MeanCouplingUnavailable) add("mean-unavailable");
  if (reasons & MeanCouplingTooWeak) add("mean-coupling");
  if (reasons & RemovalVolumeExceeded) add("volume-allowance");
  if (reasons & CombinedSupportTooWeak) add("combined-support-bound");
  return s;
}

} // namespace unsupported_phase_cleanup
