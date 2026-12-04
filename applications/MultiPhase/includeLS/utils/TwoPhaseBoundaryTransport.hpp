#pragma once

#include "TwoPhaseTransport.hpp"
#include "TwoPhaseCutDetection.hpp"
#include "TwoPhaseBoundarySignCore.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <mpi.h>

namespace boundary_transport {

struct Face {
  unsigned element, side, wall, nd;
  int protection; // local source-certified phase; zero means leave face unchanged
  unsigned dof[9];
  double value[9];
  double xyz[9][3];
};
struct RestrictionEntry { unsigned master, slave; double coefficient, masterValue; };
struct Update { unsigned dof; double value; unsigned absolute; };

struct AuditSchedule {
  bool all = false;
  std::set<unsigned> steps;
  bool Enabled(const unsigned step) const { return all || steps.count(step); }
};

inline AuditSchedule ParseAuditSchedule(const std::string& value) {
  AuditSchedule schedule;
  if(value == "off") return schedule;
  if(value == "all") { schedule.all = true; return schedule; }
  size_t first = 0;
  while(true) {
    const size_t comma = value.find(',',first);
    const std::string token = value.substr(first,comma == std::string::npos ? comma : comma-first);
    if(token.empty() || token.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument("Expected audit steps off, all, or a comma-separated list of positive step numbers");
    const unsigned long step = std::stoul(token);
    if(!step || step > std::numeric_limits<unsigned>::max()) throw std::invalid_argument("Invalid boundary transport audit step");
    schedule.steps.insert(static_cast<unsigned>(step));
    if(comma == std::string::npos) break;
    first = comma+1;
  }
  return schedule;
}

inline void Fail(const std::string& reason) {
  int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  std::cerr << "BOUNDARY TRANSPORT FAILURE: rank=" << rank << ", " << reason << std::endl;
  MPI_Abort(MPI_COMM_WORLD,1);
  throw std::runtime_error(reason);
}

inline double WallTolerance(const std::vector<double>& lo, const std::vector<double>& hi, const unsigned d) {
  return 128.*std::numeric_limits<double>::epsilon()*std::max({std::abs(lo[d]),std::abs(hi[d]),hi[d]-lo[d]});
}

inline bool Impermeable(const unsigned wall) {
  const unsigned d = wall/2;
  const auto& faces = wall%2 ? rk4MaxFace : rk4MinFace;
  return d < faces.size() && faces[d] != RK4FaceType::Open;
}

inline std::vector<Face> ReadFaces(MultiLevelSolution& sol, const std::string& name, const unsigned level, const std::vector<double>& lo, const std::vector<double>& hi) {
  auto& mesh = *sol.GetMultilevelMesh()->GetLevel(level);
  const unsigned rank = mesh.processor_id(), dim = mesh.GetDimension(), type = sol.GetSolutionType(name.c_str());
  if((dim != 2 && dim != 3) || type != 2 || lo.size() < dim || hi.size() < dim) Fail("requires Cartesian QUAD9 or HEX27 and Q2 Psi");
  const auto& psi = *sol.GetSolutionLevel(level)->_Sol[sol.GetIndex(name.c_str())];
  const auto& xv = mesh._topology->_Sol;
  std::vector<Face> result;
  std::vector<double> tolerance(dim);
  for(unsigned d = 0; d < dim; ++d) tolerance[d] = WallTolerance(lo,hi,d);
  const unsigned corners = dim == 2 ? 4 : 8;
  for(unsigned e = mesh._elementOffset[rank]; e < mesh._elementOffset[rank+1]; ++e) {
    const auto geom = static_cast<GeomElType>(mesh.GetElementType(e));
    if(geom != (dim == 2 ? QUAD : HEX)) Fail("unsupported boundary geometry");
    const unsigned nd = mesh.GetElementDofNumber(e,type), nf = dim == 2 ? 3 : 9;
    if(nd != CutFemLevelSetData::NodalCount(geom,SECOND) || nd != mesh.GetElementDofNumber(e,2)) Fail("unexpected Q2 node layout");
    std::array<std::array<double,3>,27> xyz = {};
    for(unsigned i = 0; i < corners; ++i) for(unsigned d = 0; d < dim; ++d) xyz[i][d] = (*xv[d])(mesh.GetSolutionDof(i,e,2));
    for(unsigned side = 0; side < 2*dim; ++side) {
      const unsigned* nodes = CutFemBoundaryDetection::FacetNodes(geom,side);
      for(unsigned wall = 0; wall < 2*dim; ++wall) {
        const unsigned d = wall/2;
        const double bound = wall%2 ? hi[d] : lo[d];
        bool match = true;
        for(unsigned i = 0; i < (dim == 2 ? 2u : 4u); ++i) if(!std::isfinite(xyz[nodes[i]][d]) || std::abs(xyz[nodes[i]][d]-bound) > tolerance[d]) { match = false; break; }
        if(!match) continue;
        for(unsigned i = 0; i < nf; ++i) if(nodes[i] >= corners) for(unsigned k = 0; k < dim; ++k) xyz[nodes[i]][k] = (*xv[k])(mesh.GetSolutionDof(nodes[i],e,2));
        for(unsigned i = 0; i < nf; ++i) if(!std::isfinite(xyz[nodes[i]][d]) || std::abs(xyz[nodes[i]][d]-bound) > tolerance[d]) { match = false; break; }
        if(!match) continue;
        Face f = {}; f.element = e; f.side = side; f.wall = wall; f.nd = nf;
        for(unsigned i = 0; i < nf; ++i) {
          f.dof[i] = mesh.GetSolutionDof(nodes[i],e,type);
          f.value[i] = psi(f.dof[i]);
          if(!std::isfinite(f.value[i])) Fail("nonfinite boundary Psi");
          for(unsigned k = 0; k < dim; ++k) f.xyz[i][k] = xyz[nodes[i]][k];
        }
        result.push_back(f);
        break;
      }
    }
  }
  return result;
}

inline int PrecisePhase(const Face& f) {
  const std::vector<double> v(f.value,f.value+f.nd);
  return CutFemLevelSetData(f.nd == 3 ? LINE : QUAD,v,12,CutFemLevelSetData::Detection::Precise).GetPrecisePhase();
}

struct WallStats {
  unsigned long long count[6][3] = {}; // negative, uncertified/cut, positive
  double lower[6], upper[6], nodalScale[6] = {};
  WallStats() { for(unsigned w = 0; w < 6; ++w) { lower[w] = std::numeric_limits<double>::infinity(); upper[w] = -lower[w]; } }
};

inline WallStats Summarize(const std::vector<Face>& faces, const bool bounds) {
  WallStats local, global;
  for(const auto& f : faces) {
    const CutFemLevelSetData data(f.nd == 3 ? LINE : QUAD,std::vector<double>(f.value,f.value+f.nd),12,CutFemLevelSetData::Detection::Precise);
    ++local.count[f.wall][data.GetPrecisePhase()+1];
    for(unsigned i = 0; i < f.nd; ++i) local.nodalScale[f.wall] = std::max(local.nodalScale[f.wall],std::abs(f.value[i]));
    if(bounds) { const auto b = data.GetBounds(); local.lower[f.wall] = std::min(local.lower[f.wall],static_cast<double>(b[0])); local.upper[f.wall] = std::max(local.upper[f.wall],static_cast<double>(b[1])); }
  }
  MPI_Allreduce(&local.count[0][0],&global.count[0][0],18,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  MPI_Allreduce(local.nodalScale,global.nodalScale,6,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(bounds) { MPI_Allreduce(local.lower,global.lower,6,MPI_DOUBLE,MPI_MIN,MPI_COMM_WORLD); MPI_Allreduce(local.upper,global.upper,6,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD); }
  return global;
}

inline std::array<int,6> PureSourceWallsForAudit(const WallStats& old, const unsigned dim) {
  std::array<int,6> sign = {};
  for(unsigned w = 0; w < 2*dim; ++w) if(Impermeable(w) && !old.count[w][1]) {
    if(old.count[w][0] && !old.count[w][2]) sign[w] = -1;
    if(old.count[w][2] && !old.count[w][0]) sign[w] = 1;
  }
  return sign;
}

inline void Report(const WallStats& stats, const std::array<int,6>& sign, const unsigned step, const char* stage, const unsigned dim) {
  int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  if(rank) return;
  const auto flags = std::cout.flags(); const auto precision = std::cout.precision();
  for(unsigned w = 0; w < 2*dim; ++w) std::cout << std::scientific << std::setprecision(10) << "BOUNDARY TRANSPORT AUDIT: step=" << step << ", stage=" << stage << ", wall=" << w << ", old whole-wall sign (audit only)=" << sign[w] << ", negative=" << stats.count[w][0] << ", unresolved/cut=" << stats.count[w][1] << ", positive=" << stats.count[w][2] << ", Bernstein lower=" << stats.lower[w] << ", Bernstein upper=" << stats.upper[w] << std::endl;
  std::cout.flags(flags); std::cout.precision(precision);
}

// Evaluate only boundary nodes, on scratch arrays. The actual solution is not changed.
inline std::vector<Face> Sample(MultiLevelSolution& source, BBoxToIel& bbox, const std::vector<Face>& target, const std::string& name, const unsigned level, const std::vector<std::string>& velocity, const unsigned vLevel, const std::vector<double>& lo, const std::vector<double>& hi, const double dt, const unsigned step, const char* stage, const bool identity, const std::array<int,6>& sign) {
  const unsigned dim = source.GetMultilevelMesh()->GetLevel(level)->GetDimension();
  std::vector<std::vector<double>> local(dim);
  for(const auto& f : target) for(unsigned i = 0; i < f.nd; ++i) for(unsigned d = 0; d < dim; ++d) local[d].push_back(f.xyz[i][d]);
  std::vector<MyVector<double>> X(dim);
  for(unsigned d = 0; d < dim; ++d) X[d].buildFromLocal(local[d]);
  for(unsigned i = X[0].begin(); i < X[0].end(); ++i) if(!CheckPointBoundingBox(X,i,lo,hi)) Fail("audit node outside box");
  if(std::abs(dt) > 1.e-10) RungeKutta4(X,source,bbox,lo,hi,velocity,vLevel,dt);
  LevelMarkers data; InterpolateSolution(data,source,bbox,X,{name},level,1.);
  auto result = target;
  unsigned i = X[0].begin();
  double localError = 0., localNormal = 0.;
  int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  std::ofstream bad;
  for(auto& f : result) {
    const unsigned start = i;
    for(unsigned j = 0; j < f.nd; ++j,++i) {
      if(!data.GetPointInsideDomain()[i-X[0].begin()] || !std::isfinite(data.GetFields()[0][i])) Fail("invalid scratch interpolation in audit");
      if(identity) localError = std::max(localError,std::abs(f.value[j]-data.GetFields()[0][i]));
      if(Impermeable(f.wall)) { const unsigned d = f.wall/2; localNormal = std::max(localNormal,std::abs(X[d][i]-(f.wall%2 ? hi[d] : lo[d]))); }
      f.value[j] = data.GetFields()[0][i];
    }
    if(sign[f.wall] && PrecisePhase(f) != sign[f.wall]) {
      if(!bad.is_open()) { bad.open("levelsetdiagnostic/boundary_transport_rank"+std::to_string(rank)+".tsv",std::ios::app); if(!bad) Fail("cannot open transport audit file"); bad << std::scientific << std::setprecision(17); }
      // step, stage, wall, element, face, node, value, arrival coordinates, departure coordinates
      for(unsigned j = 0; j < f.nd; ++j) { bad << step << '\t' << stage << '\t' << f.wall << '\t' << f.element << '\t' << f.side << '\t' << j << '\t' << f.value[j]; for(unsigned d = 0; d < dim; ++d) bad << '\t' << f.xyz[j][d]; for(unsigned d = 0; d < dim; ++d) bad << '\t' << X[d][start+j]; bad << '\n'; }
    }
  }
  double in[2] = {localError,localNormal}, out[2] = {};
  MPI_Allreduce(in,out,2,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(!rank) std::cout << "BOUNDARY TRANSPORT SAMPLE: step=" << step << ", stage=" << stage << ", identity nodal error=" << out[0] << ", max impermeable wall departure error=" << out[1] << std::endl;
  return result;
}

// Gather only on a detected violation. POD records use MPI_BYTE on homogeneous ranks.
template<class T> inline std::vector<T> Gather(const std::vector<T>& local) {
  static_assert(std::is_trivially_copyable<T>::value,"POD required");
  int rank, np; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&np);
  const size_t max = static_cast<size_t>(std::numeric_limits<int>::max());
  if(local.size() > max/sizeof(T)) Fail("local limiter message exceeds MPI int count");
  const int bytes = static_cast<int>(local.size()*sizeof(T));
  std::vector<int> counts(np), offsets(np);
  MPI_Gather(&bytes,1,MPI_INT,counts.data(),1,MPI_INT,0,MPI_COMM_WORLD);
  std::vector<T> result;
  if(!rank) {
    size_t total = 0;
    for(int p = 0; p < np; ++p) { if(counts[p] < 0 || total+static_cast<size_t>(counts[p]) > max) Fail("global limiter message exceeds MPI int count"); offsets[p] = static_cast<int>(total); total += counts[p]; }
    if(total%sizeof(T)) Fail("invalid limiter record size");
    result.resize(total/sizeof(T));
  }
  MPI_Gatherv(local.data(),bytes,MPI_BYTE,result.data(),counts.data(),offsets.data(),MPI_BYTE,0,MPI_COMM_WORLD);
  return result;
}

template<class T> inline void Broadcast(std::vector<T>& values) {
  static_assert(std::is_trivially_copyable<T>::value,"POD required");
  int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  unsigned long long n = values.size();
  MPI_Bcast(&n,1,MPI_UNSIGNED_LONG_LONG,0,MPI_COMM_WORLD);
  if(n > static_cast<unsigned long long>(std::numeric_limits<int>::max())/sizeof(T)) Fail("limiter broadcast exceeds MPI int count");
  if(rank) values.resize(static_cast<size_t>(n));
  MPI_Bcast(values.data(),static_cast<int>(n*sizeof(T)),MPI_BYTE,0,MPI_COMM_WORLD);
}

inline Scalar Lookup(const Correction& correction, const unsigned id) {
  const auto it = correction.find(id); return it == correction.end() ? 0.L : it->second;
}

inline PhaseBox FaceBox(const Face& f, const unsigned dim) {
  PhaseBox box = {};
  for(unsigned d = 0; d < dim; ++d) {
    box.lo[d] = box.hi[d] = f.xyz[0][d];
    for(unsigned i = 1; i < f.nd; ++i) {
      box.lo[d] = std::min(box.lo[d],f.xyz[i][d]);
      box.hi[d] = std::max(box.hi[d],f.xyz[i][d]);
    }
  }
  return box;
}

inline double FaceSize(const PhaseBox& box, const unsigned dim) {
  double h = 0.;
  for(unsigned d = 0; d < dim; ++d) h = std::max(h,box.hi[d]-box.lo[d]);
  return h;
}

// RK4 in TwoPhaseTransport.hpp uses a frozen velocity (c=1) and nonnegative
// stage/final weights. On Cartesian Q1/Q2 elements the maximum 1D sum of
// absolute Lagrange basis functions is 1 / 1.25 respectively. The tensor
// product gives a conservative componentwise speed bound, including overshoot.
inline bool DisplacementBound(MultiLevelSolution& source, const std::vector<std::string>& velocity,
                              const unsigned level, const unsigned dim, const double dt,
                              std::array<double,3>& displacement) {
  displacement = {};
  if(std::abs(dt) <= 1.e-10) return true;
  if(velocity.size() != dim) return false;
  double local[3] = {}, global[3] = {};
  for(unsigned d = 0; d < dim; ++d) {
    const unsigned type = source.GetSolutionType(velocity[d].c_str());
    if(type != 0 && type != 2) return false; // no unverified bound for other FE spaces
    const auto& u = *source.GetSolutionLevel(level)->_Sol[source.GetIndex(velocity[d].c_str())];
    for(unsigned i = u.first_local_index(); i < u.last_local_index(); ++i) {
      const double value = u(i);
      if(!std::isfinite(value)) Fail("nonfinite source velocity");
      local[d] = std::max(local[d],std::abs(value));
    }
    if(type == 2) local[d] *= std::pow(1.25,dim);
  }
  MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  for(unsigned d = 0; d < dim; ++d) displacement[d] = std::abs(dt)*global[d];
  return true;
}

// Collect only the old volume cells in a boundary strip. A face's expanded
// box is queried against their complete Q2 volume polynomials, not nodal signs.
inline std::vector<PhaseBox> SourceStrip(MultiLevelSolution& source, const std::string& name,
    const unsigned level, const std::vector<double>& lo, const std::vector<double>& hi,
    const double hmax, const std::array<double,3>& displacement) {
  auto& mesh = *source.GetMultilevelMesh()->GetLevel(level);
  const unsigned dim = mesh.GetDimension(), rank = mesh.processor_id();
  const auto& psi = *source.GetSolutionLevel(level)->_Sol[source.GetIndex(name.c_str())];
  const auto& xv = mesh._topology->_Sol;
  std::vector<PhaseBox> local;
  const unsigned corners = dim == 2 ? 4 : 8;
  for(unsigned e = mesh._elementOffset[rank]; e < mesh._elementOffset[rank+1]; ++e) {
    const auto geom = static_cast<GeomElType>(mesh.GetElementType(e));
    if(geom != (dim == 2 ? QUAD : HEX)) Fail("local limiter requires Cartesian QUAD9 or HEX27");
    PhaseBox box = {};
    for(unsigned d = 0; d < dim; ++d) {
      box.lo[d] = box.hi[d] = (*xv[d])(mesh.GetSolutionDof(0,e,2));
      for(unsigned i = 1; i < corners; ++i) {
        const double x = (*xv[d])(mesh.GetSolutionDof(i,e,2));
        box.lo[d] = std::min(box.lo[d],x); box.hi[d] = std::max(box.hi[d],x);
      }
      const double tol = WallTolerance(lo,hi,d);
      box.lo[d] -= tol; box.hi[d] += tol;
    }
    bool near = false;
    for(unsigned d = 0; d < dim; ++d) {
      const double width = hmax+displacement[d]+WallTolerance(lo,hi,d);
      if((Impermeable(2*d) && box.lo[d] <= lo[d]+width) ||
         (Impermeable(2*d+1) && box.hi[d] >= hi[d]-width)) near = true;
    }
    if(!near) continue;
    std::vector<double> values(mesh.GetElementDofNumber(e,2));
    for(unsigned i = 0; i < values.size(); ++i) {
      values[i] = psi(mesh.GetSolutionDof(i,e,2));
      if(!std::isfinite(values[i])) Fail("nonfinite source volume Psi");
    }
    box.phase = CutFemLevelSetData(geom,values,12,CutFemLevelSetData::Detection::Precise).GetPrecisePhase();
    local.push_back(box);
  }
  auto global = Gather(local);
  Broadcast(global);
  return global;
}

// Independent departure-point checks, including a tensor grid of non-nodal
// samples. All ranks participate, even if a rank has no suspicious faces.
inline void VerifySuspiciousFaces(MultiLevelSolution& source, BBoxToIel& bbox,
    std::vector<Face>& faces, const std::vector<unsigned>& suspicious,
    const std::string& name, const unsigned level, const std::vector<std::string>& velocity,
    const unsigned vLevel, const std::vector<double>& lo, const std::vector<double>& hi,
    const double dt, const unsigned step) {
  unsigned long long count = suspicious.size(), total = 0;
  MPI_Allreduce(&count,&total,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  if(!total) return;
  const unsigned dim = source.GetMultilevelMesh()->GetLevel(level)->GetDimension();
  const unsigned pieces = 8;
  std::vector<std::vector<double>> local(dim);
  auto append = [&](const Face& f, const double a, const double b) {
    // LINE3/QUAD9 Cartesian face: use the corner map, no Psi interpolation.
    for(unsigned d = 0; d < dim; ++d) {
      double x = (1.-a)*f.xyz[0][d]+a*f.xyz[1][d];
      if(dim == 3) x = (1.-b)*x+b*((1.-a)*f.xyz[3][d]+a*f.xyz[2][d]);
      if(d == f.wall/2) x = f.wall%2 ? hi[d] : lo[d];
      // Clamp only floating-point roundoff in the Cartesian corner map.
      if(x < lo[d] && lo[d]-x <= WallTolerance(lo,hi,d)) x = lo[d];
      if(x > hi[d] && x-hi[d] <= WallTolerance(lo,hi,d)) x = hi[d];
      local[d].push_back(x);
    }
  };
  for(const unsigned j : suspicious) {
    const auto& f = faces[j];
    // First evaluate exact arrival nodes, then the denser grid.
    for(unsigned i = 0; i < f.nd; ++i) for(unsigned d = 0; d < dim; ++d) local[d].push_back(f.xyz[i][d]);
    for(unsigned a = 0; a <= pieces; ++a) for(unsigned b = 0; b <= (dim == 3 ? pieces : 0); ++b)
      append(f,double(a)/pieces,double(b)/pieces);
  }
  std::vector<MyVector<double>> X(dim);
  for(unsigned d = 0; d < dim; ++d) X[d].buildFromLocal(local[d]);
  for(unsigned i = X[0].begin(); i < X[0].end(); ++i) if(!CheckPointBoundingBox(X,i,lo,hi)) Fail("local limiter sample outside box");
  if(std::abs(dt) > 1.e-10) RungeKutta4(X,source,bbox,lo,hi,velocity,vLevel,dt);
  LevelMarkers data; InterpolateSolution(data,source,bbox,X,{name},level,1.);
  unsigned i = X[0].begin();
  unsigned long long rejected = 0, nodalMismatch = 0;
  double maxMismatch = 0.;
  int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  for(const unsigned j : suspicious) {
    auto& f = faces[j];
    const unsigned normal = f.wall/2;
    const double bound = f.wall%2 ? hi[normal] : lo[normal];
    const unsigned n = f.nd+(pieces+1)*(dim == 3 ? pieces+1 : 1);
    bool valid = true, mismatch = false;
    double scale = std::numeric_limits<double>::min();
    for(unsigned k = 0; k < f.nd; ++k) scale = std::max(scale,std::abs(f.value[k]));
    for(unsigned k = 0; k < n; ++k,++i) {
      if(!data.GetPointInsideDomain()[i-X[0].begin()] || !std::isfinite(data.GetFields()[0][i])) Fail("invalid independent local limiter interpolation");
      if(std::abs(X[normal][i]-bound) > WallTolerance(lo,hi,normal)) Fail("local limiter sample departed impermeable wall");
      const double v = data.GetFields()[0][i];
      if(f.protection*v <= 1.e-12*scale) valid = false;
      if(k < f.nd) {
        const double err = std::abs(v-f.value[k]);
        maxMismatch = std::max(maxMismatch,err);
        if(err > 1.e-10*std::max(scale,std::abs(v))) mismatch = true;
      }
    }
    if(mismatch) ++nodalMismatch;
    // An uncertain or contradictory direct evaluation must not be overwritten.
    if(!valid) {
      ++rejected;
      std::cerr << "BOUNDARY LOCAL SIGN RELEASE: step=" << step << ", rank=" << rank << ", element=" << f.element << ", face=" << f.side << ", wall=" << f.wall << ", direct samples contradict/approach zero relative to source certificate" << std::endl;
      f.protection = 0;
    }
  }
  unsigned long long in[2] = {rejected,nodalMismatch}, out[2] = {};
  double globalMismatch = 0.;
  MPI_Allreduce(in,out,2,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  MPI_Allreduce(&maxMismatch,&globalMismatch,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(!rank) std::cout << "BOUNDARY LOCAL TRANSPORT CHECK: step=" << step << ", suspicious=" << total << ", released=" << out[0] << ", nodal mismatch faces=" << out[1] << ", max nodal discrepancy=" << globalMismatch << std::endl;
}

// Called only on rank zero. All face polynomials share the same global DOF IDs.
// Use the flattened FEMuS restriction (independent master -> hanging slave).
inline bool Solve(const std::vector<Face>& faces, const std::vector<RestrictionEntry>& restriction, const unsigned dim, const unsigned step, std::vector<Update>& updates) {
  std::map<unsigned,double> raw, masterValue;
  std::set<unsigned> eligible, fixed, hanging, seed;
  std::map<unsigned,SparseRow> expansion;
  for(const auto& f : faces) {
    const bool suspect = f.protection && PrecisePhase(f) != f.protection;
    for(unsigned i = 0; i < f.nd; ++i) {
    const unsigned id = f.dof[i];
    const auto p = raw.emplace(id,f.value[i]);
    if(!p.second && p.first->second != f.value[i]) Fail("inconsistent shared Psi DOF before limiting");
    if(suspect) seed.insert(id);
    if(f.protection) eligible.insert(id); else fixed.insert(id);
    }
  }
  for(const auto& r : restriction) {
    if(!std::isfinite(r.coefficient) || !std::isfinite(r.masterValue)) Fail("nonfinite AMR restriction data");
    if(r.master == r.slave) {
      if(r.coefficient == 0.) hanging.insert(r.master);
      else if(r.coefficient == 1.) masterValue[r.master] = r.masterValue;
      else Fail("unexpected AMR restriction diagonal");
    } else if(r.coefficient != 0.) { expansion[r.slave][r.master] = r.coefficient; masterValue[r.master] = r.masterValue; }
  }
  for(const auto& e : expansion) for(const auto& a : e.second) if(hanging.count(a.first)) Fail("AMR restriction is not flattened");
  for(const auto& p : raw) {
    if(expansion.count(p.first) && !hanging.count(p.first)) Fail("wall slave missing its AMR restriction diagonal");
    if(!expansion.count(p.first)) {
      if(hanging.count(p.first)) Fail("wall hanging DOF has no master row");
      expansion[p.first][p.first] = 1.L;
    }
  }
  std::set<unsigned> frozen;
  for(const unsigned id : fixed) for(const auto& a : expansion.at(id)) if(a.second != 0) frozen.insert(a.first);
  std::set<unsigned> localMasters;
  for(const unsigned id : seed) for(const auto& a : expansion.at(id))
    if(a.second != 0 && eligible.count(a.first)) localMasters.insert(a.first);
  auto freeMaster = [&](const unsigned id) { return localMasters.count(id) && !frozen.count(id) && !hanging.count(id); };
  auto movableSlave = [&](const unsigned id) {
    if(!hanging.count(id) || !eligible.count(id) || fixed.count(id)) return false;
    if(seed.count(id)) return true;
    for(const auto& a : expansion.at(id)) if(a.second != 0 && freeMaster(a.first)) return true;
    return false;
  };

  // Enforce the absolute hanging-node relation only on the affected protected trace. Contact-enabled or
  // open faces remain exactly as transported. Interior slaves receive only
  // homogeneous increments, so existing interior AMR defects are not repaired here.
  std::map<unsigned,Scalar> base;
  double maxRawHangingError = 0.;
  for(const auto& p : raw) {
    const unsigned id = p.first;
    base[id] = p.second;
    if(!movableSlave(id)) continue;
    const auto& row = expansion.at(id);
    if(!hanging.count(id) && row.size() == 1 && row.begin()->first == id) continue;
    Scalar value = 0, weight = 0;
    for(const auto& a : row) {
      const auto b = raw.find(a.first); const auto m = masterValue.find(a.first);
      if(b == raw.end() && m == masterValue.end()) Fail("missing wall AMR master value");
      const Scalar u = b != raw.end() ? b->second : m->second;
      value += a.second*u; weight += a.second;
    }
    if(std::abs(weight-1.L) > 1.e-10L) Fail("incomplete wall AMR master expansion");
    maxRawHangingError = std::max(maxRawHangingError,static_cast<double>(std::abs(value-p.second)));
    base[id] = value;
  }
  const auto rows = TraceControlRows(dim-1,4);
  std::vector<bool> active(faces.size(),false);
  Correction delta;
  std::map<unsigned,double> final;
  bool solved = false;
  unsigned activeCount = 0;
  for(unsigned round = 0; round < 16; ++round) {
    final.clear();
    for(const auto& p : raw) if(!hanging.count(p.first)) {
      const unsigned id = p.first;
      final[id] = static_cast<double>(base.at(id)+Lookup(delta,id));
      if(!std::isfinite(final[id])) Fail("nonfinite limited master value");
    }
    for(const auto& p : raw) if(hanging.count(p.first)) {
      const unsigned id = p.first;
      if(!movableSlave(id)) { final[id] = p.second; continue; }
      Scalar v = 0;
      for(const auto& a : expansion.at(id)) {
        const auto master = final.find(a.first);
        v += a.second*(master != final.end() ? master->second : masterValue.at(a.first));
      }
      final[id] = static_cast<double>(v);
      if(!std::isfinite(final[id])) Fail("nonfinite limited slave value");
    }
    unsigned bad = 0, added = 0;
    for(unsigned j = 0; j < faces.size(); ++j) {
      Face f = faces[j]; if(!f.protection) continue;
      for(unsigned i = 0; i < f.nd; ++i) f.value[i] = final.at(f.dof[i]);
      if(PrecisePhase(f) == f.protection) continue;
      ++bad; if(!active[j]) { active[j] = true; ++added; ++activeCount; }
    }
    if(!bad) { solved = true; break; }
    if(!added) return false;
    std::vector<Inequality> constraints;
    for(unsigned j = 0; j < faces.size(); ++j) if(active[j]) {
      const auto& f = faces[j];
      const int s = f.protection;
      Scalar scale = std::numeric_limits<double>::min();
      for(unsigned i = 0; i < f.nd; ++i) scale = std::max(scale,std::max(std::abs(base.at(f.dof[i])),std::abs(static_cast<Scalar>(f.value[i]))));
      const Scalar margin = 1.e-8L*scale;
      for(const auto& r : rows) {
        Inequality c; c.rhs = margin; c.tolerance = 1.e-12L*scale;
        for(unsigned i = 0; i < f.nd; ++i) {
          const unsigned id = f.dof[i]; const Scalar a = s*r[i];
          c.rhs -= a*base.at(id);
          if(a != 0) for(const auto& b : expansion.at(id)) if(b.second != 0 && freeMaster(b.first)) c.row[b.first] += a*b.second;
        }
        constraints.push_back(std::move(c));
      }
    }
    if(!ProjectInequalities(constraints,delta)) return false;
  }
  if(!solved) return false;

  updates.clear();
  for(const auto& p : final) {
    if(fixed.count(p.first) && p.second != raw.at(p.first)) Fail("attempted modification on unprotected face");
    if(p.second != raw.at(p.first)) updates.push_back({p.first,p.second,1});
  }
  // Use actual rounded independent-master increments for all interior slaves.
  Correction rounded;
  for(const auto& a : delta) if(freeMaster(a.first)) rounded[a.first] = static_cast<Scalar>(final.at(a.first))-raw.at(a.first);
  unsigned interior = 0;
  for(const auto& e : expansion) if(!raw.count(e.first)) {
    const double change = static_cast<double>(Dot(e.second,rounded));
    if(!std::isfinite(change)) Fail("nonfinite interior hanging increment");
    if(change != 0.) { updates.push_back({e.first,change,0}); ++interior; }
  }
  std::cout << "BOUNDARY SIGN LIMITER SOLVE: step=" << step << ", active faces=" << activeCount << ", updates=" << updates.size() << ", interior hanging increments=" << interior << ", max raw wall hanging error=" << std::scientific << maxRawHangingError << std::defaultfloat << std::endl;
  return true;
}

inline bool Limit(MultiLevelSolution& target, const std::string& name, const unsigned level, const std::vector<Face>& localFaces, const std::vector<double>& lo, const std::vector<double>& hi, const unsigned step) {
  auto& mesh = *target.GetMultilevelMesh()->GetLevel(level);
  auto* psi = target.GetSolutionLevel(level)->_Sol[target.GetIndex(name.c_str())];
  const unsigned first = psi->first_local_index(), last = psi->last_local_index();
  const unsigned dim = mesh.GetDimension(), rank = mesh.processor_id();
  const auto faces = Gather(localFaces);
  std::vector<unsigned> boundaryIds;
  if(!rank) { for(const auto& f : faces) for(unsigned i = 0; i < f.nd; ++i) boundaryIds.push_back(f.dof[i]); std::sort(boundaryIds.begin(),boundaryIds.end()); boundaryIds.erase(std::unique(boundaryIds.begin(),boundaryIds.end()),boundaryIds.end()); }
  Broadcast(boundaryIds);
  auto onBoundary = [&](const unsigned id) { return std::binary_search(boundaryIds.begin(),boundaryIds.end(),id); };
  std::vector<RestrictionEntry> rows;
  const auto& restriction = mesh.GetAmrRestrictionMap().at(2);
  for(const auto& row : restriction) {
    const unsigned m = row.first;
    if(m < first || m >= last) continue;
    bool needed = onBoundary(m);
    if(!needed) for(const auto& a : row.second) if(onBoundary(a.first)) { needed = true; break; }
    if(!needed) continue;
    if(row.second.find(m) == row.second.end()) Fail("missing AMR restriction diagonal");
    for(const auto& a : row.second) rows.push_back({m,a.first,a.second,(*psi)(m)});
  }
  const auto allRows = Gather(rows);
  std::vector<Update> updates;
  int solved = 1;
  if(!rank) solved = Solve(faces,allRows,dim,step,updates);
  MPI_Bcast(&solved,1,MPI_INT,0,MPI_COMM_WORLD);
  if(!solved) {
    if(!rank) std::cerr << "BOUNDARY SIGN LIMITER SKIPPED: step=" << step << ", local constraints infeasible or not converged; raw field retained" << std::endl;
    return false;
  }
  Broadcast(updates);
  std::set<unsigned> changed;
  for(const auto& u : updates) changed.insert(u.dof);
  std::set<unsigned> wallCells;
  for(const auto& f : localFaces) if(f.protection) wallCells.insert(f.element);
  std::vector<std::pair<unsigned,int>> affectedCells;
  unsigned long long localCutAway = 0, globalCutAway = 0;
  auto cellPhase = [&](const unsigned e) {
    const auto geom = static_cast<GeomElType>(mesh.GetElementType(e));
    std::vector<double> values(mesh.GetElementDofNumber(e,2));
    for(unsigned i = 0; i < values.size(); ++i) values[i] = (*psi)(mesh.GetSolutionDof(i,e,2));
    return CutFemLevelSetData(geom,values,12,CutFemLevelSetData::Detection::Precise).GetPrecisePhase();
  };
  for(unsigned e = mesh._elementOffset[rank]; e < mesh._elementOffset[rank+1]; ++e) {
    bool touched = false;
    for(unsigned i = 0; i < mesh.GetElementDofNumber(e,2); ++i) if(changed.count(mesh.GetSolutionDof(i,e,2))) { touched = true; break; }
    if(touched) { const int phase = cellPhase(e); affectedCells.emplace_back(e,phase); if(!phase && !wallCells.count(e)) ++localCutAway; }
  }
  std::vector<std::pair<unsigned,double>> backup, replacement;
  double localMax = 0., globalMax = 0.;
  for(const auto& u : updates) if(u.dof >= first && u.dof < last) {
    const double previous = (*psi)(u.dof), value = u.absolute ? u.value : previous+u.value;
    if(!std::isfinite(value)) Fail("nonfinite correction");
    backup.emplace_back(u.dof,previous);
    localMax = std::max(localMax,std::abs(value-previous));
    replacement.emplace_back(u.dof,value);
  }
  for(const auto& u : replacement) psi->set(u.first,u.second);
  psi->close();
  const auto corrected = ReadFaces(target,name,level,lo,hi);
  unsigned long long invalid = 0, globalInvalid = 0;
  if(corrected.size() != localFaces.size()) Fail("boundary face layout changed during correction");
  for(unsigned j = 0; j < corrected.size(); ++j) {
    const auto& f = corrected[j];
    if(localFaces[j].protection) { if(PrecisePhase(f) != localFaces[j].protection) ++invalid; }
    else for(unsigned i = 0; i < f.nd; ++i) if(f.value[i] != localFaces[j].value[i]) ++invalid;
  }
  for(const auto& e : affectedCells) if(e.second && cellPhase(e.first) != e.second) ++invalid;
  MPI_Allreduce(&invalid,&globalInvalid,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  if(globalInvalid) {
    for(const auto& b : backup) psi->set(b.first,b.second);
    psi->close();
    if(!rank) std::cerr << "BOUNDARY SIGN LIMITER ROLLBACK: step=" << step << ", face or certified bulk-cell validation failed; raw field retained" << std::endl;
    return false;
  }
  MPI_Allreduce(&localMax,&globalMax,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  MPI_Allreduce(&localCutAway,&globalCutAway,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  if(!rank) std::cout << "BOUNDARY SIGN LIMITER ACCEPTED: step=" << step << ", max nodal correction=" << std::scientific << globalMax << ", affected pre-existing cut/uncertified cells away from corrected walls=" << globalCutAway << std::defaultfloat << std::endl;
  return !updates.empty();
}

// Called after the actual semi-Lagrangian Psi projection, before velocity/pressure transfer and C update.
inline bool AfterProjection(MultiLevelSolution& source, MultiLevelSolution& target, BBoxToIel& sourceBbox, const std::string& name, const unsigned level, const std::vector<std::string>& velocity, const unsigned vLevel, const std::vector<double>& lo, const std::vector<double>& hi, const double dt, const unsigned step, const bool limit, const bool audit) {
  if(!limit && !audit) return false;
  const unsigned dim = source.GetMultilevelMesh()->GetLevel(level)->GetDimension();
  auto newFaces = ReadFaces(target,name,level,lo,hi);
  std::array<int,6> auditSign = {};
  if(audit) {
    const auto oldFaces = ReadFaces(source,name,level,lo,hi);
    const auto oldStats = Summarize(oldFaces,true);
    auditSign = PureSourceWallsForAudit(oldStats,dim);
    Report(oldStats,auditSign,step,"OLD",dim);
    Report(Summarize(Sample(source,sourceBbox,oldFaces,name,level,velocity,vLevel,lo,hi,0.,step,"A_IDENTITY",true,auditSign),true),auditSign,step,"A_IDENTITY",dim);
    Report(Summarize(Sample(source,sourceBbox,newFaces,name,level,velocity,vLevel,lo,hi,0.,step,"B_REMESH_ONLY",false,auditSign),true),auditSign,step,"B_REMESH_ONLY",dim);
    Report(Summarize(Sample(source,sourceBbox,oldFaces,name,level,velocity,vLevel,lo,hi,dt,step,"C_FIXED_MESH_ADVECTION",false,auditSign),true),auditSign,step,"C_FIXED_MESH_ADVECTION",dim);
    Report(Summarize(newFaces,true),auditSign,step,"D_ACTUAL_TRANSPORT_RAW",dim);
  }
  int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  std::array<double,3> displacement;
  if(!DisplacementBound(source,velocity,vLevel,dim,dt,displacement)) {
    if(!rank) std::cerr << "BOUNDARY LOCAL LIMITER SKIPPED: unsupported velocity space for displacement bound" << std::endl;
    return false;
  }
  double localH = 0., globalH = 0.;
  for(const auto& f : newFaces) if(Impermeable(f.wall)) localH = std::max(localH,FaceSize(FaceBox(f,dim),dim));
  MPI_Allreduce(&localH,&globalH,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(globalH <= 0.) return false;
  const PhaseBoxTree tree(SourceStrip(source,name,level,lo,hi,globalH,displacement));
  std::vector<unsigned> suspicious;
  unsigned long long local[3] = {}, global[3] = {};
  for(unsigned j = 0; j < newFaces.size(); ++j) {
    auto& f = newFaces[j];
    if(!Impermeable(f.wall)) continue;
    const auto box = FaceBox(f,dim);
    const auto halo = ContactHalo(box,dim,FaceSize(box,dim),displacement);
    f.protection = tree.Phase(halo);
    if(!f.protection) { ++local[0]; continue; }
    ++local[1];
    if(PrecisePhase(f) != f.protection) suspicious.push_back(j);
  }
  VerifySuspiciousFaces(source,sourceBbox,newFaces,suspicious,name,level,velocity,vLevel,lo,hi,dt,step);
  for(const unsigned j : suspicious) if(newFaces[j].protection) ++local[2];
  MPI_Allreduce(local,global,3,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  if(!rank && (audit || global[2])) std::cout << "BOUNDARY LOCAL LIMITER: step=" << step << ", contact-enabled/uncertified faces=" << global[0] << ", initially protected=" << global[1] << ", verified violations=" << global[2] << ", enforcement=" << limit << std::endl;
  if(!limit || !global[2]) return false;
  const bool corrected = Limit(target,name,level,newFaces,lo,hi,step);
  if(audit && corrected) Report(Summarize(ReadFaces(target,name,level,lo,hi),true),auditSign,step,"D_AFTER_LIMITER",dim);
  return corrected;
}

} // namespace boundary_transport
