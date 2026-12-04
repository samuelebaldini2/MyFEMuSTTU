#pragma once

#include "TwoPhaseTransport.hpp"
#include "TwoPhaseCutDetection.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>

namespace boundary_transport {

struct Face {
  unsigned element, side, wall, nd;
  unsigned dof[9];
  double value[9];
  double xyz[9][3];
};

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

// Called after the actual semi-Lagrangian Psi projection, before velocity/pressure transfer and C update.
inline void AuditAfterProjection(MultiLevelSolution& source, MultiLevelSolution& target, BBoxToIel& sourceBbox, const std::string& name, const unsigned level, const std::vector<std::string>& velocity, const unsigned vLevel, const std::vector<double>& lo, const std::vector<double>& hi, const double dt, const unsigned step, const bool audit) {
  if(!audit) return;
  const unsigned dim = source.GetMultilevelMesh()->GetLevel(level)->GetDimension();
  const auto newFaces = ReadFaces(target,name,level,lo,hi);
  const auto oldFaces = ReadFaces(source,name,level,lo,hi);
  const auto oldStats = Summarize(oldFaces,true);
  const auto auditSign = PureSourceWallsForAudit(oldStats,dim);
  Report(oldStats,auditSign,step,"OLD",dim);
  Report(Summarize(Sample(source,sourceBbox,oldFaces,name,level,velocity,vLevel,lo,hi,0.,step,"A_IDENTITY",true,auditSign),true),auditSign,step,"A_IDENTITY",dim);
  Report(Summarize(Sample(source,sourceBbox,newFaces,name,level,velocity,vLevel,lo,hi,0.,step,"B_REMESH_ONLY",false,auditSign),true),auditSign,step,"B_REMESH_ONLY",dim);
  Report(Summarize(Sample(source,sourceBbox,oldFaces,name,level,velocity,vLevel,lo,hi,dt,step,"C_FIXED_MESH_ADVECTION",false,auditSign),true),auditSign,step,"C_FIXED_MESH_ADVECTION",dim);
  Report(Summarize(newFaces,true),auditSign,step,"D_ACTUAL_TRANSPORT_RAW",dim);
}

} // namespace boundary_transport
