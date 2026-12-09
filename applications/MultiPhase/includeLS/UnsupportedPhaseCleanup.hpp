#pragma once

// FEMuS adapter for quantitative unsupported-phase selection.  Element
// phase moments are reduced to their coarse-cell owner. Diagnostics replicate
// bounded 4x4/8x8 element covariances, scalar/mesh records and sparse coupling
// entries; there is no dense cluster matrix and no component-DOF limit.
#include "UnsupportedPhaseCleanupCore.hpp"
#include "MeanFreePressure.hpp"
#include "MultiLevelSolution.hpp"
#include "utils/TwoPhaseQuadrature.hpp"
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace unsupported_phase_cleanup {

struct FEMParameters {
  unsigned levelC = 0, levelF = 0;
  bool axisymmetric = false;
  double axisCoordinate = 0., dt = 0.;
  double gamma = 0.01;
  std::array<double,2> rho = {{1.,1.}}, mu = {{1.,1.}};
  std::vector<std::string> velocityNames;
  std::vector<std::string> pressureNames;
  bool fixPressureAtOnePoint = false;
  std::vector<double> gaugeTarget;
  std::string psiName = "Psi", colorName = "C";
};

struct VolumeRule {
  const femus::elem_type* fem = nullptr;
  // Multipliers of the ordinary volume Gauss weights.  Individual entries
  // may be negative for moment fitting and must never be clipped.
  std::vector<double> phase1;
};
typedef std::function<VolumeRule(femus::Mesh&, unsigned,
    const std::vector<double>&, const std::vector<std::vector<double>>&)> VolumeRuleFunction;
typedef std::vector<std::vector<std::vector<std::vector<std::pair<unsigned,double>>>>> Projection;

struct FEMReport {
  Analysis analysis;
  CertificateResult certificate;
  Decision decision;
  // Owned finest elements, including copies of unrefined leaves.  Reference
  // maps are exchanged to child owners, never replicated on the fine mesh.
  std::vector<Id> localFinestParent;
  // Owned finest elements, indexed by e - _elementOffset[rank].
  // 0: retain; 1: remove Psi>0; 2: remove Psi<0.
  std::vector<unsigned char> localRemovalPhase;
  std::array<double,2> globalPhaseVolume = {{0.,0.}};
  double maximumCoarseVolume = 0.;
};

namespace fem_detail {

typedef std::vector<unsigned char> Bytes;
static const std::size_t messageChunk = 16u * 1024u * 1024u;

template<class T> inline void Put(Bytes& b, const T& value) {
  const unsigned char* p = reinterpret_cast<const unsigned char*>(&value);
  b.insert(b.end(), p, p + sizeof(T));
}
template<class T> inline T Get(const Bytes& b, std::size_t& at) {
  if(at > b.size() || b.size()-at < sizeof(T))
    throw std::runtime_error("Truncated cleanup MPI record");
  T value; std::memcpy(&value,b.data()+at,sizeof(T)); at += sizeof(T); return value;
}
inline void PutVector(Bytes& b, const std::vector<double>& v) {
  Put(b,Id(v.size())); for(double x:v) Put(b,x);
}
inline std::vector<double> GetVector(const Bytes& b, std::size_t& at) {
  const Id n=Get<Id>(b,at);
  if(n > (b.size()-at)/sizeof(double)) throw std::runtime_error("Bad cleanup vector length");
  std::vector<double> v(static_cast<std::size_t>(n)); for(double& x:v)x=Get<double>(b,at);return v;
}
inline void PutIds(Bytes& b, const std::vector<Id>& v) {
  Put(b,Id(v.size())); for(Id x:v)Put(b,x);
}
inline std::vector<Id> GetIds(const Bytes& b, std::size_t& at) {
  const Id n=Get<Id>(b,at);
  if(n > (b.size()-at)/sizeof(Id))throw std::runtime_error("Bad cleanup ID length");
  std::vector<Id> v(static_cast<std::size_t>(n));for(Id& x:v)x=Get<Id>(b,at);return v;
}

// Each local-only stage is completed on every rank before reporting an error.
// No operation passed here may contain an MPI collective.
template<class F> inline void LocalStage(const char* name, F operation) {
  int rank=0; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  int failed=0; std::string message;
  try{operation();}catch(const std::exception& e){failed=1;message=e.what();}
  catch(...){failed=1;message="Unknown exception";}
  int first=failed?rank:std::numeric_limits<int>::max(), global=0;
  MPI_Allreduce(&first,&global,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  if(global!=std::numeric_limits<int>::max()) {
    unsigned long long n=rank==global?message.size():0;
    MPI_Bcast(&n,1,MPI_UNSIGNED_LONG_LONG,global,MPI_COMM_WORLD);
    message.resize(static_cast<std::size_t>(n));
    for(std::size_t at=0;at<message.size();at+=messageChunk)
      MPI_Bcast(&message[at],static_cast<int>(std::min(messageChunk,message.size()-at)),MPI_CHAR,global,MPI_COMM_WORLD);
    throw std::runtime_error(std::string("Unsupported-phase cleanup ")+name+": "+message);
  }
}

inline Bytes Gather(const Bytes& local) {
  int rank=0,size=1;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
  Bytes result;
  for(int source=0;source<size;++source) {
    unsigned long long n=rank==source?local.size():0;
    MPI_Bcast(&n,1,MPI_UNSIGNED_LONG_LONG,source,MPI_COMM_WORLD);
    const std::size_t begin=result.size(); result.resize(begin+static_cast<std::size_t>(n));
    if(rank==source)std::copy(local.begin(),local.end(),result.begin()+begin);
    for(std::size_t at=0;at<static_cast<std::size_t>(n);at+=messageChunk)
      MPI_Bcast(result.data()+begin+at,static_cast<int>(std::min(messageChunk,static_cast<std::size_t>(n)-at)),MPI_BYTE,source,MPI_COMM_WORLD);
  }
  return result;
}

// Ring exchanges avoid MPI's int-count limit without placing a limit on
// element/DOF counts.  Coarse element moment records stay on their owner.
inline Bytes Exchange(const std::vector<Bytes>& outgoing) {
  int rank=0,size=1;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
  if(outgoing.size()!=static_cast<std::size_t>(size))throw std::runtime_error("Bad cleanup owner exchange");
  Bytes incoming;
  for(int step=0;step<size;++step) {
    const int dest=(rank+step)%size,source=(rank-step+size)%size;
    unsigned long long ns=outgoing[dest].size(),nr=0;
    MPI_Sendrecv(&ns,1,MPI_UNSIGNED_LONG_LONG,dest,27101,&nr,1,MPI_UNSIGNED_LONG_LONG,source,27101,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    const std::size_t begin=incoming.size();incoming.resize(begin+static_cast<std::size_t>(nr));
    unsigned long long rounds=(std::max(ns,nr)+messageChunk-1u)/messageChunk,allRounds=0;
    MPI_Allreduce(&rounds,&allRounds,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    for(unsigned long long r=0;r<allRounds;++r) {
      const unsigned long long at=r*messageChunk;
      const int sendCount=at<ns?static_cast<int>(std::min<unsigned long long>(messageChunk,ns-at)):0;
      const int recvCount=at<nr?static_cast<int>(std::min<unsigned long long>(messageChunk,nr-at)):0;
      MPI_Sendrecv(sendCount?outgoing[dest].data()+static_cast<std::size_t>(at):nullptr,sendCount,MPI_BYTE,dest,27102,
                   recvCount?incoming.data()+begin+static_cast<std::size_t>(at):nullptr,recvCount,MPI_BYTE,source,27102,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    }
  }
  return incoming;
}

typedef std::map<Id,std::vector<std::pair<Id,double>>> Dependencies;

inline Dependencies IndependentDependencies(femus::Mesh& mesh,unsigned type) {
  const unsigned rank=mesh.processor_id();const auto& map=mesh.GetAmrRestrictionMap().at(type);
  Bytes local;
  LocalStage("constraint records",[&](){
    for(unsigned i=mesh._dofOffset[type][rank];i<mesh._dofOffset[type][rank+1];++i) {
      auto found=map.find(i);
      if(found==map.end()){Put(local,Id(i));Put(local,Id(i));Put(local,1.);continue;}
      auto diagonal=found->second.find(i);
      if(diagonal==found->second.end())throw std::runtime_error("Missing AMR diagonal");
      if(std::abs(diagonal->second)<1.e-13){
        for(const auto& entry:found->second)if(std::abs(entry.second)>1.e-13)
          throw std::runtime_error("AMR slave map is not flattened");
        continue;
      }
      if(std::abs(diagonal->second-1.)>1.e-12)throw std::runtime_error("Unexpected AMR master diagonal");
      for(const auto& entry:found->second)if(std::abs(entry.second)>1.e-15) {
        if(!std::isfinite(entry.second)||entry.first>=mesh._dofOffset[type].back())
          throw std::runtime_error("Invalid AMR constraint coefficient or target");
        Put(local,Id(entry.first));Put(local,Id(i));Put(local,entry.second);
      }
    }
  });
  const Bytes all=Gather(local);Dependencies answer;
  LocalStage("constraint reconstruction",[&](){
    std::size_t at=0;while(at<all.size()){const Id target=Get<Id>(all,at),master=Get<Id>(all,at);const double w=Get<double>(all,at);answer[target].push_back({master,w});}
    for(auto& item:answer){double sum=0.;std::sort(item.second.begin(),item.second.end());for(auto v:item.second)sum+=v.second;
      if(std::abs(sum-1.)>1.e-10)throw std::runtime_error("AMR constraint does not preserve constants");}
  });
  return answer;
}

inline const std::vector<std::pair<Id,double>>& Masters(const Dependencies& map,Id id) {
  auto found=map.find(id);if(found==map.end())throw std::runtime_error("Missing independent-DOF expansion");return found->second;
}

struct CoarseRecord {
  CellSummary summary;
  unsigned geometry=0;
  std::vector<std::vector<double>> coordinates;
  std::vector<Id> rawPressureDofs;
  std::vector<Id> velocityDofs;
};

inline void WriteCoarse(Bytes& b,const CoarseRecord& c) {
  Put(b,c.summary.id);Put(b,c.summary.nativeLevel);Put(b,c.summary.categoricalC);Put(b,c.geometry);
  PutIds(b,c.summary.pressureIndependentDofs);PutIds(b,c.summary.neighbors);PutIds(b,c.rawPressureDofs);PutIds(b,c.velocityDofs);
  Put(b,unsigned(c.coordinates.size()));for(const auto& x:c.coordinates)PutVector(b,x);
}
inline CoarseRecord ReadCoarse(const Bytes& b,std::size_t& at) {
  CoarseRecord c;c.summary.id=Get<Id>(b,at);c.summary.nativeLevel=Get<unsigned>(b,at);c.summary.categoricalC=Get<double>(b,at);c.geometry=Get<unsigned>(b,at);
  c.summary.pressureIndependentDofs=GetIds(b,at);c.summary.neighbors=GetIds(b,at);c.rawPressureDofs=GetIds(b,at);c.velocityDofs=GetIds(b,at);
  const unsigned dim=Get<unsigned>(b,at);if(dim!=2&&dim!=3)throw std::runtime_error("Invalid cleanup dimension");
  c.coordinates.resize(dim);for(auto& x:c.coordinates)x=GetVector(b,at);return c;
}

struct MapRecord {
  Id parent=0;
  bool integrate=true;
  std::vector<std::vector<double>> xi;
};
inline void WriteMapping(Bytes& b,Id id,const MapRecord& m) {
  Put(b,id);Put(b,m.parent);Put(b,unsigned(m.integrate));Put(b,unsigned(m.xi.size()));for(const auto& x:m.xi)PutVector(b,x);
}
inline std::pair<Id,MapRecord> ReadMapping(const Bytes& b,std::size_t& at) {
  const Id id=Get<Id>(b,at);MapRecord m;m.parent=Get<Id>(b,at);m.integrate=Get<unsigned>(b,at)!=0;
  const unsigned dim=Get<unsigned>(b,at);if(dim!=2&&dim!=3)throw std::runtime_error("Invalid cleanup reference map");
  m.xi.resize(dim);for(auto& x:m.xi)x=GetVector(b,at);return {id,m};
}

struct Moments {
  unsigned n=0;
  std::vector<double> full;
  std::array<std::vector<double>,2> phase;
  // One sparse velocity-row map per material, with the fixed 4/8 local raw
  // Q1 pressure columns. Pressure is deliberately not condensed: the
  // certificate uses an enlarged space containing the conforming one.
  std::array<std::map<Id,std::vector<double>>,2> coupling;
  double unweightedVolume=0.;
  explicit Moments(unsigned np=0):n(np),full(np*np,0.){for(auto& v:phase)v.assign(np*np,0.);}
  void Add(const Moments& other) {
    if(n!=other.n)throw std::runtime_error("Inconsistent cleanup element moments");
    unweightedVolume+=other.unweightedVolume;
    for(std::size_t i=0;i<full.size();++i){full[i]+=other.full[i];for(unsigned s=0;s<2;++s)phase[s][i]+=other.phase[s][i];}
    for(unsigned s=0;s<2;++s)for(const auto& value:other.coupling[s]) {
      if(value.second.size()!=n)throw std::runtime_error("Bad pressure coupling row length");
      auto& row=coupling[s][value.first];if(row.empty())row.assign(n,0.);
      for(unsigned j=0;j<n;++j)row[j]+=value.second[j];
    }
  }
};
inline void WriteMoments(Bytes& b,Id id,const Moments& m) {
  Put(b,id);Put(b,m.n);Put(b,m.unweightedVolume);PutVector(b,m.full);
  for(unsigned s=0;s<2;++s){PutVector(b,m.phase[s]);Put(b,Id(m.coupling[s].size()));for(const auto& v:m.coupling[s]){Put(b,v.first);PutVector(b,v.second);}}
}
inline std::pair<Id,Moments> ReadMoments(const Bytes& b,std::size_t& at) {
  const Id id=Get<Id>(b,at);Moments m(Get<unsigned>(b,at));m.unweightedVolume=Get<double>(b,at);m.full=GetVector(b,at);
  for(unsigned s=0;s<2;++s){m.phase[s]=GetVector(b,at);const Id n=Get<Id>(b,at);for(Id i=0;i<n;++i){const Id dof=Get<Id>(b,at);auto row=GetVector(b,at);if(row.size()!=m.n||!m.coupling[s].insert({dof,std::move(row)}).second)throw std::runtime_error("Bad pressure coupling record");}}
  return {id,m};
}

inline std::vector<std::vector<double>> Coordinates(femus::Mesh& mesh,unsigned e) {
  const unsigned dim=mesh.GetDimension(),n=mesh.GetElementDofNumber(e,2);
  std::vector<std::vector<double>> x(dim,std::vector<double>(n));
  for(unsigned i=0;i<n;++i){const unsigned id=mesh.GetSolutionDof(i,e,2);for(unsigned d=0;d<dim;++d)x[d][i]=(*mesh._topology->_Sol[d])(id);}return x;
}

struct PressureReference {
  std::array<std::vector<double>,2> covariance, weight;
};

// Reproduce AssembleMeanFreePressure's actual coefficient and full-cell
// quadrature. h is the average of ALL vertex-pair distances, not V^(1/d).
inline PressureReference FullCellPressureReference(femus::Mesh& mesh,
    const CoarseRecord& cell,const FEMParameters& parameters) {
  const unsigned dim=mesh.GetDimension(),n=cell.rawPressureDofs.size();
  const auto* feX=mesh._finiteElement[cell.geometry][2];
  const auto* feP=mesh._finiteElement[cell.geometry][0];
  double h=0.;unsigned pairs=0;
  for(unsigned i=0;i<n;++i)for(unsigned j=i+1;j<n;++j) {
    double squared=0.;for(unsigned d=0;d<dim;++d) {
      const double dx=cell.coordinates[d][i]-cell.coordinates[d][j];squared+=dx*dx;
    }
    h+=std::sqrt(squared);++pairs;
  }
  if(!pairs)throw std::runtime_error("Invalid pressure reference vertex layout");
  h/=pairs;
  const unsigned nq=feX->GetGaussPointNumber();
  std::vector<double> weights(nq),phi,gradient,xi(dim),nodalMass(n,0.);
  std::vector<std::vector<double>> shapes(nq);
  for(unsigned q=0;q<nq;++q) {
    double w=0.;feX->Jacobian(cell.coordinates,q,w,phi,gradient);
    if(!(w>0.)||!std::isfinite(w))throw std::runtime_error("Nonpositive full-cell pressure reference weight");
    for(unsigned d=0;d<dim;++d)xi[d]=feX->GetGaussRule().GetGaussCoordinatePointer(d)[q];
    feP->GetPhi(shapes[q],xi);
    if(shapes[q].size()!=n)throw std::runtime_error("Pressure reference basis size mismatch");
    double radius=1.;
    if(parameters.axisymmetric) {
      radius=-parameters.axisCoordinate;
      for(unsigned i=0;i<phi.size();++i)radius+=cell.coordinates[0][i]*phi[i];
      if(!std::isfinite(radius)||radius < -1.e-12)throw std::runtime_error("Negative pressure reference radius");
      radius=std::max(0.,radius);
    }
    weights[q]=w*radius;
    for(unsigned i=0;i<n;++i) {
      if(!std::isfinite(shapes[q][i])||shapes[q][i]<0.)
        throw std::runtime_error("Raw Q1 pressure lumping requires nonnegative full-cell shapes");
      nodalMass[i]+=weights[q]*shapes[q][i];
    }
  }
  PressureReference result;
  for(unsigned s=0;s<2;++s) {
    const double tau=unsupported_pressure::MeanFreePressureCoefficient(1.,parameters.mu[s],parameters.rho[s],h,parameters.dt);
    const double coefficient=unsupported_pressure::MeanFreePressureCoefficient(parameters.gamma,parameters.mu[s],parameters.rho[s],h,parameters.dt);
    result.covariance[s]=unsupported_pressure::BuildMeanFreePressureMatrix(weights,shapes,coefficient);
    result.weight[s].resize(n);
    for(unsigned i=0;i<n;++i) {
      result.weight[s][i]=tau*nodalMass[i];
      if(!(result.weight[s][i]>0.)||!std::isfinite(result.weight[s][i]))
        throw std::runtime_error("Nonpositive raw pressure reference mass");
    }
  }
  return result;
}

inline void WriteSummary(Bytes& b,const CellSummary& c) {
  Put(b,c.id);Put(b,c.volume);for(unsigned s=0;s<2;++s){Put(b,c.phaseVolume[s]);Put(b,c.theta[s]);Put(b,c.pressureReferenceMass[s]);}
}

} // namespace fem_detail

inline FEMReport AnalyzeFEM(femus::MultiLevelSolution& solution,const FEMParameters& parameters,
    const Options& options,const VolumeRuleFunction& cutRule,const Projection& projection) {
  using namespace femus;using namespace fem_detail;
  MultiLevelMesh& hierarchy=*solution.GetMultilevelMesh();
  Mesh& coarse=*hierarchy.GetLevel(parameters.levelC);
  const unsigned rank=coarse.processor_id(),size=coarse.n_processors(),dim=coarse.GetDimension();
  const unsigned cIndex=solution.GetIndex(parameters.colorName.c_str()),psiIndex=solution.GetIndex(parameters.psiName.c_str());
  Solution& coarseState=*solution.GetSolutionLevel(parameters.levelC);
  const Id nVelocity=coarse._dofOffset[2].back();
  LocalStage("parameters",[&](){
    detail::ValidateOptions(options);
    if(parameters.levelF<parameters.levelC||parameters.levelF>=hierarchy.GetNumberOfLevels()||
       (dim!=2&&dim!=3)||parameters.velocityNames.size()!=dim||parameters.dt<=0.||!std::isfinite(parameters.dt)||
       !(parameters.gamma>0.)||!std::isfinite(parameters.gamma)||
       (!parameters.pressureNames.empty()&&parameters.pressureNames.size()!=2)||
       (parameters.fixPressureAtOnePoint&&parameters.gaugeTarget.size()!=dim)||
       (parameters.axisymmetric&&dim!=2)||solution.GetSolutionType(psiIndex)!=2||!cutRule)
      throw std::runtime_error("Invalid cleanup FEM configuration");
    for(double x:parameters.gaugeTarget)if(!std::isfinite(x))throw std::runtime_error("Invalid pressure gauge target");
    for(unsigned s=0;s<2;++s)if(parameters.rho[s]<0.||parameters.mu[s]<=0.||!std::isfinite(parameters.rho[s])||!std::isfinite(parameters.mu[s]))throw std::runtime_error("Invalid cleanup material coefficient");
    if(TwoPhaseCutDetection()!=CutFemLevelSetData::Detection::Precise)
      throw std::runtime_error("Permanent phase cleanup requires precise cut detection");
  });
  const Dependencies pressureDependencies=IndependentDependencies(coarse,0);
  const Dependencies velocityDependencies=IndependentDependencies(coarse,2);
  std::set<Id> fixedVelocity;
  Bytes fixedLocal;
  LocalStage("velocity constraints",[&](){
    for(unsigned d=0;d<dim;++d){const unsigned index=solution.GetIndex(parameters.velocityNames[d].c_str());
      if(solution.GetSolutionType(index)!=2)throw std::runtime_error("Cleanup requires Q2 velocity");
      for(unsigned i=coarse._dofOffset[2][rank];i<coarse._dofOffset[2][rank+1];++i){const double bc=(*coarseState._Bdc[index])(i);
        if(!std::isfinite(bc))throw std::runtime_error("Invalid velocity boundary flag");
        // Fixing every independent master of a Dirichlet slave is a
        // conservative velocity subspace and guarantees zero trace there.
        if(bc<0.5)for(auto master:Masters(velocityDependencies,i))
          Put(fixedLocal,Id(d)*nVelocity+master.first);}}
  });
  const Bytes fixedAll=Gather(fixedLocal);
  LocalStage("velocity fixed set",[&](){std::size_t at=0;while(at<fixedAll.size())fixedVelocity.insert(Get<Id>(fixedAll,at));});
  std::array<std::set<Id>,2> fixedPressure;
  Bytes pressureFixedLocal;
  LocalStage("pressure boundary constraints",[&](){
    for(unsigned s=0;s<parameters.pressureNames.size();++s) {
      const unsigned index=solution.GetIndex(parameters.pressureNames[s].c_str());
      if(solution.GetSolutionType(index)!=0)throw std::runtime_error("Cleanup requires continuous Q1 pressure");
      for(unsigned i=coarse._dofOffset[0][rank];i<coarse._dofOffset[0][rank+1];++i) {
        const double bc=(*coarseState._Bdc[index])(i);
        if(!std::isfinite(bc))throw std::runtime_error("Invalid pressure boundary flag");
        const auto& dependency=Masters(pressureDependencies,i);
        // The framework pins raw row coordinates after P^T K P. A zero
        // slave row does not independently constrain all of its masters.
        if(bc<0.5&&dependency.size()==1&&dependency.front().first==i&&std::abs(dependency.front().second-1.)<=1.e-12) {
          Put(pressureFixedLocal,s);Put(pressureFixedLocal,Id(i));
        }
      }
    }
  });
  const Bytes pressureFixedAll=Gather(pressureFixedLocal);
  LocalStage("pressure fixed set",[&](){std::size_t at=0;while(at<pressureFixedAll.size()){const unsigned s=Get<unsigned>(pressureFixedAll,at);fixedPressure.at(s).insert(Get<Id>(pressureFixedAll,at));}});

  Bytes coarseLocal;std::map<Id,CoarseRecord> cells;
  LocalStage("coarse metadata",[&](){
    for(unsigned e=coarse._elementOffset[rank];e<coarse._elementOffset[rank+1];++e){
      CoarseRecord c;c.summary.id=e;c.summary.nativeLevel=coarse.el->GetElementLevel(e);c.summary.categoricalC=(*coarseState._Sol[cIndex])(e);c.geometry=coarse.GetElementType(e);
      if(c.geometry!=(dim==2?QUAD:HEX))throw std::runtime_error("Cleanup supports QUAD9/HEX27 meshes");
      if(coarse.GetElementDofNumber(e,0)!=(1u<<dim)||coarse.GetElementDofNumber(e,2)!=(dim==2?9u:27u))throw std::runtime_error("Unexpected cleanup finite-element layout");
      std::set<Id> masters;
      for(unsigned i=0;i<coarse.GetElementDofNumber(e,0);++i) {
        const Id raw=coarse.GetSolutionDof(i,e,0);c.rawPressureDofs.push_back(raw);
        for(auto value:Masters(pressureDependencies,raw))masters.insert(value.first);
      }
      c.summary.pressureIndependentDofs.assign(masters.begin(),masters.end());
      for(unsigned f=0;f<coarse.GetElementFaceNumber(e);++f){const int neighbor=coarse.el->GetFaceElementIndex(e,f)-1;if(neighbor>=0)c.summary.neighbors.push_back(static_cast<Id>(neighbor));}
      for(unsigned i=0;i<coarse.GetElementDofNumber(e,2);++i)c.velocityDofs.push_back(coarse.GetSolutionDof(i,e,2));
      c.coordinates=Coordinates(coarse,e);WriteCoarse(coarseLocal,c);
    }
  });
  const Bytes coarseAll=Gather(coarseLocal);
  LocalStage("coarse reconstruction",[&](){std::size_t at=0;while(at<coarseAll.size()){CoarseRecord c=ReadCoarse(coarseAll,at);if(!cells.insert({c.summary.id,c}).second)throw std::runtime_error("Duplicate coarse cleanup element");}});
  Id gaugeDof=std::numeric_limits<Id>::max();unsigned gaugePhase=0;
  LocalStage("pressure support and independent gauge",[&](){
    std::array<std::set<Id>,2> active;
    for(const auto& entry:cells)for(unsigned s=0;s<2;++s) {
      const double color=entry.second.summary.categoricalC;
      if(s==0?color>=0.1:color<=0.9)
        active[s].insert(entry.second.rawPressureDofs.begin(),entry.second.rawPressureDofs.end());
    }
    // Match SetUnphysicalPressureDofs: an independent coordinate with no
    // raw phase support is fixed, even if it is used by an AMR slave.
    for(const auto& entry:pressureDependencies)
      if(entry.second.size()==1&&entry.second.front().first==entry.first&&std::abs(entry.second.front().second-1.)<=1.e-12)
        for(unsigned s=0;s<2;++s)if(!active[s].count(entry.first))fixedPressure[s].insert(entry.first);
    if(parameters.fixPressureAtOnePoint) {
      double best=std::numeric_limits<double>::infinity();Id selected=std::numeric_limits<Id>::max();
      for(const auto& entry:cells) {
        const CoarseRecord& c=entry.second;
        for(unsigned i=0;i<c.rawPressureDofs.size();++i) {
          const Id raw=c.rawPressureDofs[i];const auto& dependency=Masters(pressureDependencies,raw);
          if(dependency.size()!=1||dependency.front().first!=raw||std::abs(dependency.front().second-1.)>1.e-12||
             (!active[0].count(raw)&&!active[1].count(raw)))continue;
          double distance=0.;for(unsigned d=0;d<dim;++d){const double dx=c.coordinates[d][i]-parameters.gaugeTarget[d];distance+=dx*dx;}
          if(!std::isfinite(distance))throw std::runtime_error("Nonfinite pressure gauge distance");
          if(distance<best||(distance==best&&raw<selected)){best=distance;selected=raw;}
        }
      }
      if(selected==std::numeric_limits<Id>::max())throw std::runtime_error("No supported independent pressure gauge DOF");
      gaugeDof=selected;gaugePhase=active[0].count(selected)?0:1;
    }
  });

  std::map<Id,PressureReference> pressureReference;
  LocalStage("full-cell mean-free reference",[&](){
    for(unsigned e=coarse._elementOffset[rank];e<coarse._elementOffset[rank+1];++e)
      pressureReference.insert({e,FullCellPressureReference(coarse,cells.at(e),parameters)});
  });

  // Full-cell mass/viscous reference energy on constrained velocity shapes.
  // At each point, |sum_j a_j v_j|^2 <= m sum_j |a_j v_j|^2,
  // so m times the positive element diagonal majorizes that energy.  This
  // reference excludes convection and surface tension; it is not a bound on
  // the entire nonsymmetric Navier--Stokes Jacobian.
  std::map<Id,double> diagonalLocal;
  LocalStage("velocity reference energy",[&](){
    const double mass=std::max(parameters.rho[0],parameters.rho[1])/parameters.dt;
    const double viscous=2.*std::max(parameters.mu[0],parameters.mu[1]);
    for(unsigned e=coarse._elementOffset[rank];e<coarse._elementOffset[rank+1];++e){const CoarseRecord& c=cells.at(e);
      const elem_type* fe=coarse._finiteElement[c.geometry][2];
      std::set<Id> ids;for(Id node:c.velocityDofs)for(auto value:Masters(velocityDependencies,node))ids.insert(value.first);
      const double count=double(dim*ids.size());
      for(unsigned q=0;q<fe->GetGaussPointNumber();++q){double w=0.;std::vector<double> phi,gradient;fe->Jacobian(c.coordinates,q,w,phi,gradient);
        double radius=1.;if(parameters.axisymmetric){radius=-parameters.axisCoordinate;for(unsigned j=0;j<phi.size();++j)radius+=c.coordinates[0][j]*phi[j];}
        if(!(w>0.)||!(radius>0.)||!std::isfinite(w*radius))throw std::runtime_error("Nonpositive reference integration measure");
        std::map<Id,std::vector<double>> shapes;
        for(unsigned j=0;j<c.velocityDofs.size();++j)for(auto expansion:Masters(velocityDependencies,c.velocityDofs[j])){
          auto& shape=shapes[expansion.first];if(shape.empty())shape.assign(dim+1,0.);
          shape[0]+=expansion.second*phi[j];for(unsigned k=0;k<dim;++k)shape[k+1]+=expansion.second*gradient[j*dim+k];}
        for(const auto& item:shapes){double grad2=0.;for(unsigned k=0;k<dim;++k)grad2+=item.second[k+1]*item.second[k+1];
          for(unsigned d=0;d<dim;++d){const Id id=Id(d)*nVelocity+item.first;if(fixedVelocity.count(id))continue;
            double energy=mass*item.second[0]*item.second[0]+viscous*grad2;
            if(parameters.axisymmetric&&d==0)energy+=viscous*item.second[0]*item.second[0]/(radius*radius);
            diagonalLocal[id]+=count*w*radius*energy;}}
      }
    }
  });

  std::map<Id,MapRecord> mapping;
  LocalStage("initial reference map",[&](){for(unsigned e=coarse._elementOffset[rank];e<coarse._elementOffset[rank+1];++e){MapRecord m;m.parent=e;m.xi.assign(dim,std::vector<double>(1u<<dim));
    const elem_type* fe=coarse._finiteElement[cells.at(e).geometry][0];
    for(unsigned i=0;i<(1u<<dim);++i){const double* x=fe->GetBasis()->GetXcoarse(i);for(unsigned d=0;d<dim;++d)m.xi[d][i]=x[d];}mapping[e]=m;}});
  std::map<Id,Moments> localMoments;
  FEMReport report;
  for(unsigned level=parameters.levelC;level<=parameters.levelF;++level){
    Mesh& mesh=*hierarchy.GetLevel(level);Solution& state=*solution.GetSolutionLevel(level);std::vector<Bytes> nextLocal(size);
    LocalStage("physical phase integration",[&](){
      for(unsigned e=mesh._elementOffset[rank];e<mesh._elementOffset[rank+1];++e){const MapRecord& map=mapping.at(e);const CoarseRecord& c=cells.at(map.parent);
        const unsigned geom=mesh.GetElementType(e),np=1u<<dim;
        if(geom!=c.geometry)throw std::runtime_error("Mixed parent/child cleanup geometry");
        const double color=(*state._Sol[cIndex])(e);const bool cut=std::abs(color-.5)<.1;
        const bool integrate=map.integrate&&(!cut||level==parameters.levelF);
        if(integrate){
          const auto coordinates=Coordinates(mesh,e);VolumeRule rule;
          if(cut){std::vector<double> psi(mesh.GetElementDofNumber(e,2));for(unsigned i=0;i<psi.size();++i)psi[i]=(*state._Sol[psiIndex])(mesh.GetSolutionDof(i,e,2));rule=cutRule(mesh,geom,psi,coordinates);}
          else{rule.fem=mesh._finiteElement[geom][2];rule.phase1.assign(rule.fem->GetGaussPointNumber(),color>.9?1.:0.);}
          if(!rule.fem||rule.phase1.size()!=rule.fem->GetGaussPointNumber())throw std::runtime_error("Cleanup cut rule size mismatch");
          auto insertion=localMoments.insert({map.parent,Moments(np)});Moments& moments=insertion.first->second;
          const elem_type* pressure=coarse._finiteElement[c.geometry][0];
          const elem_type* fineLinear=mesh._finiteElement[geom][0];
          for(unsigned q=0;q<rule.fem->GetGaussPointNumber();++q){
            double weight=0.,ignored=0.;std::vector<double> phi,gradient,phiP,xi(dim,0.);
            if(level==parameters.levelC){rule.fem->Jacobian(coordinates,q,weight,phi,gradient);
              for(unsigned d=0;d<dim;++d)xi[d]=rule.fem->GetGaussRule().GetGaussCoordinatePointer(d)[q];
            }else{std::vector<double> localXi(dim),linearPhi,linearGradient;
              for(unsigned d=0;d<dim;++d)localXi[d]=rule.fem->GetGaussRule().GetGaussCoordinatePointer(d)[q];
              // Match ex46's fine integration Jacobian (Q1 geometry map)
              // and evaluate the actual coarse Q2 velocity at mapped xi.
              fineLinear->Jacobian(coordinates,localXi,weight,linearPhi,linearGradient);weight*=rule.fem->GetGaussWeight(q);
              for(unsigned i=0;i<np;++i)for(unsigned d=0;d<dim;++d)xi[d]+=map.xi[d][i]*linearPhi[i];
              rule.fem->Jacobian(c.coordinates,xi,ignored,phi,gradient);
            }
            pressure->GetPhi(phiP,xi);
            double radius=1.;if(parameters.axisymmetric){radius=-parameters.axisCoordinate;for(unsigned i=0;i<phi.size();++i)radius+=c.coordinates[0][i]*phi[i];}
            if(!(weight>0.)||!(radius>0.)||!std::isfinite(weight*radius)||!std::isfinite(rule.phase1[q]))throw std::runtime_error("Invalid physical cleanup quadrature");
            const double measure=weight*radius;const double fractions[2]={rule.phase1[q],1.-rule.phase1[q]};
            moments.unweightedVolume+=weight;
            for(unsigned i=0;i<np;++i)for(unsigned j=0;j<np;++j){const double value=measure*phiP[i]*phiP[j];moments.full[i*np+j]+=value;
              for(unsigned s=0;s<2;++s)moments.phase[s][i*np+j]+=fractions[s]*value;}
            for(unsigned j=0;j<c.velocityDofs.size();++j)for(auto expansion:Masters(velocityDependencies,c.velocityDofs[j]))for(unsigned d=0;d<dim;++d){
              const Id id=Id(d)*nVelocity+expansion.first;if(fixedVelocity.count(id))continue;
              const double divergence=radius*gradient[j*dim+d]+(parameters.axisymmetric&&d==0?phi[j]:0.);
              for(unsigned s=0;s<2;++s) {
                auto& row=moments.coupling[s][id];if(row.empty())row.assign(np,0.);
                const double value=-weight*fractions[s]*divergence*expansion.second;
                for(unsigned i=0;i<np;++i)row[i]+=value*phiP[i];
              }
            }
          }
        }
        if(level<parameters.levelF){
          const bool refined=mesh.GetRefinedElementIndex(e)!=0;const unsigned count=refined?mesh.GetRefIndex():1u;
          if(refined&&(geom>=projection.size()||projection[geom].size()!=count))throw std::runtime_error("Missing cleanup child reference projection");
          for(unsigned child=0;child<count;++child){MapRecord next=map;next.integrate=map.integrate&&!integrate;
            if(refined){next.xi.assign(dim,std::vector<double>(np,0.));
              if(projection[geom][child].size()!=np)throw std::runtime_error("Cleanup projection is not Q1");
              for(unsigned i=0;i<np;++i)for(auto term:projection[geom][child][i]){if(term.first>=np)throw std::runtime_error("Invalid cleanup projection index");for(unsigned d=0;d<dim;++d)next.xi[d][i]+=term.second*map.xi[d][term.first];}}
            const unsigned childId=mesh.el->GetChildElement(e,child);
            const unsigned childOwner=hierarchy.GetLevel(level+1)->IsdomBisectionSearch(childId,3);
            WriteMapping(nextLocal.at(childOwner),childId,next);
          }
        }
      }
    });
    if(level<parameters.levelF){const Bytes nextAll=Exchange(nextLocal);std::map<Id,MapRecord> next;
      LocalStage("child reference map",[&](){std::size_t at=0;while(at<nextAll.size()){auto value=ReadMapping(nextAll,at);if(!next.insert(value).second)throw std::runtime_error("Duplicate cleanup child");}});mapping.swap(next);
    }else{const unsigned first=mesh._elementOffset[rank],last=mesh._elementOffset[rank+1];report.localFinestParent.assign(last-first,Id(npos));
      LocalStage("finest parent map",[&](){for(unsigned e=first;e<last;++e)report.localFinestParent[e-first]=mapping.at(e).parent;});}
  }

  std::vector<Bytes> ownerMessages(size);
  LocalStage("moment reduction records",[&](){for(const auto& item:localMoments){const unsigned owner=coarse.IsdomBisectionSearch(static_cast<unsigned>(item.first),3);WriteMoments(ownerMessages.at(owner),item.first,item.second);}});
  const Bytes ownedMoments=Exchange(ownerMessages);std::map<Id,Moments> moments;
  LocalStage("moment reduction",[&](){std::size_t at=0;while(at<ownedMoments.size()){auto value=ReadMoments(ownedMoments,at);auto p=moments.insert({value.first,Moments(value.second.n)});p.first->second.Add(value.second);}});
  Bytes summaryLocal;
  LocalStage("pressure support moments",[&](){
    for(unsigned e=coarse._elementOffset[rank];e<coarse._elementOffset[rank+1];++e){const Moments& m=moments.at(e);CellSummary& c=cells.at(e).summary;
      const PressureMomentQuality q=EvaluatePressureMoments(m.full,m.phase,m.n,options.relativeTolerance);
      if(!q.valid){std::ostringstream message;message<<"Cell "<<e<<": "<<q.reason;throw std::runtime_error(message.str());}
      if(!(m.unweightedVolume>0.))throw std::runtime_error("Nonpositive coarse-cell volume");
      c.volume=q.volume;c.phaseVolume=q.phaseVolume;c.theta=q.theta;
      for(unsigned s=0;s<2;++s) {
        c.pressureReferenceMass[s]=0.;
        for(double value:pressureReference.at(e).weight[s])c.pressureReferenceMass[s]+=value;
      }
      WriteSummary(summaryLocal,c);
    }
  });
  const Bytes summaries=Gather(summaryLocal);
  LocalStage("support classification",[&](){
    std::size_t at=0;while(at<summaries.size()){CellSummary& c=cells.at(Get<Id>(summaries,at)).summary;c.volume=Get<double>(summaries,at);for(unsigned s=0;s<2;++s){c.phaseVolume[s]=Get<double>(summaries,at);c.theta[s]=Get<double>(summaries,at);c.pressureReferenceMass[s]=Get<double>(summaries,at);}}
    std::vector<CellSummary> ordered;ordered.reserve(cells.size());
    long double phaseTotal[2]={0.,0.};
    for(auto& item:cells){CellSummary& c=item.second.summary;c.present[0]=c.categoricalC>.1;c.present[1]=c.categoricalC<.9;ordered.push_back(c);
      report.maximumCoarseVolume=std::max(report.maximumCoarseVolume,c.volume);for(unsigned s=0;s<2;++s)phaseTotal[s]+=c.phaseVolume[s];}
    for(unsigned s=0;s<2;++s)report.globalPhaseVolume[s]=static_cast<double>(phaseTotal[s]);
    report.analysis=Analyze(ordered,parameters.levelC,options);
  });
  std::map<Id,std::size_t> cellIndex;for(std::size_t i=0;i<report.analysis.cells.size();++i)cellIndex[report.analysis.cells[i].id]=i;
  const auto stabilized=[&](std::size_t index,unsigned phase) {
    const CellSummary& c=report.analysis.cells[index];
    const std::size_t component=report.analysis.componentOfCell[phase][index];
    return c.nativeLevel==parameters.levelC&&std::abs(c.categoricalC-.5)<.1&&
        component!=npos&&!report.analysis.components[component].hasPureRoot;
  };
  std::array<std::set<Id>,2> exterior=fixedPressure;
  LocalStage("supported exterior pressure dependencies",[&](){
    bool supportedExterior=false;
    for(std::size_t i=0;i<report.analysis.cells.size();++i)for(unsigned s=0;s<2;++s)
      if(report.analysis.cells[i].present[s]&&!stabilized(i,s)) {
        supportedExterior=true;
        const auto& ids=report.analysis.cells[i].pressureIndependentDofs;
        exterior[s].insert(ids.begin(),ids.end());
      }
    // A gauge inside a tiny tested component can move its weak relative
    // pressure mean into the excluded bulk. Do not use that artificial pin
    // in a restricted-space certificate. It is valid when the tested cells
    // cover both complete active pressure spaces; physical BC pins remain.
    if(!supportedExterior&&parameters.fixPressureAtOnePoint)
      exterior[gaugePhase].insert(gaugeDof);
  });
  Bytes stabilizationLocal,nodesLocal,couplingLocal,diagonalBytes;
  LocalStage("combined pressure certificate records",[&](){
    for(const auto& item:moments) {
      const std::size_t index=cellIndex.at(item.first);
      const CoarseRecord& cell=cells.at(item.first);
      const PressureReference& reference=pressureReference.at(item.first);
      for(unsigned s=0;s<2;++s)if(stabilized(index,s)) {
        Put(stabilizationLocal,item.first);Put(stabilizationLocal,s);
        PutIds(stabilizationLocal,cell.rawPressureDofs);PutVector(stabilizationLocal,reference.covariance[s]);
        for(unsigned i=0;i<cell.rawPressureDofs.size();++i) {
          const Id raw=cell.rawPressureDofs[i];bool anchored=true;
          for(auto dependency:Masters(pressureDependencies,raw))
            if(!exterior[s].count(dependency.first))anchored=false;
          Put(nodesLocal,s);Put(nodesLocal,raw);Put(nodesLocal,reference.weight[s][i]);Put(nodesLocal,unsigned(anchored));
        }
        for(const auto& row:item.second.coupling[s])for(unsigned i=0;i<cell.rawPressureDofs.size();++i)
          if(row.second[i]!=0.) {
            Put(couplingLocal,s);Put(couplingLocal,cell.rawPressureDofs[i]);Put(couplingLocal,row.first);Put(couplingLocal,row.second[i]);
          }
      }
    }
    for(auto entry:diagonalLocal){Put(diagonalBytes,entry.first);Put(diagonalBytes,entry.second);}
  });
  const Bytes stabilizationAll=Gather(stabilizationLocal),nodesAll=Gather(nodesLocal),
      couplingAll=Gather(couplingLocal),diagonalAll=Gather(diagonalBytes);
  LocalStage("combined pressure support and removal selection",[&](){
    CertificateInput input;std::size_t at=0;
    while(at<stabilizationAll.size()) {
      StabilizedCell cell;cell.cell=Get<Id>(stabilizationAll,at);cell.phase=Get<unsigned>(stabilizationAll,at);
      cell.rawPressureDofs=GetIds(stabilizationAll,at);cell.covariance=GetVector(stabilizationAll,at);input.cells.push_back(std::move(cell));
    }
    at=0;while(at<nodesAll.size()) {
      PressureNode node;node.phase=Get<unsigned>(nodesAll,at);node.rawDof=Get<Id>(nodesAll,at);
      node.referenceWeight=Get<double>(nodesAll,at);node.anchored=Get<unsigned>(nodesAll,at)!=0;input.pressureNodes.push_back(node);
    }
    at=0;while(at<couplingAll.size()) {
      PressureCoupling value;value.phase=Get<unsigned>(couplingAll,at);value.rawPressureDof=Get<Id>(couplingAll,at);
      value.velocityDof=Get<Id>(couplingAll,at);value.value=Get<double>(couplingAll,at);input.coupling.push_back(value);
    }
    at=0;while(at<diagonalAll.size()){const Id id=Get<Id>(diagonalAll,at);input.velocityDiagonal[id]+=Get<double>(diagonalAll,at);}
    report.certificate=CertifyPressureSupport(input,options);
    report.decision=DecideCertified(report.analysis,report.certificate,options);
    if(!(report.certificate.lowerBound>=options.minimumSupport)&&report.decision.removals.empty())
      throw std::runtime_error("Pressure support certificate failed without a removable component");
    // Convert one smallest failed component, then rebuild both materials'
    // certificates. Its replacement phase can support other candidates;
    // simultaneous deletion would be unnecessary or contradictory.
    if(!report.decision.removals.empty()) {
      const auto selected=std::min_element(report.decision.removals.begin(),report.decision.removals.end(),
          [](const Removal& a,const Removal& b) {
            if(a.volume!=b.volume)return a.volume<b.volume;
            if(a.phase!=b.phase)return a.phase<b.phase;
            return a.component<b.component;
          });
      Removal removal=*selected;report.decision.removals.clear();report.decision.removals.push_back(std::move(removal));
      report.decision.proposedRemovalVolume={{0.,0.}};
      report.decision.proposedRemovalVolume[report.decision.removals.front().phase]=report.decision.removals.front().volume;
    }
    std::map<Id,unsigned char> removed;
    for(const Removal& r:report.decision.removals)for(Id cell:r.cells)removed[cell]=static_cast<unsigned char>(r.phase+1);
    Mesh& fine=*hierarchy.GetLevel(parameters.levelF);report.localRemovalPhase.assign(fine._elementOffset[rank+1]-fine._elementOffset[rank],0);
    for(unsigned e=fine._elementOffset[rank];e<fine._elementOffset[rank+1];++e){const Id parent=report.localFinestParent.at(e-fine._elementOffset[rank]);auto found=removed.find(parent);if(found!=removed.end())report.localRemovalPhase[e-fine._elementOffset[rank]]=found->second;}
  });
  return report;
}

} // namespace unsupported_phase_cleanup
