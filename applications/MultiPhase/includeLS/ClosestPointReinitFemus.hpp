#pragma once
#include "ClosestPointMarkerNewton.hpp"
#include "MultiLevelSolution.hpp"
#include "Fem.hpp"
#include <mpi.h>
#include <climits>
#include <functional>
#include <set>
#include <map>
#include <memory>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace closest_point_reinit {
struct Seed { unsigned element; Point marker; };
struct Query { unsigned dof; Point point; std::vector<Seed> seeds; bool localCut=false; };
// Bounded record exchange: double represents all FEMuS unsigned IDs exactly.
// Receive counts/displacements are retained to send replies to the owners.
struct Exchange {
  std::vector<double> data;
  std::vector<int> count,disp;
};
inline Exchange ExchangeRecords(const std::vector<std::vector<double>>& out) {
  int size=0; MPI_Comm_size(MPI_COMM_WORLD,&size);
  if(out.size()!=static_cast<unsigned>(size)) throw std::runtime_error("ClosestPoint exchange size");
  std::vector<int> sc(size),sd(size); Exchange in; in.count.resize(size); in.disp.resize(size);
  size_t total=0;
  for(int p=0;p<size;++p) {
    if(out[p].size()>static_cast<size_t>(INT_MAX)-total) throw std::runtime_error("ClosestPoint send buffer overflow");
    sd[p]=static_cast<int>(total); sc[p]=static_cast<int>(out[p].size()); total+=out[p].size();
  }
  std::vector<double> send; send.reserve(total);
  for(const auto& v:out) send.insert(send.end(),v.begin(),v.end());
  MPI_Alltoall(sc.data(),1,MPI_INT,in.count.data(),1,MPI_INT,MPI_COMM_WORLD);
  total=0;
  for(int p=0;p<size;++p) {
    if(in.count[p]<0 || static_cast<size_t>(in.count[p])>static_cast<size_t>(INT_MAX)-total) throw std::runtime_error("ClosestPoint receive buffer overflow");
    in.disp[p]=static_cast<int>(total); total+=in.count[p];
  }
  in.data.resize(total);
  MPI_Alltoallv(send.data(),sc.data(),sd.data(),MPI_DOUBLE,in.data.data(),in.count.data(),in.disp.data(),MPI_DOUBLE,MPI_COMM_WORLD);
  return in;
}

inline std::unique_ptr<Cell> BuildCell(femus::Mesh& mesh,unsigned e,
    femus::NumericVector& original,femus::Fem& fem) {
  const unsigned dim=mesh.GetDimension(),n=closest_point::pow3(dim),geom=mesh.GetElementType(e);
  if(geom!=(dim==2?QUAD:HEX)||mesh.GetElementDofNumber(e,2)!=n)
    return nullptr; // unsupported candidate; keep marker fallback
  const auto* fe=fem.GetFiniteElement(geom,2);
  std::vector<Point> ref(n),x(n); std::vector<double> g(n);
  auto& xv=mesh._topology->_Sol;
  for(unsigned j=0;j<n;++j) {
    const unsigned dof=mesh.GetSolutionDof(j,e,2);
    g[j]=original(dof); const double* r=fe->GetBasis()->GetXcoarse(j);
    for(unsigned d=0;d<dim;++d) { ref[j][d]=r[d]; x[j][d]=(*xv[d])(dof); }
  }
  return std::unique_ptr<Cell>(new Cell(Cell::FromNodal(dim,ref,x,g)));
}

// Called collectively. Recovery uses the same marker cloud through a lazy
// callback supplied by Reinit.hpp; only initially failed nodes invoke it.
using ExpandSeeds = std::function<std::vector<Seed>(const Query&)>;
inline void Polish(femus::Mesh& mesh,femus::NumericVector& original,
    femus::NumericVector& distance,const std::vector<Query>& queries,
    const std::vector<double>& lo={},const std::vector<double>& hi={},
    const ExpandSeeds& expand={}) {
  const double start=MPI_Wtime();
  const unsigned dim=mesh.GetDimension(),rank=mesh.processor_id();
  int size=0;MPI_Comm_size(MPI_COMM_WORLD,&size);
  if((dim!=2&&dim!=3)||lo.empty()!=hi.empty()||(!lo.empty()&&(lo.size()<dim||hi.size()<dim)))
    throw std::runtime_error("ClosestPoint invalid dimension/bounds");
  if(!lo.empty())for(unsigned d=0;d<dim;++d)if(!(std::isfinite(lo[d])&&std::isfinite(hi[d])&&lo[d]<hi[d]))throw std::runtime_error("ClosestPoint invalid bounds");
  femus::Fem fem(10u,dim);Options opt;opt.maxIterations=50;
  std::map<unsigned,std::unique_ptr<Cell>> cells;
  std::set<unsigned> sampled;
  enum Counter {Queries,Converged,Improved,NoImprovement,Failed,NoSeed,Zero,
    Attempts,InvalidSeed,FastCandidateConverged,OutsideBox,InvalidCell,Iterations,
    FastNodes,RecoveryNodes,RecoveryImproved,BoundaryAttempts,ExpandedAttempts,
    RecoveredFace,RecoveredEdge,RecoveredVertex,RecoveredExpanded,RecoveredInterior,
    FailGradient,FailNonfinite,FailSecondOrder,FailLimit,FailSingular,FailLineSearch,
    FailOutsideReference,FailFinalOutside,OutsideReferenceTrials,FailedLocalCut,FailedNear,FailedFar,
    FailedUnknownScale,BoundaryCandidateConverged,ExpandedCandidateConverged,NCOUNTERS};
  unsigned long long c[NCOUNTERS]={},global[NCOUNTERS]={};c[Queries]=queries.size();
  std::vector<std::pair<unsigned,double>> updates;
  unsigned long long local=queries.size(),maximum=0;
  MPI_Allreduce(&local,&maximum,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
  const unsigned batch=2048;
  auto inBox=[&](const Result& r){
    if(!r.valid||!r.stationary||!std::isfinite(r.distance))return false;
    for(unsigned d=0;d<dim;++d){
      if(!std::isfinite(r.x[d])||!std::isfinite(r.xi[d])||std::abs(r.xi[d])>1.+1.e-14)return false;
      if(!lo.empty()){
        const double tol=128.*std::numeric_limits<double>::epsilon()*std::max({std::abs(lo[d]),std::abs(hi[d]),hi[d]-lo[d]});
        if(r.x[d]<lo[d]-tol||r.x[d]>hi[d]+tol)return false;
      }
    }
    return true;
  };
  struct NodeState {
    bool attempted=false,fast=false;
    double best=std::numeric_limits<double>::infinity(),h=0.;
    unsigned fixed=0,stage=0;
  };
  for(unsigned long long off=0;off<maximum;off+=batch){
    const unsigned n=off<local?static_cast<unsigned>(std::min<unsigned long long>(batch,local-off)):0;
    std::vector<NodeState> state(n);
    std::vector<std::vector<Seed>> extra(n);
    // 0: existing full KKT; 1: boundary only in existing cells;
    // 2: new cells, full KKT then boundary if necessary.
    auto exchangeStage=[&](unsigned stage){
      std::vector<std::vector<double>> out(size);
      for(unsigned i=0;i<n;++i){
        const auto& q=queries[off+i];auto& st=state[i];
        if(original(q.dof)==0.||(stage!=0&&st.fast))continue;
        const auto& seeds=stage==2?extra[i]:q.seeds;
        for(const auto& seed:seeds){
          const auto& offsets=mesh._elementOffset;
          auto it=std::upper_bound(offsets.begin(),offsets.end(),seed.element);
          if(it==offsets.begin()||it==offsets.end())throw std::runtime_error("ClosestPoint invalid marker parent element");
          const unsigned owner=static_cast<unsigned>(it-offsets.begin()-1);
          if(owner>=static_cast<unsigned>(size))throw std::runtime_error("ClosestPoint invalid element owner");
          auto& v=out[owner];v.push_back(i);v.push_back(seed.element);
          for(unsigned d=0;d<3;++d)v.push_back(q.point[d]);
          for(unsigned d=0;d<3;++d)v.push_back(seed.marker[d]);
          st.attempted=true;
        }
      }
      auto in=ExchangeRecords(out);std::vector<std::vector<double>> reply(size);
      for(int p=0;p<size;++p){
        if(in.count[p]%8)throw std::runtime_error("ClosestPoint malformed query");
        for(int k=in.disp[p];k<in.disp[p]+in.count[p];k+=8){
          unsigned e=static_cast<unsigned>(in.data[k+1]);
          if(e<mesh._elementOffset[rank]||e>=mesh._elementOffset[rank+1])throw std::runtime_error("ClosestPoint query delivered to wrong owner");
          Point q{{0,0,0}},marker{{0,0,0}};
          for(unsigned d=0;d<3;++d){q[d]=in.data[k+2+d];marker[d]=in.data[k+5+d];}
          ++c[stage==0?Attempts:stage==1?BoundaryAttempts:ExpandedAttempts];
          auto it=cells.find(e);
          if(it==cells.end()){
            std::unique_ptr<Cell> cell;
            try{cell=BuildCell(mesh,e,original,fem);}catch(const std::invalid_argument&){}
            it=cells.emplace(e,std::move(cell)).first;
          }
          Result result;bool ok=false;double h=0.;
          if(it->second){
            Cell& cell=*it->second;h=cell.h;
            if(stage!=1){
              auto a=PolishMarker(cell,q,marker,opt);
              if(stage==0){
                if(a.status==Status::InvalidSeed)++c[InvalidSeed];
                else if(a.status==Status::NotConverged){
                  using closest_point::PolishStop;
                  switch(a.diagnostics.stop){
                    case PolishStop::DegenerateGradient:++c[FailGradient];break;
                    case PolishStop::Nonfinite:++c[FailNonfinite];break;
                    case PolishStop::SecondOrder:++c[FailSecondOrder];break;
                    case PolishStop::IterationLimit:++c[FailLimit];break;
                    case PolishStop::Singular:++c[FailSingular];break;
                    case PolishStop::LineSearch:++c[FailLineSearch];break;
                    default:break;
                  }
                  // Subset of failures; not an independent terminal reason.
                  if(a.diagnostics.outsideTrials)++c[FailOutsideReference];
                  if(a.diagnostics.finalOutside)++c[FailFinalOutside];
                }
                c[OutsideReferenceTrials]+=a.diagnostics.outsideTrials;
              }
              if(a.status==Status::Converged){
                result=a.result;ok=inBox(result);
                if(stage==0){++c[FastCandidateConverged];c[Iterations]+=result.iterations;}
                if(!ok)++c[OutsideBox];
              }
            }
            if(stage==1||(stage==2&&!ok)){
              // Only for cells reached during recovery; cache face-fiber seeds.
              if(dim==3&&sampled.insert(e).second)cell.sample(5);
              result=BoundaryClosestPoint(cell,q,opt);ok=inBox(result);
              if(result.valid&&!ok)++c[OutsideBox];
            }
          }else if(stage==0)++c[InvalidCell];
          if(ok&&stage==1)++c[BoundaryCandidateConverged];
          if(ok&&stage==2)++c[ExpandedCandidateConverged];
          auto& v=reply[p];v.push_back(in.data[k]);v.push_back(ok?1.:0.);
          v.push_back(ok?result.distance:std::numeric_limits<double>::infinity());
          v.push_back(ok?result.fixed:0u);v.push_back(h);
        }
      }
      auto ret=ExchangeRecords(reply);
      if(ret.data.size()%5)throw std::runtime_error("ClosestPoint malformed reply");
      for(size_t k=0;k<ret.data.size();k+=5){
        const unsigned i=static_cast<unsigned>(ret.data[k]);if(i>=n)throw std::runtime_error("ClosestPoint invalid query index");
        auto& st=state[i];const double h=ret.data[k+4];if(std::isfinite(h))st.h=std::max(st.h,h);
        if(ret.data[k+1]!=1.)continue;
        const double d=ret.data[k+2];const unsigned fixed=static_cast<unsigned>(ret.data[k+3]);
        if(stage==0)st.fast=true;
        // Preserve previous minimum; on exact ties prefer a full-dimensional candidate.
        // Reject a zero candidate at a nonzero node BEFORE comparing candidates.
        if(d>0.&&std::isfinite(d)&&(d<st.best||(d==st.best&&fixed<st.fixed))){st.best=d;st.fixed=fixed;st.stage=stage;}
      }
    };
    exchangeStage(0);
    unsigned long long need=0,globalNeed=0;
    for(unsigned i=0;i<n;++i){
      const auto& q=queries[off+i];auto& st=state[i];
      if(original(q.dof)==0.){++c[Zero];continue;}
      // A zero distance for a nonzero node is not a usable fast result.
      st.fast=st.fast&&std::isfinite(st.best);
      if(st.fast)++c[FastNodes];else ++need;
    }
    MPI_Allreduce(&need,&globalNeed,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    if(globalNeed){
      exchangeStage(1);
      // A stratum minimum is not necessarily the global minimum. Try new
      // cells even if boundary recovery found a feasible shorter distance.
      for(unsigned i=0;i<n;++i)if(!state[i].fast&&original(queries[off+i].dof)!=0.&&expand)extra[i]=expand(queries[off+i]);
      exchangeStage(2);
    }
    for(unsigned i=0;i<n;++i){
      const auto& q=queries[off+i];const auto& st=state[i];const double g=original(q.dof),backup=std::abs(distance(q.dof));
      if(g==0.)continue;
      if(!st.attempted){++c[NoSeed];continue;}
      if(!std::isfinite(st.best)){
        ++c[Failed];
        if(q.localCut)++c[FailedLocalCut];
        if(st.h>0.){if(backup<=3.*st.h)++c[FailedNear];else ++c[FailedFar];}else ++c[FailedUnknownScale];
        continue;
      }
      ++c[Converged];
      if(!st.fast){
        ++c[RecoveryNodes];if(st.stage==2)++c[RecoveredExpanded];
        if(st.fixed==0)++c[RecoveredInterior];else if(st.fixed==dim)++c[RecoveredVertex];else if(dim==3&&st.fixed==1)++c[RecoveredFace];else ++c[RecoveredEdge];
      }
      if(AcceptDistance(st.best,backup,g)){
        updates.emplace_back(q.dof,g>0.?st.best:-st.best);++c[Improved];if(!st.fast)++c[RecoveryImproved];
      }else ++c[NoImprovement];
    }
  }
  for(const auto& u:updates)distance.set(u.first,u.second);
  distance.close();
  MPI_Allreduce(c,global,NCOUNTERS,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  double elapsed=MPI_Wtime()-start,seconds=0.;MPI_Allreduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(rank==0){
    const auto eligible=global[Queries]-global[NoSeed]-global[Zero];
    const double percent=eligible?100.*global[Converged]/eligible:0.;
    std::cout<<"[ClosestPointReinit] queries="<<global[Queries]<<" attempted_queries="<<eligible
      <<" converged="<<global[Converged]<<" convergence_percent="<<percent<<" improved="<<global[Improved]
      <<" fallback_no_improvement="<<global[NoImprovement]<<" fallback_not_converged="<<global[Failed]
      <<" fallback_no_seed="<<global[NoSeed]<<" exact_zero_nodes="<<global[Zero]
      <<" candidate_attempts="<<global[Attempts]<<" invalid_seed_attempts="<<global[InvalidSeed]
      <<" converged_attempts="<<global[FastCandidateConverged]<<" outside_box="<<global[OutsideBox]
      <<" unsupported_or_invalid_cell="<<global[InvalidCell]
      <<" avg_converged_iterations="<<(global[FastCandidateConverged]?double(global[Iterations])/global[FastCandidateConverged]:0.)<<" seconds="<<seconds<<std::endl;
    std::cout<<"[ClosestPointRecovery] fast_converged="<<global[FastNodes]<<" recovered="<<global[RecoveryNodes]
      <<" recovery_improved="<<global[RecoveryImproved]<<" recovered_interior="<<global[RecoveredInterior]
      <<" recovered_on_face="<<global[RecoveredFace]<<" recovered_on_edge="<<global[RecoveredEdge]
      <<" recovered_on_vertex="<<global[RecoveredVertex]<<" recovered_additional_element="<<global[RecoveredExpanded]
      <<" boundary_attempts="<<global[BoundaryAttempts]<<" boundary_candidates="<<global[BoundaryCandidateConverged]
      <<" expanded_attempts="<<global[ExpandedAttempts]<<" expanded_candidates="<<global[ExpandedCandidateConverged]<<std::endl;
    std::cout<<"[ClosestPointFastFailures] failed_with_outside_reference_trials="<<global[FailOutsideReference]
      <<" failed_line_search_with_outside_trials="<<global[FailFinalOutside]
      <<" outside_reference_trials="<<global[OutsideReferenceTrials]<<" failed_gradient="<<global[FailGradient]
      <<" failed_nonfinite="<<global[FailNonfinite]<<" failed_second_order="<<global[FailSecondOrder]
      <<" failed_iteration_limit="<<global[FailLimit]<<" failed_singular="<<global[FailSingular]
      <<" failed_line_search="<<global[FailLineSearch]<<std::endl;
    std::cout<<"[ClosestPointRemainingFailures] failed_locally_sampled_cut_node="<<global[FailedLocalCut]
      <<" failed_marker_distance_le_3h="<<global[FailedNear]<<" failed_marker_distance_gt_3h="<<global[FailedFar]
      <<" failed_unknown_scale="<<global[FailedUnknownScale]<<std::endl;
  }
}
} // namespace closest_point_reinit
