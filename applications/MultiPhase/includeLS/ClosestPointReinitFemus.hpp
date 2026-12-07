#pragma once
#include "ClosestPointMarkerNewton.hpp"
#include "MultiLevelSolution.hpp"
#include "Fem.hpp"
#include <mpi.h>
#include <climits>
#include <map>
#include <memory>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace closest_point_reinit {
struct Seed { unsigned element; Point marker; };
struct Query { unsigned dof; Point point; std::vector<Seed> seeds; };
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

// All ranks call collectively, with local owned finest-level queries.
// Initial raw nearest-marker distance is already in 'distance'. No normal
// projection, extra sampling, or writes to the original Q2 field here.
inline void Polish(femus::Mesh& mesh,femus::NumericVector& original,
    femus::NumericVector& distance,const std::vector<Query>& queries,
    const std::vector<double>& lo={},const std::vector<double>& hi={}) {
  const double start=MPI_Wtime();
  const unsigned dim=mesh.GetDimension(),rank=mesh.processor_id();
  int size=0; MPI_Comm_size(MPI_COMM_WORLD,&size);
  if((dim!=2&&dim!=3)||lo.empty()!=hi.empty()||(!lo.empty()&&(lo.size()<dim||hi.size()<dim)))
    throw std::runtime_error("ClosestPoint invalid dimension/bounds");
  if(!lo.empty())for(unsigned d=0;d<dim;++d)if(!(std::isfinite(lo[d])&&std::isfinite(hi[d])&&lo[d]<hi[d]))throw std::runtime_error("ClosestPoint invalid bounds");
  femus::Fem fem(10u,dim); Options opt; opt.maxIterations=50;
  // Cache only cells actually requested by the marker-based searches.
  std::map<unsigned,std::unique_ptr<Cell>> cells;
  // queries, converged queries, accepted, no improvement, failed, no seed,
  // original-zero, candidate attempts, invalid seeds, converged attempts,
  // rejected outside physical box, unsupported cells, Newton iterations.
  unsigned long long c[13]={},global[13]={}; c[0]=queries.size();
  std::vector<std::pair<unsigned,double>> updates;
  unsigned long long local=queries.size(),maximum=0;
  MPI_Allreduce(&local,&maximum,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
  const unsigned batch=2048;
  for(unsigned long long off=0;off<maximum;off+=batch) {
    const unsigned n=off<local?static_cast<unsigned>(std::min<unsigned long long>(batch,local-off)):0;
    std::vector<std::vector<double>> out(size);
    std::vector<double> best(n,std::numeric_limits<double>::infinity());
    std::vector<unsigned char> converged(n,0),attempted(n,0);
    for(unsigned i=0;i<n;++i) {
      const auto& q=queries[off+i];
      if(original(q.dof)==0.) {++c[6]; continue;}
      for(const auto& seed:q.seeds) {
        // _elementOffset stores global active-leaf element numbers by rank.
        const auto& offsets=mesh._elementOffset;
        auto it=std::upper_bound(offsets.begin(),offsets.end(),seed.element);
        if(it==offsets.begin()||it==offsets.end()) throw std::runtime_error("ClosestPoint invalid marker parent element");
        unsigned owner=static_cast<unsigned>(it-offsets.begin()-1);
        if(owner>=static_cast<unsigned>(size))throw std::runtime_error("ClosestPoint invalid element owner");
        auto& v=out[owner]; v.push_back(i); v.push_back(seed.element);
        for(unsigned d=0;d<3;++d)v.push_back(q.point[d]);
        for(unsigned d=0;d<3;++d)v.push_back(seed.marker[d]);
        attempted[i]=1;
      }
      if(!attempted[i])++c[5];
    }
    auto in=ExchangeRecords(out);
    std::vector<std::vector<double>> reply(size);
    for(int p=0;p<size;++p) {
      if(in.count[p]%8)throw std::runtime_error("ClosestPoint malformed query");
      for(int k=in.disp[p];k<in.disp[p]+in.count[p];k+=8) {
        unsigned e=static_cast<unsigned>(in.data[k+1]);
        if(e<mesh._elementOffset[rank]||e>=mesh._elementOffset[rank+1])throw std::runtime_error("ClosestPoint query delivered to wrong owner");
        Point q{{0,0,0}},marker{{0,0,0}};
        for(unsigned d=0;d<3;++d){q[d]=in.data[k+2+d];marker[d]=in.data[k+5+d];}
        ++c[7];
        auto it=cells.find(e);
        if(it==cells.end()) {
          // Invalid/degenerate cell is a failed candidate, not a phase change.
          std::unique_ptr<Cell> cell;
          try {cell=BuildCell(mesh,e,original,fem);}catch(const std::invalid_argument&){}
          it=cells.emplace(e,std::move(cell)).first;
        }
        Attempt a;
        if(it->second)a=PolishMarker(*it->second,q,marker,opt);else ++c[11];
        bool ok=a.status==Status::Converged;
        if(a.status==Status::InvalidSeed)++c[8];
        if(ok){++c[9];c[12]+=a.result.iterations;}
        if(ok&&!lo.empty())for(unsigned d=0;d<dim;++d){double tol=128.*std::numeric_limits<double>::epsilon()*std::max({std::abs(lo[d]),std::abs(hi[d]),hi[d]-lo[d]});if(a.result.x[d]<lo[d]-tol||a.result.x[d]>hi[d]+tol){ok=false;++c[10];break;}}
        auto& v=reply[p];v.push_back(in.data[k]);v.push_back(ok?1.:0.);v.push_back(ok?a.result.distance:std::numeric_limits<double>::infinity());
      }
    }
    auto ret=ExchangeRecords(reply);
    if(ret.data.size()%3)throw std::runtime_error("ClosestPoint malformed reply");
    for(size_t k=0;k<ret.data.size();k+=3){unsigned i=static_cast<unsigned>(ret.data[k]);if(i>=n)throw std::runtime_error("ClosestPoint invalid query index");if(ret.data[k+1]==1.){converged[i]=1;best[i]=std::min(best[i],ret.data[k+2]);}}
    for(unsigned i=0;i<n;++i){
      const auto& q=queries[off+i];const double g=original(q.dof);
      if(g==0.||!attempted[i])continue;
      if(!converged[i]){++c[4];continue;}
      ++c[1];
      if(AcceptDistance(best[i],std::abs(distance(q.dof)),g)){
        updates.emplace_back(q.dof,g>0.?best[i]:-best[i]);++c[2];
      }else ++c[3];
    }
  }
  for(const auto& u:updates)distance.set(u.first,u.second);
  distance.close();
  MPI_Allreduce(c,global,13,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  const double elapsed=MPI_Wtime()-start;double seconds=0.;MPI_Allreduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(rank==0){
    const auto eligible=global[0]-global[5]-global[6];
    const double percent=eligible?100.*global[1]/eligible:0.;
    std::cout<<"[ClosestPointReinit] queries="<<global[0]<<" attempted_queries="<<eligible
      <<" converged="<<global[1]<<" convergence_percent="<<percent
      <<" improved="<<global[2]<<" fallback_no_improvement="<<global[3]
      <<" fallback_not_converged="<<global[4]<<" fallback_no_seed="<<global[5]
      <<" exact_zero_nodes="<<global[6]<<" candidate_attempts="<<global[7]
      <<" invalid_seed_attempts="<<global[8]<<" converged_attempts="<<global[9]
      <<" outside_box="<<global[10]<<" unsupported_or_invalid_cell="<<global[11]
      <<" avg_converged_iterations="<<(global[9]?double(global[12])/global[9]:0.)
      <<" seconds="<<seconds<<std::endl;
  }
}
} // namespace closest_point_reinit
