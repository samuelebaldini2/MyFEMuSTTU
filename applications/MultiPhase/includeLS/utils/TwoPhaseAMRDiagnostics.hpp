#pragma once

// Diagnostic only: evaluate the native Q2 AMR prolongator on a scratch PETSc
// vector. Never write to Psi, its masters, its slaves, or the reinit field.
#include "../EnrichedReinit.hpp"
#include "TwoPhaseTransport.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace amr_diagnostics {
using namespace femus;
namespace q = enriched_reinit::q1_detail;

inline bool Opposite(const double a, const double b) {
  return (a < 0. && b > 0.) || (a > 0. && b < 0.);
}

inline unsigned WallMask(const std::vector<MyVector<double>>& X, const unsigned i,
                         const std::vector<double>& lo, const std::vector<double>& hi) {
  unsigned mask = 0;
  for(unsigned d = 0; d < X.size(); ++d) {
    const double tol = 128.*std::numeric_limits<double>::epsilon()*
      std::max({std::abs(lo[d]),std::abs(hi[d]),hi[d]-lo[d]});
    if(std::abs(X[d][i]-lo[d]) <= tol) mask |= 1u<<(2*d);
    if(std::abs(X[d][i]-hi[d]) <= tol) mask |= 1u<<(2*d+1);
  }
  return mask;
}

class Audit {
  std::string prefix_;
  std::ofstream out_;

  void Open(const unsigned rank) {
    if(out_.is_open()) return;
    out_.open(prefix_+"_rank"+std::to_string(rank)+".tsv",std::ios::trunc);
    if(!out_) { std::cerr << "Cannot open AMR diagnostic file on rank " << rank << std::endl; MPI_Abort(MPI_COMM_WORLD,1); }
    out_ << "step\tstage\tfield\trank\tmeshLevel\tdof\thanging\twallMask\tx\ty\tz\tstored\tconstrained\tinterpolated\tconstraintError\tidentityError\tconstrainedIdentityError\tconstraintOpposite\tidentityOpposite\tsourceRank\tsourceElement\tsourceElementLevel\tmasters_id:coefficient:value\n";
    out_ << std::scientific << std::setprecision(17);
  }

public:
  explicit Audit(const std::string& prefix):prefix_(prefix) {}

  // bbox != nullptr requests the additional identity test on the actual Psi
  // field. For temporary distance/multiplier vectors pass nullptr.
  void Check(MultiLevelSolution& sol, const std::string& name, NumericVector& field,
             const unsigned level, const std::vector<double>& lo,
             const std::vector<double>& hi, const unsigned step, const char* stage,
             const char* fieldKind, BBoxToIel* bbox = nullptr) {
    Mesh& mesh = *sol.GetMultilevelMesh()->GetLevel(level);
    const unsigned rank = mesh.processor_id(), dim = mesh.GetDimension();
    const unsigned type = sol.GetSolutionType(name.c_str());
    const q::Layout layout(mesh,type);
    q::collectiveRequire(type==2 && (dim==2 || dim==3) && lo.size()>=dim && hi.size()>=dim &&
      field.first_local_index()==layout.first && field.last_local_index()==layout.last,
      "AMR audit requires the native Q2 field and ownership layout");
    if(bbox) q::collectiveRequire(&field==sol.GetLevel(level)->_Sol[sol.GetIndex(name.c_str())],
      "Identity audit must use the actual solution field");

    // Constraints uses the flattened master -> slave map and validates P*1=1
    // and P^2=P. MatMult communicates remote masters through PETSc.
    const q::Constraints constraints(layout);
    q::VecOwner x,y;
    PetscCallAbort(PETSC_COMM_WORLD,MatCreateVecs(constraints.P.v,&x.v,&y.v));
    q::toPetsc(field,x.v,layout);
    PetscCallAbort(PETSC_COMM_WORLD,MatMult(constraints.P.v,x.v,y.v));
    std::vector<double> constrained(layout.n());
    const PetscScalar* py = nullptr;
    PetscCallAbort(PETSC_COMM_WORLD,VecGetArrayRead(y.v,&py));
    for(unsigned i=layout.first;i<layout.last;++i) constrained[i-layout.first]=PetscRealPart(py[i-layout.first]);
    PetscCallAbort(PETSC_COMM_WORLD,VecRestoreArrayRead(y.v,&py));

    std::vector<unsigned char> hanging(layout.n(),0);
    for(const PetscInt s:constraints.slaves) hanging[static_cast<unsigned>(s)-layout.first]=1;
    std::vector<MyVector<double>> X;
    GetAllSolutionPoints(sol,name,level,X);
    bool valid = X.size()==dim;
    for(const auto& v:X) valid=valid && v.begin()==layout.first && v.end()==layout.last;
    q::collectiveRequire(valid,"AMR audit coordinate layout mismatch");

    double scale=0.;
    for(unsigned i=layout.first;i<layout.last;++i) {
      const double a=field(i), b=constrained[i-layout.first];
      valid=valid && std::isfinite(a) && std::isfinite(b);
      if(std::isfinite(a) && std::isfinite(b)) scale=std::max({scale,std::abs(a),std::abs(b)});
    }
    q::collectiveRequire(valid,"Nonfinite AMR audit field");
    scale=q::globalMax(scale);
    const double tol=std::max(1.e-12*scale,std::numeric_limits<double>::min());

    LevelMarkers data;
    InterpolationSourceTrace trace;
    if(bbox) {
      // Coordinates are scratch storage. Do not advect them or modify the field.
      auto query=X;
      bool admissible=true;
      for(unsigned i=layout.first;i<layout.last;++i) admissible=CheckPointBoundingBox(query,i,lo,hi) && admissible;
      q::collectiveRequire(admissible,"Identity audit node outside domain box");
      InterpolateSolution(data,sol,*bbox,query,{name},level,1.,&trace);
      q::collectiveRequire(data.GetPointInsideDomain().size()==static_cast<size_t>(layout.n()) &&
        trace.source.size()==static_cast<size_t>(layout.n()),"Identity audit result layout mismatch");
    }

    // Count owned nodes exactly once. A wall corner may carry several mask bits.
    enum Count { Slaves,WallSlaves,Bad,WallBad,Opp,WallOpp,IdentityBad,IdentityOpp,Missing,CountN };
    enum Max { Defect,WallDefect,InteriorDefect,IndependentDefect,Identity,IdentitySlave,IdentityMaster,
               IdentityWall,IdentityInterior,ConstraintIdentity,MaxN };
    unsigned long long counts[CountN]={}, globalCounts[CountN]={};
    double maxima[MaxN]={}, globalMaxima[MaxN]={};
    double sumSquares=0., globalSquares=0.;
    const double nan=std::numeric_limits<double>::quiet_NaN();
    struct Record {
      unsigned i, mask;
      double a,b,c,e1,e2,e3;
      bool missing;
      std::vector<std::pair<PetscInt,double>> masters;
    };
    std::vector<Record> records;
    std::set<PetscInt> masterSet;
    for(unsigned i=layout.first;i<layout.last;++i) {
      const unsigned k=i-layout.first, mask=WallMask(X,i,lo,hi);
      const bool slave=hanging[k];
      const double a=field(i), b=constrained[k], e1=std::abs(a-b);
      if(slave) {
        ++counts[Slaves]; if(mask) ++counts[WallSlaves];
        maxima[Defect]=std::max(maxima[Defect],e1);
        maxima[mask?WallDefect:InteriorDefect]=std::max(maxima[mask?WallDefect:InteriorDefect],e1);
        sumSquares+=e1*e1;
        if(e1>tol) { ++counts[Bad]; if(mask) ++counts[WallBad]; }
        if(Opposite(a,b)) { ++counts[Opp]; if(mask) ++counts[WallOpp]; }
      } else maxima[IndependentDefect]=std::max(maxima[IndependentDefect],e1);
      double c=nan,e2=nan,e3=nan;
      bool missing=false;
      if(bbox) {
        if(data.GetPointInsideDomain()[k]) c=data.GetFields()[0][i];
        missing=!std::isfinite(c);
        if(missing) ++counts[Missing];
        else {
          e2=std::abs(a-c); e3=std::abs(b-c);
          maxima[Identity]=std::max(maxima[Identity],e2);
          maxima[slave?IdentitySlave:IdentityMaster]=std::max(maxima[slave?IdentitySlave:IdentityMaster],e2);
          maxima[mask?IdentityWall:IdentityInterior]=std::max(maxima[mask?IdentityWall:IdentityInterior],e2);
          maxima[ConstraintIdentity]=std::max(maxima[ConstraintIdentity],e3);
          if(e2>tol) ++counts[IdentityBad];
          if(Opposite(a,c)) ++counts[IdentityOpp];
        }
      }
      if(e1<=tol && !Opposite(a,b) && !missing && (!bbox || (e2<=tol && e3<=tol && !Opposite(a,c) && !Opposite(b,c)))) continue;
      Record r={i,mask,a,b,c,e1,e2,e3,missing,{}};
      if(slave) {
        PetscInt n=0,row=static_cast<PetscInt>(i);
        const PetscInt* cols=nullptr; const PetscScalar* vals=nullptr;
        PetscCallAbort(PETSC_COMM_WORLD,MatGetRow(constraints.P.v,row,&n,&cols,&vals));
        for(PetscInt j=0;j<n;++j) {
          const double v=PetscRealPart(vals[j]);
          if(v!=0.) { r.masters.emplace_back(cols[j],v); masterSet.insert(cols[j]); }
        }
        PetscCallAbort(PETSC_COMM_WORLD,MatRestoreRow(constraints.P.v,row,&n,&cols,&vals));
      }
      records.push_back(std::move(r));
    }

    // Fetch exactly the master entries needed for significant local records,
    // including nonlocal masters. Every rank participates, even with zero rows.
    std::vector<PetscInt> ids(masterSet.begin(),masterSet.end());
    std::vector<double> masterValues(ids.size());
    if(q::globalSum(ids.size())) {
      q::VecOwner local;
      IS indices=nullptr; VecScatter scatter=nullptr;
      const PetscInt n=static_cast<PetscInt>(ids.size());
      PetscCallAbort(PETSC_COMM_WORLD,VecCreateSeq(PETSC_COMM_SELF,n,&local.v));
      PetscCallAbort(PETSC_COMM_WORLD,ISCreateGeneral(PETSC_COMM_SELF,n,ids.data(),PETSC_COPY_VALUES,&indices));
      PetscCallAbort(PETSC_COMM_WORLD,VecScatterCreate(x.v,indices,local.v,nullptr,&scatter));
      PetscCallAbort(PETSC_COMM_WORLD,VecScatterBegin(scatter,x.v,local.v,INSERT_VALUES,SCATTER_FORWARD));
      PetscCallAbort(PETSC_COMM_WORLD,VecScatterEnd(scatter,x.v,local.v,INSERT_VALUES,SCATTER_FORWARD));
      const PetscScalar* a=nullptr;
      PetscCallAbort(PETSC_COMM_WORLD,VecGetArrayRead(local.v,&a));
      for(PetscInt j=0;j<n;++j) masterValues[j]=PetscRealPart(a[j]);
      PetscCallAbort(PETSC_COMM_WORLD,VecRestoreArrayRead(local.v,&a));
      PetscCallAbort(PETSC_COMM_WORLD,VecScatterDestroy(&scatter));
      PetscCallAbort(PETSC_COMM_WORLD,ISDestroy(&indices));
    }
    Open(rank);
    for(const auto& r:records) {
      const unsigned k=r.i-layout.first;
      out_ << step << '\t' << stage << '\t' << fieldKind << '\t' << rank << '\t' << level << '\t' << r.i << '\t' << unsigned(hanging[k]) << '\t' << r.mask;
      for(unsigned d=0;d<3;++d) out_ << '\t' << (d<dim?X[d][r.i]:nan);
      out_ << '\t' << r.a << '\t' << r.b << '\t' << r.c << '\t' << r.e1 << '\t' << r.e2 << '\t' << r.e3
           << '\t' << Opposite(r.a,r.b) << '\t' << Opposite(r.a,r.c);
      for(unsigned j=0;j<3;++j) {
        out_ << '\t';
        if(bbox && !r.missing && trace.source[k][j]!=std::numeric_limits<unsigned>::max()) out_ << trace.source[k][j];
        else out_ << -1;
      }
      out_ << '\t';
      bool first=true;
      for(const auto& m:r.masters) {
        if(!first) out_ << ',';
        first=false;
        const auto pos=std::lower_bound(ids.begin(),ids.end(),m.first)-ids.begin();
        out_ << m.first << ':' << m.second << ':' << masterValues[pos];
      }
      out_ << '\n';
    }
    out_.flush();
    if(!out_) { std::cerr << "AMR diagnostic write failure on rank " << rank << std::endl; MPI_Abort(MPI_COMM_WORLD,1); }
    MPI_Allreduce(counts,globalCounts,CountN,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(maxima,globalMaxima,MaxN,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(&sumSquares,&globalSquares,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    const unsigned long long duplicates=bbox?q::globalSum(data.GetDuplicateCount()):0;
    const double duplicateError=bbox?q::globalMax(data.GetDuplicateDifference()[0]):0.;
    if(!rank) {
      const auto flags=std::cout.flags(); const auto prec=std::cout.precision();
      std::cout << std::scientific << std::setprecision(12)
        << "AMR CONSISTENCY: step=" << step << ", stage=" << stage << ", field=" << fieldKind
        << ", hanging=" << globalCounts[Slaves] << ", wall hanging=" << globalCounts[WallSlaves]
        << ", inconsistent=" << globalCounts[Bad] << ", wall inconsistent=" << globalCounts[WallBad]
        << ", max defect=" << globalMaxima[Defect]
        << ", rms defect=" << (globalCounts[Slaves]?std::sqrt(globalSquares/globalCounts[Slaves]):0.)
        << ", max wall defect=" << globalMaxima[WallDefect] << ", max interior defect=" << globalMaxima[InteriorDefect]
        << ", max independent defect=" << globalMaxima[IndependentDefect]
        << ", opposite sign=" << globalCounts[Opp] << ", wall opposite sign=" << globalCounts[WallOpp]
        << ", tolerance=" << tol << std::endl;
      if(bbox) std::cout << "AMR IDENTITY: step=" << step << ", stage=" << stage
        << ", max stored/interpolated=" << globalMaxima[Identity]
        << ", max hanging=" << globalMaxima[IdentitySlave] << ", max independent=" << globalMaxima[IdentityMaster]
        << ", max wall=" << globalMaxima[IdentityWall] << ", max interior=" << globalMaxima[IdentityInterior]
        << ", max constrained/interpolated=" << globalMaxima[ConstraintIdentity]
        << ", inconsistent=" << globalCounts[IdentityBad] << ", opposite sign=" << globalCounts[IdentityOpp]
        << ", missing/nonfinite=" << globalCounts[Missing] << ", duplicate returns=" << duplicates
        << ", max duplicate field difference=" << duplicateError << std::endl;
      std::cout.flags(flags); std::cout.precision(prec);
    }
  }
};
} // namespace amr_diagnostics
