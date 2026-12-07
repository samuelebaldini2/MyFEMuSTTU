#pragma once

// Q1 enriched reinitialization for QUAD9/HEX27, including native AMR constraints.
// Drop-in replacement for applications/MultiPhase/includeLS/EnrichedReinit.hpp.
// enriched-nodal (alias q1): g_h * w_h evaluated at Q2 nodes.
// enriched-projection: same Q1 fit followed by the existing weighted Q2 projection.
// The geometric reconstruction, marker selection, and Newton settings are unchanged.
// Only the finest mesh (all active leaves) is used; no persistent fields are added.

#include <algorithm>
#include <array>
#include <map>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <petscksp.h>

#include "MultiLevelSolution.hpp"
#include "Solution.hpp"
#include "NumericVector.hpp"
#include "Fem.hpp"
#include "../includeLS/Reinit.hpp"

// Enriched reinitialization: only the finest-level Psi layout is used.
namespace enriched_reinit {

using namespace femus;

// Numerical parameters retained from the supplied header. alpha controls
// the Q1 fit; beta/interfaceWeight/bandWidth affect only the optional projection.
enum class ReinitMethod {
  Geometric,
  ClosestPoint,
  EnrichedNodal,
  EnrichedProjection
};

struct ReinitOptions {
  ReinitMethod method = ReinitMethod::Geometric;
  unsigned closestPointMarkerDensity = 1;
  const double alpha = 1.;
  const double beta = 1.;
  const double interfaceWeight = 100.;
  const double bandWidth = 1.;
};

inline const char* ReinitMethodName(ReinitMethod method) {
  switch(method) {
    case ReinitMethod::Geometric: return "geometric";
    case ReinitMethod::ClosestPoint: return "closest-point";
    case ReinitMethod::EnrichedNodal: return "enriched-nodal";
    case ReinitMethod::EnrichedProjection: return "enriched-projection";
  }
  return "unknown";
}

// Returns true when the existing command-line loop should continue.
// Advances i past the value for recognized reinitialization options.
inline bool ParseReinitOption(int argc, char** argv, int& i,
                             ReinitOptions& options) {
  if(std::string(argv[i]) == "--closest-point-marker-density") {
    if(i+1>=argc) throw std::invalid_argument("Missing --closest-point-marker-density value");
    const std::string value=argv[++i];
    if(value!="1" && value!="2" && value!="4")
      throw std::invalid_argument("--closest-point-marker-density must be 1, 2 or 4");
    options.closestPointMarkerDensity=static_cast<unsigned>(std::stoul(value));
    return true;
  }
  if(std::string(argv[i]) != "--reinit-method") return false;
  if(i + 1 >= argc)
    throw std::invalid_argument("Missing --reinit-method value");
  const std::string value = argv[++i];
  if(value == "geometric") options.method = ReinitMethod::Geometric;
  else if(value == "closest-point") options.method = ReinitMethod::ClosestPoint;
  else if(value == "enriched-nodal" || value == "q1") options.method = ReinitMethod::EnrichedNodal;
  else if(value == "enriched-projection") options.method = ReinitMethod::EnrichedProjection;
  else throw std::invalid_argument("Invalid reinitialization method: " + value);
  return true;
}


// RAII for the temporary PETSc objects. All ranks enter/leave collectively.
struct ReinitLinearSystem {
  Mat A=nullptr;
  Vec b=nullptr,w=nullptr,r=nullptr;
  KSP ksp=nullptr;
  ~ReinitLinearSystem() {
    if(ksp) KSPDestroy(&ksp);
    if(r) VecDestroy(&r);
    if(w) VecDestroy(&w);
    if(b) VecDestroy(&b);
    if(A) MatDestroy(&A);
  }
};

inline bool ReinitAllValid(int local) {
  int global=0;
  MPI_Allreduce(&local,&global,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  return global!=0;
}

struct ReinitMeshData {
  Mesh& mesh;
  const unsigned type, dim, rank, geom, nd, first, last, total;
  const MPI_Comm comm = PETSC_COMM_WORLD;
  Fem volumeFem;
  const elem_type* fe;

  ReinitMeshData(Mesh& m, unsigned st)
    : mesh(m), type(st), dim(m.GetDimension()), rank(m.processor_id()),
      geom(dim == 2 ? QUAD : HEX), nd(dim == 2 ? 9u : 27u),
      first(m._dofOffset[st][rank]), last(m._dofOffset[st][rank+1]),
      total(m._dofOffset[st].back()), volumeFem(10u, dim),
      fe(volumeFem.GetFiniteElement(geom, st)) {}
};

struct ReinitElementData {
  std::vector<PetscInt> ids;
  std::vector<std::vector<double>> X;
  std::vector<double> g, t;
  double h;
  ReinitElementData(const ReinitMeshData& m, unsigned e,
                    NumericVector& original, NumericVector& target)
    : ids(m.nd), X(m.dim, std::vector<double>(m.nd)), g(m.nd), t(m.nd), h(0.) {
    for(unsigned i=0; i<m.nd; ++i) {
      const unsigned id=m.mesh.GetSolutionDof(i,e,m.type);
      ids[i]=static_cast<PetscInt>(id);
      g[i]=original(id); t[i]=target(id);
      if(!std::isfinite(g[i]) || !std::isfinite(t[i]))
        throw std::runtime_error("Nonfinite reinitialization field");
      const unsigned xid=m.mesh.GetSolutionDof(i,e,2);
      for(unsigned d=0; d<m.dim; ++d) X[d][i]=(*m.mesh._topology->_Sol[d])(xid);
    }
    double measure=0.; std::vector<double> N, grad;
    for(unsigned q=0; q<m.fe->GetGaussPointNumber(); ++q) {
      double weight=0.; m.fe->Jacobian(X,q,weight,N,grad);
      if(!(weight>0.) || !std::isfinite(weight) || N.size()!=m.nd || grad.size()!=m.nd*m.dim)
        throw std::runtime_error("Invalid reinitialization volume quadrature");
      measure+=weight;
    }
    if(!(measure>0.) || !std::isfinite(measure)) throw std::runtime_error("Invalid element measure");
    h=std::pow(measure,1./m.dim);
  }
};

inline void InitReinitSystem(const ReinitMeshData& m, ReinitLinearSystem& p) {
  const PetscInt n=static_cast<PetscInt>(m.last-m.first), N=static_cast<PetscInt>(m.total);
  const PetscInt estimate=m.dim==2?25:125;
  PetscCallAbort(m.comm,MatCreateAIJ(m.comm,n,n,N,N,std::min(n,estimate),nullptr,
                      std::min(N-n,estimate),nullptr,&p.A));
  PetscCallAbort(m.comm,MatSetOption(p.A,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_FALSE));
  PetscCallAbort(m.comm,MatCreateVecs(p.A,&p.w,&p.b));
  PetscCallAbort(m.comm,VecDuplicate(p.b,&p.r));
  PetscCallAbort(m.comm,VecSet(p.b,0.));
  PetscInt first=0,last=0;
  PetscCallAbort(m.comm,VecGetOwnershipRange(p.w,&first,&last));
  if(!ReinitAllValid(first==static_cast<PetscInt>(m.first) && last==static_cast<PetscInt>(m.last)))
    throw std::runtime_error("Reinit PETSc/FEMuS ownership mismatch");
}

inline void AddReinitElement(const ReinitMeshData& m, ReinitLinearSystem& p,
                      const ReinitElementData& c, const std::vector<PetscScalar>& A,
                      const std::vector<PetscScalar>& b) {
  for(auto v:A) if(!std::isfinite(PetscRealPart(v))) throw std::runtime_error("Nonfinite reinit matrix");
  for(auto v:b) if(!std::isfinite(PetscRealPart(v))) throw std::runtime_error("Nonfinite reinit RHS");
  PetscCallAbort(m.comm,MatSetValues(p.A,m.nd,c.ids.data(),m.nd,c.ids.data(),A.data(),ADD_VALUES));
  PetscCallAbort(m.comm,VecSetValues(p.b,m.nd,c.ids.data(),b.data(),ADD_VALUES));
}

inline void CloseReinitSystem(const ReinitMeshData& m, ReinitLinearSystem& p) {
  PetscCallAbort(m.comm,MatAssemblyBegin(p.A,MAT_FINAL_ASSEMBLY));
  PetscCallAbort(m.comm,MatAssemblyEnd(p.A,MAT_FINAL_ASSEMBLY));
  PetscCallAbort(m.comm,VecAssemblyBegin(p.b));
  PetscCallAbort(m.comm,VecAssemblyEnd(p.b));
}

inline double ReinitRadius(const ReinitMeshData& m, const ReinitElementData& c,
                    const std::vector<double>& N, bool axisymmetric, double axisCoordinate) {
  if(!axisymmetric) return 1.;
  double r=0.; for(unsigned i=0;i<m.nd;++i) r+=(c.X[0][i]-axisCoordinate)*N[i];
  if(!std::isfinite(r) || r < -1.e-12) throw std::runtime_error("Invalid reinit radial coordinate");
  return std::max(0.,r);
}

// Optional second assembly: spatially weighted H1 projection of the Q3 product.
// The Q1 multiplier is evaluated exactly at Q2 nodes before this stage.
// This legacy projection stage does not impose Q2 hanging-node constraints.
// The original level set defines the weight; no cut-cell classification or
// surface integration is required. Both H1 terms receive the same weight.
inline void AssembleReinitProjection(const ReinitMeshData& m, NumericVector& original,
                              NumericVector& multiplier, const ReinitOptions& o,
                              bool axisymmetric, double axisCoordinate, ReinitLinearSystem& p) {
  const double start=MPI_Wtime();
  int ok=1;
  double localMin=std::numeric_limits<double>::max(), localMax=0.;
  unsigned long long localBand=0,localPoints=0;
  try {
    for(unsigned e=m.mesh._elementOffset[m.rank];e<m.mesh._elementOffset[m.rank+1];++e) {
      ReinitElementData c(m,e,original,multiplier);
      const double a=o.beta*c.h*c.h;
      double gScale=0.;
      for(double v:c.g) gScale=std::max(gScale,std::abs(v));
      std::vector<PetscScalar> A(m.nd*m.nd,0.), b(m.nd,0.);
      std::vector<double> N,grad,dg(m.dim),dw(m.dim),dp(m.dim);
      for(unsigned q=0;q<m.fe->GetGaussPointNumber();++q) {
        double weight=0.; m.fe->Jacobian(c.X,q,weight,N,grad);
        weight*=ReinitRadius(m,c,N,axisymmetric,axisCoordinate);
        double g=0.,w=0.; std::fill(dg.begin(),dg.end(),0.); std::fill(dw.begin(),dw.end(),0.);
        for(unsigned i=0;i<m.nd;++i) {
          g+=c.g[i]*N[i]; w+=c.t[i]*N[i];
          for(unsigned k=0;k<m.dim;++k) { dg[k]+=c.g[i]*grad[i*m.dim+k]; dw[k]+=c.t[i]*grad[i*m.dim+k]; }
        }
        double gradNorm=0.;
        for(unsigned k=0;k<m.dim;++k) {
          dp[k]=w*dg[k]+g*dw[k];
          gradNorm=std::hypot(gradNorm,dg[k]);
        }
        const double scale=o.bandWidth*std::max(c.h*gradNorm,1.e-12*gScale);
        if(!std::isfinite(g)||!std::isfinite(scale)) throw std::runtime_error("Nonfinite reinit interface weight input");
        // If g is identically zero on an element, no distance proxy is defined.
        // Treat it as zero distance rather than dividing by zero.
        const double s=scale>0.?g/scale:0.;
        const double rho=1.+o.interfaceWeight*std::exp(-s*s);
        weight*=rho;
        localMin=std::min(localMin,rho); localMax=std::max(localMax,rho);
        ++localPoints;
        if(std::abs(s)<=1.) ++localBand;
        for(unsigned i=0;i<m.nd;++i) {
          double v=g*w*N[i];
          for(unsigned k=0;k<m.dim;++k) v+=a*dp[k]*grad[i*m.dim+k];
          b[i]+=weight*v;
          for(unsigned j=0;j<m.nd;++j) {
            double z=N[i]*N[j];
            for(unsigned k=0;k<m.dim;++k) z+=a*grad[i*m.dim+k]*grad[j*m.dim+k];
            A[i*m.nd+j]+=weight*z;
          }
        }
      }
      AddReinitElement(m,p,c,A,b);
    }
  } catch(const std::exception& e) { ok=0; std::cerr<<"[Reinit rank "<<m.rank<<"] "<<e.what()<<'\n'; }
  if(!ReinitAllValid(ok)) throw std::runtime_error("Weighted H1 projection assembly failed");
  CloseReinitSystem(m,p);
  double minWeight=0.,maxWeight=0.,seconds=0.,elapsed=MPI_Wtime()-start;
  unsigned long long band=0,points=0;
  MPI_Allreduce(&localMin,&minWeight,1,MPI_DOUBLE,MPI_MIN,m.comm);
  MPI_Allreduce(&localMax,&maxWeight,1,MPI_DOUBLE,MPI_MAX,m.comm);
  MPI_Allreduce(&localBand,&band,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,m.comm);
  MPI_Allreduce(&localPoints,&points,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,m.comm);
  MPI_Allreduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,m.comm);
  if(m.rank==0) {
    std::ostringstream out;
    out<<std::scientific<<std::setprecision(8)
       <<"[ReinitWeightedH1] interface_weight="<<o.interfaceWeight
       <<" band_width_h="<<o.bandWidth
       <<" min_weight="<<minWeight<<" max_weight="<<maxWeight
       <<" band_points="<<band<<" total_points="<<points
       <<" assembly_seconds="<<seconds<<'\n';
    std::cout<<out.str()<<std::flush;
  }
}

// Direct MUMPS is the reference solver; independent PETSc prefixes allow
// switching either stage to an iterative solver without touching NS options.
inline void SolveReinitSystem(const ReinitMeshData& m, ReinitLinearSystem& p,
                       const char* prefix, NumericVector& result) {
  PetscCallAbort(m.comm,MatGetDiagonal(p.A,p.r));
  PetscReal minDiag=0.; PetscCallAbort(m.comm,VecMin(p.r,nullptr,&minDiag));
  if(!(minDiag>0.) || !std::isfinite(minDiag)) throw std::runtime_error("Degenerate reinit matrix");
  PetscCallAbort(m.comm,MatSetOption(p.A,MAT_SYMMETRIC,PETSC_TRUE));
  PetscCallAbort(m.comm,KSPCreate(m.comm,&p.ksp));
  PetscCallAbort(m.comm,KSPSetOptionsPrefix(p.ksp,prefix));
  PetscCallAbort(m.comm,KSPSetOperators(p.ksp,p.A,p.A));
  PetscCallAbort(m.comm,KSPSetType(p.ksp,KSPPREONLY));
  PC pc=nullptr; PetscCallAbort(m.comm,KSPGetPC(p.ksp,&pc));
  PetscCallAbort(m.comm,PCSetType(pc,PCLU));
  PetscCallAbort(m.comm,PCFactorSetMatSolverType(pc,MATSOLVERMUMPS));
  PetscCallAbort(m.comm,KSPSetTolerances(p.ksp,1.e-10,1.e-14,PETSC_DEFAULT,2000));
  PetscCallAbort(m.comm,KSPSetFromOptions(p.ksp));
  PetscCallAbort(m.comm,KSPSolve(p.ksp,p.b,p.w));
  KSPConvergedReason reason; PetscInt iterations=0;
  PetscCallAbort(m.comm,KSPGetConvergedReason(p.ksp,&reason));
  PetscCallAbort(m.comm,KSPGetIterationNumber(p.ksp,&iterations));
  PetscCallAbort(m.comm,MatMult(p.A,p.w,p.r));
  PetscCallAbort(m.comm,VecAXPY(p.r,-1.,p.b));
  PetscReal rn=0.,bn=0.;
  PetscCallAbort(m.comm,VecNorm(p.r,NORM_2,&rn));
  PetscCallAbort(m.comm,VecNorm(p.b,NORM_2,&bn));
  const double residual=rn/std::max(static_cast<double>(bn),1.e-30);
  if(m.rank==0) { std::ostringstream report; report<<std::scientific<<std::setprecision(16); report<<"[ReinitSolve] "<<prefix<<" reason="<<reason
    <<" iterations="<<iterations<<" relative_residual="<<residual<<'\n'; std::cout<<report.str(); }
  if(reason<=0 || !std::isfinite(residual) || residual>1.e-8)
    throw std::runtime_error("Reinit linear residual limit");
  const PetscScalar* values=nullptr;
  PetscCallAbort(m.comm,VecGetArrayRead(p.w,&values));
  int ok=1;
  for(unsigned i=m.first;i<m.last;++i) {
    const double v=PetscRealPart(values[i-m.first]);
    if(!std::isfinite(v)) ok=0;
    result.set(i,std::isfinite(v)?v:0.);
  }
  PetscCallAbort(m.comm,VecRestoreArrayRead(p.w,&values));
  result.close();
  if(!ReinitAllValid(ok)) throw std::runtime_error("Nonfinite reinit solution");
}

// Q1 multiplier implementation, adapted from the native ex48 benchmark.
namespace q1_detail {
template<unsigned Dim> struct ElementTraits {
  static constexpr unsigned nq1 = 1u << Dim;
  static constexpr unsigned nq2 = Dim == 2 ? 9u : 27u;
  static constexpr GeomElType geom = Dim == 2 ? QUAD : HEX;
};
template<unsigned Dim> constexpr unsigned ElementTraits<Dim>::nq1;
template<unsigned Dim> constexpr unsigned ElementTraits<Dim>::nq2;
template<unsigned Dim> constexpr GeomElType ElementTraits<Dim>::geom;
constexpr double floorW=1.e-6;
#define ENRICHED_Q1_PETSC_CALL(call) PetscCallAbort(PETSC_COMM_WORLD,(call))
inline void require(bool ok,const char* message) {
  if(!ok) throw std::runtime_error(message);
}
inline void collectiveRequire(bool ok,const char* message) {
  if(!ReinitAllValid(ok)) throw std::runtime_error(message);
}
inline double globalMax(double x) {
  double v=0.; MPI_Allreduce(&x,&v,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD); return v;
}
inline unsigned long long globalSum(unsigned long long x) {
  unsigned long long v=0; MPI_Allreduce(&x,&v,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD); return v;
}

template<unsigned Dim> using Transfer=std::array<std::array<double,(1u<<Dim)>,(Dim==2?9u:27u)>;
// Q1 basis and physical gradients reconstructed exactly through Q2 basis.
template<unsigned Dim,class Scalar,class Array>
void accumulate(const Transfer<Dim>& T,const Array& g,const Array& d,
                const double* N,const double* D,double weight,double h2,
                std::array<Scalar,(1u<<Dim)*(1u<<Dim)>& K,
                std::array<Scalar,(1u<<Dim)>& f) {
  static_assert(Dim==2||Dim==3,"QUAD9/HEX27 only");
  constexpr unsigned n1=1u<<Dim,n2=Dim==2?9u:27u;
  double gv=0.,dv=0.;double dg[Dim]={},dd[Dim]={};
  double L[n1]={},DL[n1][Dim]={};
  for(unsigned i=0;i<n2;++i){
    gv+=N[i]*g[i];dv+=N[i]*d[i];
    for(unsigned k=0;k<Dim;++k){dg[k]+=D[Dim*i+k]*g[i];dd[k]+=D[Dim*i+k]*d[i];}
    for(unsigned j=0;j<n1;++j){L[j]+=T[i][j]*N[i];for(unsigned k=0;k<Dim;++k)DL[j][k]+=T[i][j]*D[Dim*i+k];}
  }
  double B[n1],DB[n1][Dim];
  for(unsigned j=0;j<n1;++j){B[j]=gv*L[j];for(unsigned k=0;k<Dim;++k)DB[j][k]=dg[k]*L[j]+gv*DL[j][k];}
  for(unsigned i=0;i<n1;++i){
    double gradRhs=0.;for(unsigned k=0;k<Dim;++k)gradRhs+=DB[i][k]*dd[k];
    f[i]+=weight*(B[i]*dv+h2*gradRhs);
    for(unsigned j=0;j<n1;++j){double gradMat=0.;for(unsigned k=0;k<Dim;++k)gradMat+=DB[i][k]*DB[j][k];K[n1*i+j]+=weight*(B[i]*B[j]+h2*gradMat);}
  }
}

struct Layout {
  Mesh& m; unsigned type,first,last,total;
  Layout(Mesh& mesh,unsigned t):m(mesh),type(t),first(m._dofOffset[t][m.processor_id()]),last(m._dofOffset[t][m.processor_id()+1]),total(m._dofOffset[t].back()){
    collectiveRequire(static_cast<unsigned long long>(total)<=static_cast<unsigned long long>(std::numeric_limits<PetscInt>::max()),"PETSc index overflow");
  }
  PetscInt n()const{return static_cast<PetscInt>(last-first);}
  PetscInt N()const{return static_cast<PetscInt>(total);}
};
struct MatOwner {Mat v=nullptr;~MatOwner(){if(v)MatDestroy(&v);} MatOwner()=default;MatOwner(const MatOwner&)=delete;MatOwner& operator=(const MatOwner&)=delete;};
struct VecOwner {Vec v=nullptr;~VecOwner(){if(v)VecDestroy(&v);} VecOwner()=default;VecOwner(const VecOwner&)=delete;VecOwner& operator=(const VecOwner&)=delete;};
struct KSPOwner {KSP v=nullptr;~KSPOwner(){if(v)KSPDestroy(&v);} };
inline void matrix(Mat& A,const Layout& l,const Layout& r,PetscInt estimate){ENRICHED_Q1_PETSC_CALL(MatCreateAIJ(PETSC_COMM_WORLD,l.n(),r.n(),l.N(),r.N(),std::min(r.n(),estimate),nullptr,std::min(r.N()-r.n(),estimate),nullptr,&A));ENRICHED_Q1_PETSC_CALL(MatSetOption(A,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_FALSE));}
inline void finishAssembly(Mat A){ENRICHED_Q1_PETSC_CALL(MatAssemblyBegin(A,MAT_FINAL_ASSEMBLY));ENRICHED_Q1_PETSC_CALL(MatAssemblyEnd(A,MAT_FINAL_ASSEMBLY));}
inline void finishAssembly(Vec v){ENRICHED_Q1_PETSC_CALL(VecAssemblyBegin(v));ENRICHED_Q1_PETSC_CALL(VecAssemblyEnd(v));}
inline void ownership(Vec v,const Layout& l){PetscInt a,b;ENRICHED_Q1_PETSC_CALL(VecGetOwnershipRange(v,&a,&b));collectiveRequire(a==PetscInt(l.first)&&b==PetscInt(l.last),"PETSc/FEMuS ownership mismatch");}
inline void toPetsc(NumericVector& src,Vec dst,const Layout& l){ownership(dst,l);PetscScalar* a;ENRICHED_Q1_PETSC_CALL(VecGetArray(dst,&a));for(unsigned i=l.first;i<l.last;++i)a[i-l.first]=src(i);ENRICHED_Q1_PETSC_CALL(VecRestoreArray(dst,&a));}
inline void fromPetsc(Vec src,NumericVector& dst,const Layout& l){ownership(src,l);const PetscScalar* a;ENRICHED_Q1_PETSC_CALL(VecGetArrayRead(src,&a));bool ok=true;for(unsigned i=l.first;i<l.last;++i){double z=PetscRealPart(a[i-l.first]);ok=ok&&std::isfinite(z);dst.set(i,z);}ENRICHED_Q1_PETSC_CALL(VecRestoreArrayRead(src,&a));dst.close();collectiveRequire(ok,"Nonfinite field");}

// Native AMR restriction map is master -> descendants, with a zero diagonal
// for slaves (Elem::GetAMRRestriction, flattened genealogy). FEMuS transposes
// this map in BuildAmrProlongatorMatrix. Build exactly that prolongator here.
struct Constraints {
  const Layout& l; MatOwner P; std::vector<PetscInt> slaves; unsigned long long count=0;
  explicit Constraints(const Layout& a):l(a){
    auto& map=l.m.GetAmrRestrictionMap().at(l.type);matrix(P.v,l,l,5);bool ok=true;
    for(unsigned i=l.first;i<l.last;++i){auto it=map.find(i);PetscInt col=i;
      if(it==map.end()){ENRICHED_Q1_PETSC_CALL(MatSetValue(P.v,col,col,1.,INSERT_VALUES));continue;}
      auto diag=it->second.find(i);if(diag==it->second.end()){ok=false;continue;}
      if(std::abs(diag->second)<1.e-13){slaves.push_back(col);for(auto kv:it->second)ok=ok&&std::abs(kv.second)<1.e-13;continue;}
      ok=ok&&std::abs(diag->second-1.)<1.e-12;
      for(auto kv:it->second){ok=ok&&kv.first<l.total&&std::isfinite(kv.second)&&(l.type!=0||kv.second>=-1.e-12);if(std::abs(kv.second)>1.e-15)ENRICHED_Q1_PETSC_CALL(MatSetValue(P.v,PetscInt(kv.first),col,kv.second,INSERT_VALUES));}
    }
    collectiveRequire(ok,"Unexpected native AMR restriction map");finishAssembly(P.v);count=globalSum(slaves.size());
    VecOwner x,y;ENRICHED_Q1_PETSC_CALL(MatCreateVecs(P.v,&x.v,&y.v));ENRICHED_Q1_PETSC_CALL(VecSet(x.v,1.));ENRICHED_Q1_PETSC_CALL(MatMult(P.v,x.v,y.v));ENRICHED_Q1_PETSC_CALL(VecShift(y.v,-1.));PetscReal err;ENRICHED_Q1_PETSC_CALL(VecNorm(y.v,NORM_INFINITY,&err));collectiveRequire(err<1.e-10,"AMR prolongation does not preserve constants");
    // Verify idempotence on a nonconstant distributed vector, not just ones.
    PetscScalar* p;ENRICHED_Q1_PETSC_CALL(VecGetArray(x.v,&p));for(unsigned i=l.first;i<l.last;++i)p[i-l.first]=std::sin(.01*double(i));ENRICHED_Q1_PETSC_CALL(VecRestoreArray(x.v,&p));ENRICHED_Q1_PETSC_CALL(MatMult(P.v,x.v,y.v));ENRICHED_Q1_PETSC_CALL(MatMult(P.v,y.v,x.v));ENRICHED_Q1_PETSC_CALL(VecAXPY(x.v,-1.,y.v));ENRICHED_Q1_PETSC_CALL(VecNorm(x.v,NORM_INFINITY,&err));collectiveRequire(err<1.e-10,"AMR restriction map is not flattened/idempotent");
  }
  double defect(NumericVector& u) const {
    if(!count)return 0.;VecOwner x,y;ENRICHED_Q1_PETSC_CALL(MatCreateVecs(P.v,&x.v,&y.v));toPetsc(u,x.v,l);ENRICHED_Q1_PETSC_CALL(MatMult(P.v,x.v,y.v));ENRICHED_Q1_PETSC_CALL(VecAXPY(x.v,-1.,y.v));PetscReal change;ENRICHED_Q1_PETSC_CALL(VecNorm(x.v,NORM_INFINITY,&change));return change;
  }
};


template<unsigned Dim> Transfer<Dim> transfer(Mesh& m){
  constexpr unsigned nq1=ElementTraits<Dim>::nq1,nq2=ElementTraits<Dim>::nq2;
  Transfer<Dim> T{};auto* q1=m._finiteElement[ElementTraits<Dim>::geom][0];auto* q2=m._finiteElement[ElementTraits<Dim>::geom][2];
  for(unsigned i=0;i<nq2;++i){const double* x=q2->GetBasis()->GetXcoarse(i);std::vector<double> xi(x,x+Dim),L;q1->GetPhi(L,xi);require(L.size()==nq1,"Bad Q1 shape count");double sum=0;for(unsigned j=0;j<nq1;++j){T[i][j]=L[j];sum+=L[j];require(L[j]>=-1.e-13,"Negative Q1 basis at Q2 node");}require(std::abs(sum-1.)<1.e-12,"Q1 partition of unity");}return T;
}

// Assemble on every active leaf. Use the isoparametric Q2 Jacobian, not a
// Cartesian bounding-box approximation: h_K = |K|^(1/Dim), as in ex46.
// Axisymmetric weighting changes the integrand but not the geometric h_K.
template<unsigned Dim>
void assemble(Mesh& m, NumericVector& g, NumericVector& d,
              const Layout& l, const ReinitOptions& o,
              bool axisymmetric, double axisCoordinate, Mat& A, Vec& b) {
  constexpr unsigned n1=ElementTraits<Dim>::nq1, n2=ElementTraits<Dim>::nq2;
  Fem fem(10u,Dim);
  const auto* fe=fem.GetFiniteElement(ElementTraits<Dim>::geom,2);
  const auto T=transfer<Dim>(m);
  matrix(A,l,l,Dim==2?16:64);
  ENRICHED_Q1_PETSC_CALL(MatCreateVecs(A,nullptr,&b)); ENRICHED_Q1_PETSC_CALL(VecSet(b,0.));
  const unsigned nq=fe->GetGaussPointNumber();
  const unsigned rank=m.processor_id();
  if(rank==0) std::cout<<"[ReinitQ1VolumeRule] degree=10 points="<<nq<<'\n';
  std::vector<double> weights(nq),N,grad;
  std::vector<std::array<double,n2>> shape(nq);
  std::vector<std::array<double,n2*Dim>> gradient(nq);
  std::vector<std::vector<double>> X(Dim,std::vector<double>(n2));
  for(unsigned e=m._elementOffset[rank]; e<m._elementOffset[rank+1]; ++e) {
    require(m.GetElementType(e)==ElementTraits<Dim>::geom &&
            m.GetElementDofNumber(e,0)==n1 && m.GetElementDofNumber(e,2)==n2,
            "QUAD9/HEX27 Q1-Q2 layout required");
    std::array<double,n2> old{},target{};
    std::array<PetscInt,n1> ids{};
    for(unsigned i=0;i<n2;++i) {
      const unsigned id=m.GetSolutionDof(i,e,2);
      old[i]=g(id); target[i]=d(id);
      require(std::isfinite(old[i])&&std::isfinite(target[i]),"Nonfinite reinit field");
      for(unsigned k=0;k<Dim;++k) X[k][i]=(*m._topology->_Sol[k])(id);
    }
    for(unsigned i=0;i<n1;++i) ids[i]=static_cast<PetscInt>(m.GetSolutionDof(i,e,0));
    // Cache local shape values/physical gradients for the two passes.
    double measure=0.;
    for(unsigned q=0;q<nq;++q) {
      double wt=0.; fe->Jacobian(X,q,wt,N,grad);
      require(wt>0.&&std::isfinite(wt)&&N.size()==n2&&grad.size()==n2*Dim,
              "Invalid Q1 volume quadrature");
      measure+=wt; weights[q]=wt;
      std::copy(N.begin(),N.end(),shape[q].begin());
      std::copy(grad.begin(),grad.end(),gradient[q].begin());
      if(axisymmetric) {
        double radius=0.; for(unsigned i=0;i<n2;++i) radius+=(X[0][i]-axisCoordinate)*N[i];
        require(std::isfinite(radius)&&radius>=-1.e-12,"Invalid reinit radial coordinate");
        weights[q]*=std::max(0.,radius);
      }
    }
    require(measure>0.&&std::isfinite(measure),"Invalid Q1 cell measure");
    const double h2=o.alpha*std::pow(measure,2./Dim);
    std::array<PetscScalar,n1*n1> K{};
    std::array<PetscScalar,n1> f{};
    for(unsigned q=0;q<nq;++q)
      accumulate<Dim>(T,old,target,shape[q].data(),gradient[q].data(),weights[q],h2,K,f);
    for(auto v:K) require(std::isfinite(PetscRealPart(v)),"Nonfinite Q1 matrix");
    for(auto v:f) require(std::isfinite(PetscRealPart(v)),"Nonfinite Q1 RHS");
    ENRICHED_Q1_PETSC_CALL(MatSetValues(A,n1,ids.data(),n1,ids.data(),K.data(),ADD_VALUES));
    ENRICHED_Q1_PETSC_CALL(VecSetValues(b,n1,ids.data(),f.data(),ADD_VALUES));
  }
  finishAssembly(A); finishAssembly(b);
}

struct SolveReport{double residual=0.,theta=1.,minimum=0.,maxConstraintDefect=0.;unsigned long long slaves=0;};
template<unsigned Dim> SolveReport solveQ1(Mesh& m,NumericVector& g,NumericVector& d,NumericVector& w,NumericVector& w2,const ReinitOptions& o,bool axisymmetric,double axisCoordinate){
  constexpr unsigned nq1=ElementTraits<Dim>::nq1,nq2=ElementTraits<Dim>::nq2;
  Layout l(m,0),l2(m,2);Constraints c(l);MatOwner A,K;VecOwner b,rhs,x,scale,res,y;KSPOwner ksp;
  assemble<Dim>(m,g,d,l,o,axisymmetric,axisCoordinate,A.v,b.v);
  ENRICHED_Q1_PETSC_CALL(MatPtAP(A.v,c.P.v,MAT_INITIAL_MATRIX,PETSC_DEFAULT,&K.v));ENRICHED_Q1_PETSC_CALL(MatSetOption(K.v,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_FALSE));
  ENRICHED_Q1_PETSC_CALL(MatCreateVecs(K.v,&x.v,&rhs.v));ENRICHED_Q1_PETSC_CALL(MatMultTranspose(c.P.v,b.v,rhs.v));ENRICHED_Q1_PETSC_CALL(VecSet(x.v,0.));
  // Dummy slave columns are zero: identity rows/columns make the full-sized
  // constrained system nonsingular, without changing any master equation.
  ENRICHED_Q1_PETSC_CALL(MatZeroRowsColumns(K.v,PetscInt(c.slaves.size()),c.slaves.data(),1.,x.v,rhs.v));
  ENRICHED_Q1_PETSC_CALL(VecDuplicate(rhs.v,&scale.v));ENRICHED_Q1_PETSC_CALL(VecDuplicate(rhs.v,&res.v));ENRICHED_Q1_PETSC_CALL(VecDuplicate(rhs.v,&y.v));
  ENRICHED_Q1_PETSC_CALL(MatGetDiagonal(K.v,scale.v));PetscReal minD;ENRICHED_Q1_PETSC_CALL(VecMin(scale.v,nullptr,&minD));collectiveRequire(minD>0.&&std::isfinite(minD),"Degenerate Q1 matrix");
  ENRICHED_Q1_PETSC_CALL(VecSqrtAbs(scale.v));ENRICHED_Q1_PETSC_CALL(VecReciprocal(scale.v));ENRICHED_Q1_PETSC_CALL(MatDiagonalScale(K.v,scale.v,scale.v));ENRICHED_Q1_PETSC_CALL(VecPointwiseMult(rhs.v,scale.v,rhs.v));ENRICHED_Q1_PETSC_CALL(MatSetOption(K.v,MAT_SYMMETRIC,PETSC_TRUE));
  ENRICHED_Q1_PETSC_CALL(KSPCreate(PETSC_COMM_WORLD,&ksp.v));ENRICHED_Q1_PETSC_CALL(KSPSetOptionsPrefix(ksp.v,"reinit_enrich_"));ENRICHED_Q1_PETSC_CALL(KSPSetOperators(ksp.v,K.v,K.v));ENRICHED_Q1_PETSC_CALL(KSPSetType(ksp.v,KSPPREONLY));PC pc;ENRICHED_Q1_PETSC_CALL(KSPGetPC(ksp.v,&pc));ENRICHED_Q1_PETSC_CALL(PCSetType(pc,PCLU));ENRICHED_Q1_PETSC_CALL(PCFactorSetMatSolverType(pc,MATSOLVERMUMPS));ENRICHED_Q1_PETSC_CALL(KSPSetTolerances(ksp.v,1.e-12,1.e-14,PETSC_DEFAULT,4000));ENRICHED_Q1_PETSC_CALL(KSPSetFromOptions(ksp.v));ENRICHED_Q1_PETSC_CALL(KSPSolve(ksp.v,rhs.v,x.v));
  KSPConvergedReason reason;ENRICHED_Q1_PETSC_CALL(KSPGetConvergedReason(ksp.v,&reason));ENRICHED_Q1_PETSC_CALL(MatMult(K.v,x.v,res.v));ENRICHED_Q1_PETSC_CALL(VecAXPY(res.v,-1.,rhs.v));PetscReal rn,bn;ENRICHED_Q1_PETSC_CALL(VecNorm(res.v,NORM_2,&rn));ENRICHED_Q1_PETSC_CALL(VecNorm(rhs.v,NORM_2,&bn));SolveReport report;report.residual=rn/std::max(double(bn),1.e-30);report.slaves=c.count;collectiveRequire(reason>0&&std::isfinite(report.residual)&&report.residual<1.e-10,"Q1 solve failed residual check");
  ENRICHED_Q1_PETSC_CALL(VecPointwiseMult(x.v,scale.v,x.v));ENRICHED_Q1_PETSC_CALL(MatMult(c.P.v,x.v,y.v));PetscReal mn;ENRICHED_Q1_PETSC_CALL(VecMin(y.v,nullptr,&mn));collectiveRequire(std::isfinite(mn),"Nonfinite Q1 multiplier");report.theta=mn>=floorW?1.:(1.-2.*floorW)/(1.-mn);ENRICHED_Q1_PETSC_CALL(VecScale(y.v,report.theta));ENRICHED_Q1_PETSC_CALL(VecShift(y.v,1.-report.theta));ENRICHED_Q1_PETSC_CALL(VecMin(y.v,nullptr,&mn));report.minimum=mn;collectiveRequire(mn>=floorW,"Q1 positivity failed");fromPetsc(y.v,w,l);report.maxConstraintDefect=c.defect(w);collectiveRequire(report.maxConstraintDefect<1.e-10,"Q1 hanging-node constraint violation");
  ENRICHED_Q1_PETSC_CALL(KSPDestroy(&ksp.v));
  ENRICHED_Q1_PETSC_CALL(MatDestroy(&K.v));
  ENRICHED_Q1_PETSC_CALL(MatDestroy(&A.v));
  ENRICHED_Q1_PETSC_CALL(MatDestroy(&c.P.v));
  // Evaluate the same multilinear multiplier at all Q2 nodes. Owners choose
  // a local incident cell; after closing, verify every incident cell including
  // nonconforming neighbors agrees, to catch inconsistent transfer/constraints.
  const auto T=transfer<Dim>(m);std::vector<double> vals(l2.last-l2.first,std::numeric_limits<double>::quiet_NaN());
  for(unsigned e=m._elementOffset[m.processor_id()];e<m._elementOffset[m.processor_id()+1];++e){double z[nq1];for(unsigned j=0;j<nq1;++j)z[j]=w(m.GetSolutionDof(j,e,0));for(unsigned i=0;i<nq2;++i){unsigned id=m.GetSolutionDof(i,e,2);if(id<l2.first||id>=l2.last)continue;double v=0.;for(unsigned j=0;j<nq1;++j)v+=T[i][j]*z[j];if(!std::isfinite(vals[id-l2.first]))vals[id-l2.first]=v;}}
  bool ok=true;for(unsigned i=l2.first;i<l2.last;++i){double z=vals[i-l2.first];ok=ok&&std::isfinite(z)&&z>=floorW-1.e-13;w2.set(i,std::isfinite(z)?z:0.);}w2.close();collectiveRequire(ok,"Incomplete Q1 to Q2 transfer");
  double jump=0.;for(unsigned e=m._elementOffset[m.processor_id()];e<m._elementOffset[m.processor_id()+1];++e){double z[nq1];for(unsigned j=0;j<nq1;++j)z[j]=w(m.GetSolutionDof(j,e,0));for(unsigned i=0;i<nq2;++i){double v=0.;for(unsigned j=0;j<nq1;++j)v+=T[i][j]*z[j];jump=std::max(jump,std::abs(v-w2(m.GetSolutionDof(i,e,2)))/std::max(1.,std::abs(v)));}}
  const double globalJump=globalMax(jump);collectiveRequire(globalJump<1.e-10,"Inconsistent Q1 nodal evaluation across AMR cells");
  double q2Defect=0.;
  if(c.count) {
    Constraints c2(l2);
    q2Defect=c2.defect(w2);
    collectiveRequire(q2Defect<1.e-9,"Q1 multiplier violates Q2 AMR constraints");
  }
  if(m.processor_id()==0)std::cout<<"[ReinitQ1] dofs="<<l.total<<" slaves="<<c.count<<" residual="<<report.residual<<" theta="<<report.theta<<" min="<<report.minimum<<" constraint_defect="<<report.maxConstraintDefect<<" q2_transfer_defect="<<q2Defect<<" transfer_jump="<<globalJump<<'\n';
  return report;
}


#undef ENRICHED_Q1_PETSC_CALL
} // namespace q1_detail

inline void ComputeQ1Multiplier(Mesh& mesh, NumericVector& original,
                                NumericVector& target, NumericVector& multiplierQ2,
                                const ReinitOptions& o, bool axisymmetric,
                                double axisCoordinate) {
  // A temporary finest-level Solution supplies the native type-0 ghost layout.
  // Do not add variables to the caller's MultiLevelSolution or change Psi indices.
  Solution temporary(&mesh);
  temporary.AddSolution("ReinitW", LAGRANGE, FIRST, 0, false);
  temporary.ResizeSolutionVector("ReinitW");
  NumericVector& w=*temporary._Sol[temporary.GetIndex("ReinitW")];
  if(mesh.GetDimension()==2)
    q1_detail::solveQ1<2>(mesh,original,target,w,multiplierQ2,o,axisymmetric,axisCoordinate);
  else if(mesh.GetDimension()==3 && !axisymmetric)
    q1_detail::solveQ1<3>(mesh,original,target,w,multiplierQ2,o,false,axisCoordinate);
  else throw std::runtime_error("Unsupported Q1 reinitialization dimension");
}

// No persistent fields are added to MultiLevelSolution. Existing Psi contains
// the geometric target until BOTH requested stages have succeeded.
inline void ReinitEnriched(MultiLevelSolution& sol, const std::string& psiName,
                    NumericVector& original, const ReinitOptions& o,
                    bool axisymmetric, double axisCoordinate) {
  if(o.method == ReinitMethod::Geometric || o.method == ReinitMethod::ClosestPoint)
    throw std::invalid_argument("ReinitEnriched requires an enriched method");
  const double start=MPI_Wtime();
  MultiLevelMesh& mesh=*sol.GetMultilevelMesh();
  const unsigned level=mesh.GetNumberOfLevels()-1;
  const unsigned type=sol.GetSolutionType(psiName.c_str());
  Mesh& finest=*mesh.GetLevel(level);
  NumericVector& target=*sol.GetLevel(level)->_Sol[sol.GetIndex(psiName.c_str())];
  if(!ReinitAllValid(type==2 && (finest.GetDimension()==2||finest.GetDimension()==3)
      && (!axisymmetric||finest.GetDimension()==2))) throw std::runtime_error("Reinit requires QUAD9/HEX27");
  const q1_detail::Layout l2(finest,type);
  const unsigned rank=finest.processor_id();
  const unsigned nd=finest.GetDimension()==2?9u:27u;
  const unsigned geom=finest.GetDimension()==2?QUAD:HEX;
  int ok=(l2.total>0 &&
          target.first_local_index()==l2.first && target.last_local_index()==l2.last &&
          original.first_local_index()==l2.first && original.last_local_index()==l2.last);
  for(unsigned e=finest._elementOffset[rank];e<finest._elementOffset[rank+1];++e)
    if(finest.GetElementType(e)!=geom || finest.GetElementDofNumber(e,type)!=nd ||
       finest.GetElementDofNumber(e,0)!=(1u<<finest.GetDimension())) ok=0;
  if(!ReinitAllValid(ok)) throw std::runtime_error("Unsupported reinit mesh/ownership layout");
  auto multiplier=NumericVector::build(); multiplier->init(original);
  ComputeQ1Multiplier(finest,original,target,*multiplier,o,axisymmetric,axisCoordinate);
  if(o.method==ReinitMethod::EnrichedNodal) {
    std::vector<double> nodal(l2.last-l2.first);
    for(unsigned i=l2.first;i<l2.last;++i) {
      nodal[i-l2.first]=original(i)*(*multiplier)(i);
      if(!std::isfinite(nodal[i-l2.first]) ||
         (original(i)>0.)!=(nodal[i-l2.first]>0.) ||
         (original(i)<0.)!=(nodal[i-l2.first]<0.)) ok=0;
    }
    if(!ReinitAllValid(ok)) throw std::runtime_error("Nonfinite nodal product or nodal sign change");
    for(unsigned i=l2.first;i<l2.last;++i) target.set(i,nodal[i-l2.first]);
    target.close();
  } else {
    ReinitMeshData m(finest,type);
    auto projected=NumericVector::build(); projected->init(original);
    ReinitLinearSystem system;
    InitReinitSystem(m,system);
    AssembleReinitProjection(m,original,*multiplier,o,axisymmetric,axisCoordinate,system);
    SolveReinitSystem(m,system,"reinit_project_",*projected);
    target=*projected; target.close();
  }
  double elapsed=MPI_Wtime()-start, seconds=0.;
  MPI_Allreduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(rank==0) std::cout<<"[Reinit] "<<ReinitMethodName(o.method)<<" seconds="<<seconds<<'\n';
}

// Complete reinitialization entry point: replaces the old four-line Reinit
// block. The caller still owns the marker extraction, RK advection and AMR.
// The finest-level field is copied only for enriched methods.
inline void Reinitialize(MultiLevelSolution& sol,
                         const std::string& psiName,
                         const Mollifier& mollifier,
                         const std::vector<MyVector<double>>& markers,
                         BBoxToIel& bbox,
                         const ReinitOptions& options,
                         bool axisymmetric,
                         double axisCoordinate,
                         const std::vector<double>& xMin = {},
                         const std::vector<double>& xMax = {},
                         const MyVector<int>* markerElements = nullptr) {
  try {
    const bool closestPoint = options.method == ReinitMethod::ClosestPoint;
    if(closestPoint && !markerElements)
      throw std::invalid_argument("ClosestPoint reinit requires marker parent element IDs");
    const bool enriched = options.method != ReinitMethod::Geometric && !closestPoint;
    std::unique_ptr<NumericVector> original;
    if(enriched) {
      const unsigned level = sol.GetMultilevelMesh()->GetNumberOfLevels() - 1;
      NumericVector& psi = *sol.GetLevel(level)->_Sol[sol.GetIndex(psiName.c_str())];
      original = NumericVector::build();
      original->init(psi);
      *original = psi;
      original->close();
    }

    // Safeguarded geometric reconstruction shared by all three methods.
    {
      Reinit reinit(psiName, sol, mollifier);
      if(closestPoint) {
        // Reuse farFieldReinit's marker exchange and initial distance. The
        // optional IDs enable marker-seeded closest-point polishing in place.
        reinit.farFieldReinit(markers,markerElements,xMin,xMax);
      } else {
        reinit.farFieldReinit(markers);
        reinit.interfaceFieldReinit(bbox,xMin,xMax);
      }
      reinit.updateSolution();
    }

    if(enriched)
      ReinitEnriched(sol, psiName, *original, options,
                     axisymmetric, axisCoordinate);
  } catch(const std::exception& e) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::cerr << "[Reinit rank " << rank << "] " << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
  }
}

} // namespace enriched_reinit
