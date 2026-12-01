#pragma once

// ex46-specific header-only level-set reinitialization.
// Save alongside ex46.cpp and include AFTER ../includeLS/Utils.hpp.
// Utils.hpp supplies TypeIO, SurfaceFitPrecision, surfaceQuadratureRules
// and the CutFemWeight_LS implementation.
// This header does not define or modify the shared NS quadrature objects.

#include <algorithm>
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
#include "Fem.hpp"
#include "Reinit.hpp"

// Enriched reinitialization: only the finest-level Psi layout is used.
namespace enriched_reinit {

using namespace femus;

// The only run-time reinitialization option is the method. Numerical
// parameters stay here, including the independent surface moment order.
enum class ReinitMethod {
  Geometric,
  EnrichedNodal,
  EnrichedProjection
};

struct ReinitOptions {
  ReinitMethod method = ReinitMethod::Geometric;
  const double alpha = 1.;
  const double beta = 1.;
  const double gamma = 1.e6;
  const double quadTol = 1.e-10;
};

inline const char* ReinitMethodName(ReinitMethod method) {
  switch(method) {
    case ReinitMethod::Geometric: return "geometric";
    case ReinitMethod::EnrichedNodal: return "enriched-nodal";
    case ReinitMethod::EnrichedProjection: return "enriched-projection";
  }
  return "unknown";
}

// Returns true when the existing command-line loop should continue.
// Advances i past the argument value only for --reinit-method.
inline bool ParseReinitOption(int argc, char** argv, int& i,
                             ReinitOptions& options) {
  if(std::string(argv[i]) != "--reinit-method") return false;
  if(i + 1 >= argc)
    throw std::invalid_argument("Missing --reinit-method value");
  const std::string value = argv[++i];
  if(value == "geometric") options.method = ReinitMethod::Geometric;
  else if(value == "enriched-nodal") options.method = ReinitMethod::EnrichedNodal;
  else if(value == "enriched-projection") options.method = ReinitMethod::EnrichedProjection;
  else throw std::invalid_argument("Invalid reinitialization method: " + value);
  return true;
}


inline std::vector<unsigned> EnrichedTensorOrdering(const elem_type* fe, unsigned dim,
                                             unsigned n) {
  std::vector<double> lo(dim, std::numeric_limits<double>::max());
  std::vector<double> hi(dim, -std::numeric_limits<double>::max());
  for(unsigned i=0;i<n;++i) {
    const double* x=fe->GetBasis()->GetXcoarse(i);
    for(unsigned d=0;d<dim;++d) {
      lo[d]=std::min(lo[d],x[d]); hi[d]=std::max(hi[d],x[d]);
    }
  }
  std::vector<unsigned> order(n,n);
  for(unsigned i=0;i<n;++i) {
    const double* x=fe->GetBasis()->GetXcoarse(i);
    unsigned index=0, stride=1;
    for(unsigned d=0;d<dim;++d) {
      if(!(hi[d]>lo[d])) return {};
      const double a=2.*(x[d]-lo[d])/(hi[d]-lo[d]);
      const long j=std::lround(a);
      if(j<0 || j>2 || std::abs(a-j)>1.e-10) return {};
      index+=static_cast<unsigned>(j)*stride; stride*=3;
    }
    if(index>=n || order[index]!=n) return {};
    order[index]=i;
  }
  return order;
}

inline void EnrichedNodalToBernstein(std::vector<double>& v,unsigned dim) {
  unsigned stride=1;
  for(unsigned d=0;d<dim;++d,stride*=3) {
    for(unsigned base=0;base<v.size();base+=3*stride) {
      for(unsigned j=0;j<stride;++j) {
        const unsigned a=base+j,b=a+stride,c=b+stride;
        v[b]=2.*v[b]-.5*(v[a]+v[c]);
      }
    }
  }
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

// First assembly: Phi_i = g*N_i; target is the geometrical field d.
inline void AssembleReinitEnrichment(const ReinitMeshData& m, NumericVector& original,
                              NumericVector& target, const ReinitOptions& o,
                              bool axisymmetric, double axisCoordinate, ReinitLinearSystem& p) {
  int ok=1;
  try {
    for(unsigned e=m.mesh._elementOffset[m.rank];e<m.mesh._elementOffset[m.rank+1];++e) {
      ReinitElementData c(m,e,original,target);
      const double a=o.alpha*c.h*c.h;
      std::vector<PetscScalar> A(m.nd*m.nd,0.), b(m.nd,0.);
      std::vector<double> N,grad,P(m.nd),DP(m.nd*m.dim),dg(m.dim),dd(m.dim);
      for(unsigned q=0;q<m.fe->GetGaussPointNumber();++q) {
        double weight=0.; m.fe->Jacobian(c.X,q,weight,N,grad);
        weight*=ReinitRadius(m,c,N,axisymmetric,axisCoordinate);
        double g=0.,d=0.; std::fill(dg.begin(),dg.end(),0.); std::fill(dd.begin(),dd.end(),0.);
        for(unsigned i=0;i<m.nd;++i) {
          g+=c.g[i]*N[i]; d+=c.t[i]*N[i];
          for(unsigned k=0;k<m.dim;++k) { dg[k]+=c.g[i]*grad[i*m.dim+k]; dd[k]+=c.t[i]*grad[i*m.dim+k]; }
        }
        for(unsigned i=0;i<m.nd;++i) {
          P[i]=g*N[i];
          for(unsigned k=0;k<m.dim;++k) DP[i*m.dim+k]=dg[k]*N[i]+g*grad[i*m.dim+k];
        }
        for(unsigned i=0;i<m.nd;++i) {
          double v=P[i]*d;
          for(unsigned k=0;k<m.dim;++k) v+=a*DP[i*m.dim+k]*dd[k];
          b[i]+=weight*v;
          for(unsigned j=0;j<m.nd;++j) {
            double z=P[i]*P[j];
            for(unsigned k=0;k<m.dim;++k) z+=a*DP[i*m.dim+k]*DP[j*m.dim+k];
            A[i*m.nd+j]+=weight*z;
          }
        }
      }
      AddReinitElement(m,p,c,A,b);
    }
  } catch(const std::exception& e) { ok=0; std::cerr<<"[Reinit rank "<<m.rank<<"] "<<e.what()<<'\n'; }
  if(!ReinitAllValid(ok)) throw std::runtime_error("Enrichment assembly failed");
  CloseReinitSystem(m,p);
}

// Diagnostic only: evaluate the same scalar Gram matrix with a fresh rule.
// Uniform coordinate scaling and positive LS scaling preserve the zero set.
// The returned surface weight is restored to physical units.
inline std::string ReinitGramProbe(const ReinitMeshData& m,
                                 const ReinitElementData& c,
                                 const ReinitOptions& /*o*/,
                                 bool axisymmetric, double axisCoordinate,
                                 unsigned order, bool scaleLS, bool scaleX,
                                 double tol) {
  std::ostringstream out;
  out << std::scientific << std::setprecision(16)
      << " order=" << order << " scaleLS=" << scaleLS
      << " scaleX=" << scaleX << " tol=" << tol;
  try {
    using Rule=CutFemWeight_LS<TypeIO,SurfaceFitPrecision>;
    Rule rule(static_cast<GeomElType>(m.geom),order,"legendre");
    rule.SetDirectionValidation(0);
    rule.SetOuterQuadratureRules(surfaceQuadratureRules);
    if(m.dim==3) rule.SetSpatialFallback(true,50000);
    auto g=c.g;
    auto X=c.X;
    double s=0.;
    for(double v:g) s=std::max(s,std::abs(v));
    if(scaleLS && s>0.) for(double& v:g) v/=s;
    if(scaleX) for(unsigned d=0;d<m.dim;++d)
      for(unsigned i=0;i<m.nd;++i) X[d][i]=(c.X[d][i]-c.X[d][0])/c.h;
    const double surfaceScale=scaleX?std::pow(c.h,int(m.dim)-1):1.;
    std::vector<TypeIO> pos,surf;
    const auto warnings=FELevelSetMoments::QuadratureWarningCount();
    rule.GetPhysicalSurfaceWeightsFromNodalGeometry(g,X,pos,surf,tol,tol);
    const unsigned nq=rule.GetGaussQuadraturePointNumber();
    if(surf.size()!=nq) throw std::runtime_error("probe weight size mismatch");
    const double* qw=rule.GetGaussWeightPointer();
    std::vector<const double*> qx(m.dim);
    for(unsigned d=0;d<m.dim;++d) qx[d]=rule.GetGaussCoordinatePointer(d);
    std::vector<double> G(m.nd*m.nd,0.),xi(m.dim),N;
    double measure=0.,sumAbs=0.;
    for(unsigned q=0;q<nq;++q) {
      for(unsigned d=0;d<m.dim;++d) xi[d]=qx[d][q];
      m.fe->GetPhi(N,xi);
      double r=1.;
      if(axisymmetric) { r=0.; for(unsigned i=0;i<m.nd;++i) r+=(c.X[0][i]-axisCoordinate)*N[i]; }
      const double ds=qw[q]*surf[q]*surfaceScale*r;
      measure+=ds; sumAbs+=std::abs(ds);
      for(unsigned i=0;i<m.nd;++i) for(unsigned j=0;j<m.nd;++j) G[i*m.nd+j]+=ds*N[i]*N[j];
    }
    double gg=0.,ng=0.,nG=0.;
    for(unsigned i=0;i<m.nd;++i) {
      ng+=c.g[i]*c.g[i]; double v=0.;
      for(unsigned j=0;j<m.nd;++j) { const double a=G[i*m.nd+j]; nG+=a*a; v+=a*c.g[j]; }
      gg+=v*v;
    }
    const double defect=(nG>0. && ng>0.)?std::sqrt(gg/nG/ng):std::numeric_limits<double>::quiet_NaN();
    out << " defect=" << defect << " measure=" << measure
        << " sum_abs_weights=" << sumAbs << " Gnorm=" << std::sqrt(nG)
        << " Gg_norm=" << std::sqrt(gg)
        << " warnings=" << (FELevelSetMoments::QuadratureWarningCount()-warnings);
  } catch(const std::exception& e) { out << " probe_failed=" << e.what(); }
  return out.str();
}

// Second assembly: Q2 volume projection of the true Q4 product plus the
// scalar physical surface Gram matrix on the ORIGINAL Q2 interface.
inline void AssembleReinitProjection(const ReinitMeshData& m, NumericVector& original,
                              NumericVector& multiplier, const ReinitOptions& o,
                              bool axisymmetric, double axisCoordinate, ReinitLinearSystem& p) {
  using Rule=CutFemWeight_LS<TypeIO,SurfaceFitPrecision>;
  // Dedicated scalar rule, independent of the Navier-Stokes moment order.
  // N_i*N_j belongs to Q4: total degree 8 for QUAD9 and 12 for HEX27.
  // In axisymmetric QUAD9 the extra Q2 radial factor can raise the
  // total degree to 12 on curved elements; use 12 conservatively.
  const unsigned reinitMomentOrder = (m.dim == 2 && !axisymmetric) ? 8u : 12u;
  Rule rule(static_cast<GeomElType>(m.geom),reinitMomentOrder,"legendre");
  rule.SetDirectionValidation(0);
  rule.SetOuterQuadratureRules(surfaceQuadratureRules);
  if(m.dim==3) rule.SetSpatialFallback(true,50000);
  const unsigned nq=rule.GetGaussQuadraturePointNumber();
  if(m.rank==0) std::cout<<"[ReinitSurfaceRule] order="<<reinitMomentOrder
                        <<" fitting_points="<<nq<<'\n';
  const double* qw=rule.GetGaussWeightPointer();
  std::vector<const double*> qx(m.dim);
  for(unsigned k=0;k<m.dim;++k) qx[k]=rule.GetGaussCoordinatePointer(k);
  int ok=1;
  unsigned long long localCut=0;
  double localDefect=0.,localSurfaceSeconds=0.;
  unsigned worstElement=std::numeric_limits<unsigned>::max();
  double worstGnorm=0.,worstGgNorm=0.,worstMeasure=0.,worstAbsWeights=0.,worstVolumeNorm=0.;
  try {
    for(unsigned e=m.mesh._elementOffset[m.rank];e<m.mesh._elementOffset[m.rank+1];++e) {
      ReinitElementData c(m,e,original,multiplier);
      const double a=o.beta*c.h*c.h;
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
        for(unsigned k=0;k<m.dim;++k) dp[k]=w*dg[k]+g*dw[k];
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
      const double start=MPI_Wtime();
      if(rule.GetLevelSetPhaseFromNodalValues(c.g)==0) {
        ++localCut;
        std::vector<TypeIO> pos,surf;
        const auto warnings=FELevelSetMoments::QuadratureWarningCount();
        rule.GetPhysicalSurfaceWeightsFromNodalGeometry(c.g,c.X,pos,surf,o.quadTol,o.quadTol);
        if(surf.size()!=nq) throw std::runtime_error("Reinit surface rule mismatch");
        if(FELevelSetMoments::QuadratureWarningCount()>warnings)
          std::cerr<<"[Reinit rank "<<m.rank<<"] surface quadrature warning, element "<<e<<'\n';
        std::vector<double> G(m.nd*m.nd,0.),xi(m.dim);
        double measure=0.,sumAbs=0.;
        for(unsigned q=0;q<nq;++q) {
          for(unsigned k=0;k<m.dim;++k) xi[k]=qx[k][q];
          m.fe->GetPhi(N,xi);
          // Physical metric is ALREADY in surf. No volume Jacobian here.
          // Do not clip signed equivalent weights or extrapolated radial factor.
          double r=1.;
          if(axisymmetric) { r=0.; for(unsigned i=0;i<m.nd;++i) r+=(c.X[0][i]-axisCoordinate)*N[i]; }
          const double ds=qw[q]*surf[q]*r;
          measure+=ds; sumAbs+=std::abs(ds);
          for(unsigned i=0;i<m.nd;++i) for(unsigned j=0;j<m.nd;++j) G[i*m.nd+j]+=ds*N[i]*N[j];
        }
        double volumeNorm=0.;
        for(auto a:A) volumeNorm+=PetscRealPart(a)*PetscRealPart(a);
        double normG=0.,normg=0.,normGg=0.;
        for(unsigned i=0;i<m.nd;++i) {
          normg+=c.g[i]*c.g[i]; double v=0.;
          for(unsigned j=0;j<m.nd;++j) {
            const double gij=G[i*m.nd+j];
            normG+=gij*gij; v+=gij*c.g[j];
            A[i*m.nd+j]+=2.*o.gamma*c.h*gij;
          }
          normGg+=v*v;
        }
        if(!std::isfinite(normG)||!std::isfinite(normg)||!std::isfinite(normGg))
          throw std::runtime_error("Invalid surface Gram matrix");
        if(normG>0. && normg>0.) {
          const double defect=std::sqrt(normGg/normG/normg);
          if(defect>localDefect) {
            localDefect=defect; worstElement=e; worstGnorm=std::sqrt(normG);
            worstGgNorm=std::sqrt(normGg); worstMeasure=measure;
            worstAbsWeights=sumAbs; worstVolumeNorm=std::sqrt(volumeNorm);
          }
        }
      }
      localSurfaceSeconds+=MPI_Wtime()-start;
      AddReinitElement(m,p,c,A,b);
    }
  } catch(const std::exception& e) { ok=0; std::cerr<<"[Reinit rank "<<m.rank<<"] "<<e.what()<<'\n'; }
  if(!ReinitAllValid(ok)) throw std::runtime_error("Projection assembly failed");
  CloseReinitSystem(m,p);
  unsigned long long cut=0; double defect=0.,seconds=0.;
  MPI_Allreduce(&localCut,&cut,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,m.comm);
  MPI_Allreduce(&localDefect,&defect,1,MPI_DOUBLE,MPI_MAX,m.comm);
  MPI_Allreduce(&localSurfaceSeconds,&seconds,1,MPI_DOUBLE,MPI_MAX,m.comm);
  if(m.rank==0) {
    std::ostringstream out;
    out<<std::scientific<<std::setprecision(16)
       <<"[ReinitGram] cut="<<cut<<" max_normalized_Gg="<<defect
       <<" seconds="<<seconds<<'\n';
    std::cout<<out.str()<<std::flush;
  }
  // Diagnose the global worst cell only, before aborting. No change to the
  // accepted integration or to the actual assembled matrix.
  if(defect>1.e-10) {
    int candidate=(localDefect==defect)?static_cast<int>(m.rank):std::numeric_limits<int>::max();
    int owner=0;
    MPI_Allreduce(&candidate,&owner,1,MPI_INT,MPI_MIN,m.comm);
    if(static_cast<int>(m.rank)==owner && worstElement!=std::numeric_limits<unsigned>::max()) {
      ReinitElementData c(m,worstElement,original,multiplier);
      std::ostringstream out;
      out<<std::scientific<<std::setprecision(16)
         <<"[ReinitGramBadCell] rank="<<m.rank<<" element="<<worstElement
         <<" h="<<c.h<<" defect="<<localDefect<<" measure="<<worstMeasure
         <<" sum_abs_weights="<<worstAbsWeights<<" Gnorm="<<worstGnorm
         <<" Gg_norm="<<worstGgNorm<<" volume_matrix_norm="<<worstVolumeNorm
         <<" penalty_to_volume_norm="<<2.*o.gamma*c.h*worstGnorm/std::max(worstVolumeNorm,1.e-300)<<'\n';
      for(unsigned i=0;i<m.nd;++i) {
        out<<"  node="<<i<<" dof="<<c.ids[i]<<" psi="<<c.g[i];
        for(unsigned d=0;d<m.dim;++d) out<<" x["<<d<<"]="<<c.X[d][i];
        out<<'\n';
      }
      out<<"[ReinitGramProbe] fresh"<<ReinitGramProbe(m,c,o,axisymmetric,axisCoordinate,reinitMomentOrder,false,false,o.quadTol)<<'\n';
      out<<"[ReinitGramProbe] LS-normalized"<<ReinitGramProbe(m,c,o,axisymmetric,axisCoordinate,reinitMomentOrder,true,false,o.quadTol)<<'\n';
      out<<"[ReinitGramProbe] local-coordinates"<<ReinitGramProbe(m,c,o,axisymmetric,axisCoordinate,reinitMomentOrder,false,true,o.quadTol)<<'\n';
      out<<"[ReinitGramProbe] tighter-tolerance"<<ReinitGramProbe(m,c,o,axisymmetric,axisCoordinate,reinitMomentOrder,false,false,o.quadTol*1.e-2)<<'\n';
      const unsigned higher=std::min(18u,std::max(8u,reinitMomentOrder+2u));
      if(higher>reinitMomentOrder)
        out<<"[ReinitGramProbe] higher-order"<<ReinitGramProbe(m,c,o,axisymmetric,axisCoordinate,higher,false,false,o.quadTol)<<'\n';
      std::cerr<<out.str()<<std::flush;
    }
    // Prevent other ranks aborting while the owner is printing probes.
    MPI_Barrier(m.comm);
    throw std::runtime_error("Reinit surface Gram null defect exceeds 1e-10");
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

inline void LimitReinitMultiplier(const ReinitMeshData& m, NumericVector& multiplier) {
  const auto order=EnrichedTensorOrdering(m.fe,m.dim,m.nd);
  if(!ReinitAllValid(order.size()==m.nd)) throw std::runtime_error("Invalid tensor node ordering");
  double localMin=std::numeric_limits<double>::max(), localMax=-localMin;
  int ok=1; std::vector<double> bern(m.nd);
  for(unsigned e=m.mesh._elementOffset[m.rank];e<m.mesh._elementOffset[m.rank+1];++e) {
    for(unsigned i=0;i<m.nd;++i) bern[i]=multiplier(m.mesh.GetSolutionDof(order[i],e,m.type));
    EnrichedNodalToBernstein(bern,m.dim);
    for(double v:bern) { if(!std::isfinite(v)) ok=0; localMin=std::min(localMin,v); localMax=std::max(localMax,v); }
  }
  if(!ReinitAllValid(ok)) throw std::runtime_error("Nonfinite Bernstein coefficient");
  double bmin=0.,bmax=0.;
  MPI_Allreduce(&localMin,&bmin,1,MPI_DOUBLE,MPI_MIN,m.comm);
  MPI_Allreduce(&localMax,&bmax,1,MPI_DOUBLE,MPI_MAX,m.comm);
  constexpr double floor=1.e-6;
  const double theta=bmin>=floor?1.:(1.-2.*floor)/(1.-bmin);
  if(theta<1.) {
    std::vector<double> limited(m.last-m.first);
    for(unsigned i=m.first;i<m.last;++i) limited[i-m.first]=(1.-theta)+theta*multiplier(i);
    for(unsigned i=m.first;i<m.last;++i) multiplier.set(i,limited[i-m.first]);
    multiplier.close();
  }
  // Verify the actual rounded coefficients after damping.
  double limitedLocal=std::numeric_limits<double>::max();
  for(unsigned e=m.mesh._elementOffset[m.rank];e<m.mesh._elementOffset[m.rank+1];++e) {
    for(unsigned i=0;i<m.nd;++i) bern[i]=multiplier(m.mesh.GetSolutionDof(order[i],e,m.type));
    EnrichedNodalToBernstein(bern,m.dim);
    for(double v:bern) { if(!std::isfinite(v)||v<floor) ok=0; limitedLocal=std::min(limitedLocal,v); }
  }
  if(!ReinitAllValid(ok)) throw std::runtime_error("Multiplier positivity verification failed");
  double limitedMin=0.;
  MPI_Allreduce(&limitedLocal,&limitedMin,1,MPI_DOUBLE,MPI_MIN,m.comm);
  if(m.rank==0) std::cout<<"[ReinitMultiplier] min_B="<<bmin<<" max_B="<<bmax
    <<" theta="<<theta<<" limited_min_B="<<limitedMin<<'\n';
}
// No persistent fields are added to MultiLevelSolution. Existing Psi contains
// the geometric target until BOTH requested stages have succeeded.
inline void ReinitEnriched(MultiLevelSolution& sol, const std::string& psiName,
                    NumericVector& original, const ReinitOptions& o,
                    bool axisymmetric, double axisCoordinate) {
  if(o.method == ReinitMethod::Geometric)
    throw std::invalid_argument("ReinitEnriched requires an enriched method");
  const double start=MPI_Wtime();
  MultiLevelMesh& mesh=*sol.GetMultilevelMesh();
  const unsigned level=mesh.GetNumberOfLevels()-1;
  const unsigned type=sol.GetSolutionType(psiName.c_str());
  Mesh& finest=*mesh.GetLevel(level);
  NumericVector& target=*sol.GetLevel(level)->_Sol[sol.GetIndex(psiName.c_str())];
  if(!ReinitAllValid(type==2 && (finest.GetDimension()==2||finest.GetDimension()==3)
      && (!axisymmetric||finest.GetDimension()==2))) throw std::runtime_error("Reinit requires QUAD9/HEX27");
  ReinitMeshData m(finest,type);
  int ok=(m.total>0 && static_cast<unsigned long long>(m.total)<=static_cast<unsigned long long>(std::numeric_limits<PetscInt>::max())
          && target.first_local_index()==m.first && target.last_local_index()==m.last
          && original.first_local_index()==m.first && original.last_local_index()==m.last);
  for(unsigned e=finest._elementOffset[m.rank];e<finest._elementOffset[m.rank+1];++e)
    if(finest.GetElementType(e)!=m.geom || finest.GetElementDofNumber(e,type)!=m.nd || finest.GetElementDofNumber(e,2)!=m.nd) ok=0;
  if(!ReinitAllValid(ok)) throw std::runtime_error("Unsupported reinit mesh/ownership layout");
  if(m.rank==0) std::cout<<"[ReinitVolumeRule] degree=10 points="<<m.fe->GetGaussPointNumber()<<'\n';
  auto multiplier=NumericVector::build(); multiplier->init(original);
  {
    ReinitLinearSystem system;
    InitReinitSystem(m,system);
    AssembleReinitEnrichment(m,original,target,o,axisymmetric,axisCoordinate,system);
    SolveReinitSystem(m,system,"reinit_enrich_",*multiplier);
  }
  LimitReinitMultiplier(m,*multiplier);
  if(o.method==ReinitMethod::EnrichedNodal) {
    std::vector<double> nodal(m.last-m.first);
    for(unsigned i=m.first;i<m.last;++i) {
      nodal[i-m.first]=original(i)*(*multiplier)(i);
      if(!std::isfinite(nodal[i-m.first])) ok=0;
    }
    if(!ReinitAllValid(ok)) throw std::runtime_error("Nonfinite nodal reinit product");
    for(unsigned i=m.first;i<m.last;++i) target.set(i,nodal[i-m.first]);
    target.close();
  } else {
    auto projected=NumericVector::build(); projected->init(original);
    ReinitLinearSystem system;
    InitReinitSystem(m,system);
    AssembleReinitProjection(m,original,*multiplier,o,axisymmetric,axisCoordinate,system);
    SolveReinitSystem(m,system,"reinit_project_",*projected);
    target=*projected; target.close();
  }
  double elapsed=MPI_Wtime()-start, seconds=0.;
  MPI_Allreduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,m.comm);
  if(m.rank==0) std::cout<<"[Reinit] "<<ReinitMethodName(o.method)<<" seconds="<<seconds<<'\n';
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
                         double axisCoordinate) {
  try {
    const bool enriched = options.method != ReinitMethod::Geometric;
    std::unique_ptr<NumericVector> original;
    if(enriched) {
      const unsigned level = sol.GetMultilevelMesh()->GetNumberOfLevels() - 1;
      NumericVector& psi = *sol.GetLevel(level)->_Sol[sol.GetIndex(psiName.c_str())];
      original = NumericVector::build();
      original->init(psi);
      *original = psi;
      original->close();
    }

    // Existing geometric reconstruction, unchanged for all three methods.
    {
      Reinit reinit(psiName, sol, mollifier);
      reinit.farFieldReinit(markers);
      reinit.interfaceFieldReinit(bbox);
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

} // namespace ex46_reinit
