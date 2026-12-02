#pragma once

#include "TwoPhaseCommon.hpp"

CutFemWeight <TypeIO, TypeA> hex  = CutFemWeight<TypeIO, TypeA >(HEX, 5, "legendre");
CutFemWeight <TypeIO, TypeA> tet  = CutFemWeight<TypeIO, TypeA >(TET, 5, "legendre");
CutFemWeight <TypeIO, TypeA> wedge = CutFemWeight<TypeIO, TypeA >(WEDGE, 5, "legendre");
CutFemWeight <TypeIO, TypeA> quad = CutFemWeight<TypeIO, TypeA >(QUAD, 5, "legendre");
CutFemWeight <TypeIO, TypeA> tri = CutFemWeight<TypeIO, TypeA >(TRI, 5, "legendre");
CutFemWeight <TypeIO, TypeA> line = CutFemWeight<TypeIO, TypeA >(LINE, 5, "legendre");

const std::vector< CutFemWeight <TypeIO, TypeA> *> cfw = {&hex, &tet, &wedge, &quad, &tri, &line};

#include "CutFemWeight_LS.hpp"

enum class CutFemIntegration {
  Linear,
  Quadratic
};

CutFemWeight_LS<TypeIO, TypeA> hexLS(HEX, hex.GetCutFEMQuadratureOrder(), "legendre");
CutFemWeight_LS<TypeIO, TypeA> tetLS(TET, tet.GetCutFEMQuadratureOrder(), "legendre");
CutFemWeight_LS<TypeIO, TypeA> wedgeLS(WEDGE, wedge.GetCutFEMQuadratureOrder(), "legendre");
CutFemWeight_LS<TypeIO, TypeA> quadLS(QUAD, quad.GetCutFEMQuadratureOrder(), "legendre");
CutFemWeight_LS<TypeIO, TypeA> triLS(TRI, tri.GetCutFEMQuadratureOrder(), "legendre");
CutFemWeight_LS<TypeIO, TypeA> lineLS(LINE, line.GetCutFEMQuadratureOrder(), "legendre");
//
const std::vector<CutFemWeight_LS<TypeIO, TypeA>*> cfwLS = { &hexLS, &tetLS, &wedgeLS, &quadLS, &triLS, &lineLS };

// unsigned qM = 5;
// double dx = .5;
// double dtetha = 30.;
// CDWeightHEX <TypeA> hexCD0(qM, dx, dtetha);
// CDWeightQUAD <TypeA> quadCD0(qM, dx, dtetha);
// CDWeightTRI <TypeA> triCD0(qM, dx, dtetha);
//
// const std::vector< CDWeight <TypeA> *> cfCDw0 = {&hexCD0, &quadCD0, &quadCD0, &quadCD0, &triCD0};

Fem fem = Fem(hex.GetGaussQuadratureOrder(), hex.GetDimension());

unsigned surfaceMomentOrder = 13;
unsigned surfaceWeightCount = 3;
FELevelSetMoments::OuterQuadratureRules surfaceQuadratureRules;
std::unique_ptr<Fem> surfaceFem;
using SurfaceFitPrecision = cpp_bin_float_quad;

std::vector<std::unique_ptr<CutFemWeight_LS<TypeIO, SurfaceFitPrecision>>> surfaceRules;
unsigned initializedSurfaceOrder = 0;
FELevelSetMoments::OuterQuadratureRules initializedSurfaceRules;

// Initializes only mesh element types, before any assembly, and keeps the selected profile fixed.
void InitializeSurfaceQuadrature(Mesh& mesh) {
  if(!surfaceRules.empty()) {
    if(initializedSurfaceOrder != surfaceMomentOrder || !initializedSurfaceRules.SameAs(surfaceQuadratureRules)) throw std::logic_error("The initialized surface quadrature profile cannot change during assembly.");
    return;
  }
  int localGeometry[6] = {}, globalGeometry[6] = {};
  const unsigned processor = mesh.processor_id();
  for(unsigned element = mesh._elementOffset[processor]; element < mesh._elementOffset[processor+1U]; ++element) localGeometry[mesh.GetElementType(element)] = 1;
  MPI_Allreduce(localGeometry,globalGeometry,6,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  surfaceRules.resize(6);
  for(unsigned geometry = 0; geometry < 6; ++geometry) if(globalGeometry[geometry]) {
    surfaceRules[geometry].reset(new CutFemWeight_LS<TypeIO,SurfaceFitPrecision>(static_cast<GeomElType>(geometry),surfaceMomentOrder,"legendre"));
    surfaceRules[geometry]->SetDirectionValidation(0);
    surfaceRules[geometry]->SetOuterQuadratureRules(surfaceQuadratureRules);
    if(surfaceRules[geometry]->GetDimension() == 3) surfaceRules[geometry]->SetSpatialFallback(true, 50000);
  }
  initializedSurfaceOrder = surfaceMomentOrder;
  initializedSurfaceRules = surfaceQuadratureRules;

  surfaceFem.reset(new Fem(2U*surfaceMomentOrder,mesh.GetDimension()));
}
