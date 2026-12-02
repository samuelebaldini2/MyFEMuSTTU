#include "CutFemWeight_LS.hpp"

void Check(bool condition, const std::string& description);
void CheckNear(long double actual, long double expected, long double tolerance, const std::string& description);

namespace {

void CheckBoundary(GeomElType shape, const std::vector<double>& nodes, int expected) {
  const CutFemLevelSetData field(shape,nodes,12,CutFemLevelSetData::Detection::Boundary);
  int nodalPhase = 0;
  if(CutFemLevelSetData::TryBoundaryNodalPhase(shape,nodes,nodalPhase)) Check(nodalPhase == expected,"nodal-only classifier agrees");
  Check(field.GetPhase() == expected,"boundary phase for shape "+std::to_string(shape)+" with "+std::to_string(nodes.size())+" nodes");
}

std::vector<double> FacePocket(GeomElType shape, FEOrder family, unsigned side, double offset) {
  const bool simplex = shape == TET || (shape == WEDGE && side < 3);
  const unsigned normal = simplex ? (side ? side-1 : 0) : (shape == WEDGE ? 2 : side/2);
  const unsigned first = normal == 0 ? 1 : 0, second = 3-normal-first;
  const std::vector<std::array<long double,3>>& points = CutFemLevelSetData::GetUnitReferenceNodes(shape);
  std::vector<double> values(CutFemLevelSetData::NodalCount(shape,family));
  for(unsigned n = 0; n < values.size(); ++n) {
    std::array<int,3> xyz;
    for(unsigned d = 0; d < 3; ++d) xyz[d] = std::lround(12*points[n][d]);
    const int u = xyz[first]-3, v = xyz[second]-3;
    const int height = simplex ? (side ? xyz[normal] : 12-xyz[0]-xyz[1]-(shape == TET ? xyz[2] : 0)) : ((shape == WEDGE ? side == 4 : side%2 != 0) ? 12-xyz[normal] : xyz[normal]);
    values[n] = u*u+v*v+120*height+offset;
  }
  return values;
}

void TestFacePockets() {
  for(GeomElType shape : {HEX,TET,WEDGE}) for(FEOrder family : {SERENDIPITY,SECOND}) {
    const unsigned faces = shape == HEX ? 6 : (shape == TET ? 4 : 5);
    for(unsigned side = 0; side < faces; ++side) for(double offset : {-0.125,0.0,std::ldexp(1.0,-32)}) {
      std::vector<double> nodes = FacePocket(shape,family,side,offset);
      for(int sign : {1,-1}) {
        if(sign < 0) for(double& node : nodes) node = -node;
        if(family == SECOND) nodes.back() = -sign*1.e200;
        const CutFemLevelSetData field(shape,nodes,12,CutFemLevelSetData::Detection::Boundary);
        Check(field.GetPhase() == (offset > 0 ? sign : 0),"closed face loop, tangency or near miss on "+std::to_string(shape)+"/"+std::to_string(side));
        if(offset <= 0) Check(field.DetectedFace(side) != nullptr,"retained face polynomial");
      }
    }
  }
  std::vector<double> nodes = FacePocket(HEX,SECOND,4,0);
  const double center = nodes[24];
  for(int exponent : {-700,0,700}) for(int sign : {-1,1}) {
    std::vector<double> perturbed = nodes;
    perturbed[24] = std::nextafter(center,sign < 0 ? 0. : 2*center);
    for(double& x : perturbed) x = std::ldexp(x,exponent);
    CheckBoundary(HEX,perturbed,sign > 0 ? 1 : 0);
  }
}

void TestEnclosedCuts() {
  for(GeomElType shape : {LINE,QUAD,TRI,HEX,TET,WEDGE}) for(FEOrder family : {SERENDIPITY,SECOND}) {
    if(shape == LINE && family == SERENDIPITY) continue;
    const unsigned dimension = shape == LINE ? 1 : (shape == QUAD || shape == TRI ? 2 : 3);
    const std::vector<std::array<long double,3>>& points = CutFemLevelSetData::GetUnitReferenceNodes(shape);
    for(int sign : {-1,1}) {
      std::vector<double> nodes(CutFemLevelSetData::NodalCount(shape,family));
      for(unsigned n = 0; n < nodes.size(); ++n) {
        double radius2 = 0;
        for(unsigned d = 0; d < dimension; ++d) { const double r = std::lround(12*points[n][d])-2; radius2 += r*r; }
        nodes[n] = sign*(radius2-0.25);
        Check(sign*nodes[n] > 0,"enclosed interface between same-sign interpolation nodes");
      }
      const CutFemLevelSetData coarse(shape,nodes,12,CutFemLevelSetData::Detection::Boundary);
      Check(coarse.GetPhase() == sign && coarse.GetPrecisePhase() == 0,"both policies for an off-node interior bubble");
      CheckNear(coarse.Evaluate(std::vector<long double>(dimension,1.0L/6)),-0.25L*sign,1.e-12L,"enclosed original polynomial is preserved");
    }
  }
}

void TestHigherDegreeFaceContacts() {
  for(GeomElType shape : {HEX,TET,WEDGE}) for(double shift : {-0.125,0.,0.125}) {
    const bool square = shape == HEX;
    const std::vector<std::array<long double,3>>& points = CutFemLevelSetData::GetUnitReferenceNodes(shape);
    std::vector<double> values(points.size());
    for(unsigned n = 0; n < values.size(); ++n) {
      const int x = std::lround(12*points[n][0]), y = std::lround(12*points[n][1]), z = std::lround(12*points[n][2]);
      const int u = x-3, v = y-3;
      values[n] = square ? u*u+(x+1)*(x+1)*v*v+2500*z+shift : 16*(u*u+v*v)+u*v*(12-x-y)+2500*z+shift;
    }
    CheckBoundary(shape,values,shift > 0 ? 1 : 0);
  }
}

void TestWholeCellWeights() {
  for(GeomElType shape : {LINE,QUAD,TRI,HEX,TET,WEDGE}) {
    CutFemWeight_LS<double,boost::multiprecision::cpp_bin_float_quad> rule(shape,2,"legendre");
    for(int sign : {-1,1}) {
      std::vector<double> nodes(CutFemLevelSetData::NodalCount(shape,SECOND),sign);
      nodes.back() = -sign;
      const CutFemLevelSetData boundary(shape,nodes,12,CutFemLevelSetData::Detection::Boundary);
      std::vector<double> volume, surface;
      rule.GetWeightsFromLevelSetData(boundary,volume,surface);
      for(unsigned i = 0; i < volume.size(); ++i) {
        CheckNear(volume[i],sign > 0 ? 1.0L : 0.0L,2.e-12L,"full or empty coarse volume correction");
        CheckNear(surface[i],0.0L,2.e-12L,"enclosed interface removed from surface correction");
      }
      if(shape == LINE) {
        const CutFemLevelSetData precise(shape,nodes,12);
        rule.GetWeightsFromLevelSetData(precise,volume,surface);
        std::vector<long double> moments, delta;
        rule.GetLastIntegratedMoments(moments,delta);
        const long double length = 1/std::sqrt(2.0L);
        CheckNear(moments[0],sign > 0 ? 1-length : length,2.e-12L,"precise LINE3 retains the analytic enclosed-phase length");
        rule.GetWeightsFromLevelSetData(boundary,volume,surface);
        CheckNear(surface[0],0.0L,2.e-12L,"changing the coarse policy on identical nodes invalidates the weight selection");
      }
    }
  }
}

void TestBoundaryWeights() {
  for(GeomElType shape : {QUAD,HEX,TET,WEDGE}) {
    std::vector<double> nodes = shape == QUAD ? std::vector<double>{1,1,1,1,1,1,1,1,1} : FacePocket(shape,SECOND,0,-0.5);
    if(shape == QUAD) {
      const std::vector<std::array<long double,3>>& points = CutFemLevelSetData::GetUnitReferenceNodes(shape);
      for(unsigned n = 0; n < nodes.size(); ++n) nodes[n] = (4*points[n][1]-1)*(4*points[n][1]-1)+points[n][0]-0.25;
    }
    const CutFemLevelSetData cached(shape,nodes,12,CutFemLevelSetData::Detection::Boundary), original(shape,nodes,12);
    Check(cached.HasDetectionTraces() && cached.IsCutCandidate(),"cut with reusable boundary data");
    CutFemWeight_LS<double,boost::multiprecision::cpp_bin_float_quad> rule(shape,2,"legendre");
    std::vector<double> volume, surface, refVolume, refSurface;
    rule.GetWeightsFromLevelSetData(original,refVolume,refSurface,1.e-8,1.e-8);
    rule.ClearCache();
    rule.GetWeightsFromLevelSetData(cached,volume,surface,1.e-8,1.e-8);
    for(unsigned i = 0; i < volume.size(); ++i) {
      CheckNear(volume[i],refVolume[i],2.e-8L,"prepared boundary volume weights");
      CheckNear(surface[i],refSurface[i],2.e-8L,"prepared boundary surface weights");
    }

    if(shape == QUAD) continue;
    const std::vector<std::array<long double,3>>& points = CutFemLevelSetData::GetUnitReferenceNodes(shape);
    std::vector<std::vector<double>> coordinates(3,std::vector<double>(points.size()));
    for(unsigned i = 0; i < points.size(); ++i) {
      coordinates[0][i] = points[i][0]+points[i][1]*points[i][2]/16;
      coordinates[1][i] = points[i][1]-points[i][0]/8;
      coordinates[2][i] = points[i][2]+points[i][1]/4;
    }
    std::vector<std::vector<double>> normals, refNormals;
    rule.ClearCache();
    rule.GetTangentialAndNormalSurfaceWeightsFromLevelSetData(original,coordinates,refVolume,refSurface,refNormals,1.e-8,1.e-8);
    rule.ClearCache();
    rule.GetTangentialAndNormalSurfaceWeightsFromLevelSetData(cached,coordinates,volume,surface,normals,1.e-8,1.e-8);
    for(unsigned i = 0; i < volume.size(); ++i) {
      CheckNear(volume[i],refVolume[i],2.e-8L,"prepared mapped volume correction");
      CheckNear(surface[i],refSurface[i],2.e-8L,"prepared tangential correction");
      for(unsigned d = 0; d < 3; ++d) CheckNear(normals[d][i],refNormals[d][i],2.e-8L,"prepared signed-normal correction");
    }
  }
}

}

void TestBoundaryDetection() {
  Check(CutFemLevelSetData::DetectionAtLevel(0) == CutFemLevelSetData::Detection::Boundary && CutFemLevelSetData::DetectionAtLevel(1) == CutFemLevelSetData::Detection::Precise,"level-zero policy selection");
  for(GeomElType shape : {LINE,TRI,QUAD,TET,WEDGE,HEX}) for(FEOrder family : {FIRST,SERENDIPITY,SECOND}) {
    if(shape == LINE && family == SERENDIPITY) continue;
    const unsigned count = CutFemLevelSetData::NodalCount(shape,family);
    for(int sign : {-1,1}) {
      std::vector<double> nodes(count,sign);
      CheckBoundary(shape,nodes,sign);
      for(unsigned n = 0; n < count-(family == SECOND); ++n) {
        nodes[n] = 0; CheckBoundary(shape,nodes,0);
        nodes[n] = -sign; CheckBoundary(shape,nodes,0);
        nodes[n] = sign;
      }
      if(family == SECOND) {
        for(double center : {-1.e280,0.,1.e280}) {
          nodes.back() = center;
          CutFemLevelSetData data(shape,nodes,12,CutFemLevelSetData::Detection::Boundary);
          Check(data.GetPhase() == sign && !data.HasPowerCoefficients() && !data.HasDetectionTraces(),"uniform boundary fast path independent of the interior node");
          data.Reset(shape,nodes,12);
          Check(data.GetPhase() == CutFemLevelSetData(shape,nodes,12).GetPhase(),"precise classification after boundary mode");
          if(sign*center <= 0) Check(data.IsCutCandidate(),"precise mode retains an interior bubble or contact");
          data.Reset(shape,nodes,12,CutFemLevelSetData::Detection::Boundary);
          Check(data.GetPhase() == sign,"switch back to boundary mode");
        }
      }
    }
  }
  TestEnclosedCuts();
  TestFacePockets();
  TestHigherDegreeFaceContacts();
  TestWholeCellWeights();
  std::vector<double> nodes = {1,1,9,9,1,1,9,1,-100};
  CutFemLevelSetData data(QUAD,nodes,12,CutFemLevelSetData::Detection::Boundary);
  std::vector<long double> roots;
  Check(data.GetPhase() == 0 && data.AppendDetectedEdgeRoots(0,1,0,1,roots) && roots.size() == 1 && roots[0] == 0.25L,"double edge root reused in integration coordinates");
  const CutFemLevelSetData saved = data;
  nodes[7] = std::nextafter(1.,2.);
  nodes[5] = nodes[7];
  data.Reset(QUAD,nodes,12,CutFemLevelSetData::Detection::Boundary);
  Check(data.GetPhase() == 1 && saved.GetPhase() == 0,"one ULP edge near miss and record invalidation");
  CutFemLevelSetData slice;
  saved.Restrict(0,0.0L,slice);
  Check(slice.GetPrecisePhase() == 0,"cut trace retains precise slice policy");
  std::vector<double> hex;
  for(const std::array<long double,3>& point : CutFemLevelSetData::GetUnitReferenceNodes(HEX)) hex.push_back((4*point[1]-1)*(4*point[1]-1)+3*(point[0]+point[2])-0.0625);
  const CutFemLevelSetData cell(HEX,hex,12,CutFemLevelSetData::Detection::Boundary);
  roots.clear();
  Check(cell.GetPhase() == 0 && cell.AppendDetectedFaceEdgeRoots(0,2,1,0,1,roots) && roots == std::vector<long double>{0.1875L,0.3125L},"two roots of a shared spatial edge");
  roots.clear();
  Check(cell.AppendDetectedFaceEdgeRoots(4,0,1,0.25L,1,roots) && roots == std::vector<long double>{0.3125L},"the adjacent face reuses the same edge in its own chart");
  TestBoundaryWeights();
}
