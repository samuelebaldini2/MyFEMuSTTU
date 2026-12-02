#pragma once

#include "CutFemLevelSetData.hpp"
#include "EndpointProjection.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

inline CutFemLevelSetData::Detection& TwoPhaseCutDetection() {
  static CutFemLevelSetData::Detection mode = CutFemLevelSetData::Detection::Precise;
  return mode;
}

inline int ClassifyTwoPhaseCell(const GeomElType geom, const std::vector<double>& nodes, const unsigned depth = 12) {
  const auto mode = TwoPhaseCutDetection();
  int phase = 0;
  if(mode == CutFemLevelSetData::Detection::Boundary && CutFemLevelSetData::TryBoundaryNodalPhase(geom,nodes,phase)) return phase;
  return CutFemLevelSetData(geom,nodes,depth,mode).GetPhase();
}

inline void AppendTwoPhaseFaceMarkers(const GeomElType geom, const std::vector<double>& psi, const std::vector<std::vector<double>>& x, std::vector<std::vector<double>>& markers) {
  if(x.size() != 3 || (geom != HEX && geom != TET && geom != WEDGE)) return;
  const unsigned nFaces = geom == HEX ? 6 : (geom == TET ? 4 : 5);
  for(unsigned side = 0; side < nFaces; ++side) {
    const GeomElType shape = geom == TET || (geom == WEDGE && side >= 3) ? TRI : QUAD;
    const unsigned count = CutFemLevelSetData::NodalCount(shape,SECOND);
    const unsigned* facet = CutFemBoundaryDetection::FacetNodes(geom,side);
    std::vector<double> values(count);
    for(unsigned i = 0; i < count; ++i) values[i] = psi[facet[i]];
    const CutFemLevelSetData perimeter(shape,values,0,CutFemLevelSetData::Detection::Boundary);
    if(!perimeter.HasClosedPlanarIntersection()) continue;
    const auto& face = perimeter;
    std::vector<std::vector<long double>> points;
    for(unsigned axis = 0; axis < 2; ++axis) {
      const auto& fiber = face.GetFiberProjection(axis);
      std::vector<long double> events = {0.L,1.L}, roots;
      if(!face.GetCompensatedDiscriminantRoots(axis,0.L,1.L,roots)) FELevelSetMoments::EndpointProjection::AddRoots(fiber.discriminant,0.L,roots);
      events.insert(events.end(),roots.begin(),roots.end());
      std::vector<long double> derivative(4,0.L);
      for(unsigned i = 1; i < fiber.discriminant.size(); ++i) derivative[i-1] = i*fiber.discriminant[i];
      FELevelSetMoments::EndpointProjection::AddRoots(derivative,0.L,events);
      std::sort(events.begin(),events.end());
      events.erase(std::unique(events.begin(),events.end()),events.end());
      std::vector<long double> samples = events;
      for(unsigned i = 1; i < events.size(); ++i) samples.push_back((events[i-1]+events[i])/2);
      for(const long double u : samples) {
        if(u < 0.L || u > 1.L) continue;
        const long double upper = shape == TRI ? 1.L-u : 1.L;
        CutFemLevelSetData::LineAnalysis line;
        face.AnalyzeLocalFiber(axis,u,line);
        auto add = [&](const long double v) {
          if(v < 0.L || v > upper) return;
          std::vector<long double> p(2);
          p[axis] = v;
          p[1-axis] = u;
          points.push_back(p);
        };
        if(line.identicallyZero) add(upper/2);
        for(unsigned i = 0; i < line.rootCount; ++i) add(line.roots[i].coordinate);
        if(line.rootCount == 0 && !line.identicallyZero) {
          const auto& a = fiber.coefficients[2];
          const auto& b = fiber.coefficients[1];
          const long double av = a[0]+u*(a[1]+u*a[2]), bv = b[0]+u*(b[1]+u*b[2]);
          if(av == 0.L) continue;
          const long double v = -bv/(2*av);
          if(v < 0.L || v > upper) continue;
          std::vector<long double> p(2);
          p[axis] = v;
          p[1-axis] = u;
          if(std::abs(face.Evaluate(p)) <= 256*std::numeric_limits<long double>::epsilon()*face.GetNormalizationScale()) add(v);
        }
      }
    }
    if(points.empty()) throw std::runtime_error("Certified closed face intersection could not be localized for marker generation.");
    std::vector<CutFemLevelSetData> coord;
    for(unsigned d = 0; d < 3; ++d) {
      for(unsigned i = 0; i < count; ++i) values[i] = x[d][facet[i]];
      coord.emplace_back(shape,values,0);
    }
    for(const auto& p : points) for(unsigned d = 0; d < 3; ++d) markers[d].push_back(static_cast<double>(coord[d].Evaluate(p)));
  }
}
