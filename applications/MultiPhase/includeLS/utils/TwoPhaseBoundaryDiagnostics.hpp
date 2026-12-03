#pragma once

#include "TwoPhaseCutDetection.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// EX46: diagnostics only. All ranks must call this routine.
// Physical boundary = a face whose geometry nodes lie on a box plane.
// Supported mesh types: QUAD9 and HEX27, as used by EX46.
inline void CheckBoundaryInterfaceGeneration(
    MultiLevelSolution& mlSol,
    const std::string& psiName,
    const std::vector<double>& xMin,
    const std::vector<double>& xMax,
    const unsigned step,
    const std::string& stage,
    const std::string& prefix,
    const bool resetFile = false) {

  auto& mlMsh = *mlSol.GetMultilevelMesh();
  const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
  auto& msh = *mlMsh.GetLevel(level);
  const unsigned rank = msh.processor_id();
  const unsigned dim = msh.GetDimension();
  const unsigned psiIndex = mlSol.GetIndex(psiName.c_str());
  const unsigned psiType = mlSol.GetSolutionType(psiIndex);
  const auto& psi = *mlSol.GetLevel(level)->_Sol[psiIndex];
  const auto& xv = msh._topology->_Sol;

  if((dim != 2 && dim != 3) || psiType != 2 ||
      xMin.size() < dim || xMax.size() < dim) {
    if(rank == 0) std::cerr << "Boundary audit requires Q2 on a 2D/3D box\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
    return;
  }

  std::vector<double> tol(dim);
  for(unsigned d = 0; d < dim; ++d) {
    const double scale = std::max({std::abs(xMin[d]), std::abs(xMax[d]),
                                   xMax[d] - xMin[d]});
    tol[d] = 128. * std::numeric_limits<double>::epsilon() * scale;
  }

  const std::string file = prefix + "_rank" + std::to_string(rank) + ".tsv";
  std::ofstream out(file, resetFile ? std::ios::trunc : std::ios::app);
  if(!out) {
    std::cerr << "Cannot open boundary audit: " << file << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return;
  }
  out << std::scientific << std::setprecision(17);
  if(resetFile) {
    out << "step\tstage\trank\tmeshLevel\telement\telementLevel\tchartFace"
           "\twall\tboxMin\tboxMax\tfaceNodalPhase\tfaceBoundaryPhase"
           "\tfacePrecisePhase\tfaceClassification\tfaceStatus\trootCount"
           "\trootParameters\tfaceNodalMin\tfaceNodalMax\tfaceBernsteinMin"
           "\tfaceBernsteinMax\tcellNodalPhase\tcellActivePhase\tcellPrecisePhase"
           "\tcellClassification\tfacePsi\tcellPsi\n";
  }

  // A zero node is neither strictly positive nor strictly negative.
  auto nodalPhase = [](const std::vector<double>& v) -> int {
    const auto mm = std::minmax_element(v.begin(), v.end());
    return *mm.first > 0. ? 1 : (*mm.second < 0. ? -1 : 0);
  };
  auto printVector = [&](const auto& v) {
    for(unsigned i = 0; i < v.size(); ++i) {
      if(i) out << ',';
      out << v[i];
    }
  };

  // Per wall: faces, confirmed zero sets, uncertified faces,
  // confirmed zero sets with strictly same-sign nodes, adjacent cut cells,
  // adjacent precise candidates ignored by the active cut detector.
  constexpr unsigned nc = 6;
  std::vector<unsigned long long> local(2 * dim * nc, 0), global(local.size(), 0);

  for(unsigned e = msh._elementOffset[rank]; e < msh._elementOffset[rank + 1]; ++e) {
    const auto geom = static_cast<GeomElType>(msh.GetElementType(e));
    if(geom != (dim == 2 ? QUAD : HEX)) {
      std::cerr << "Unsupported element in boundary audit: " << e << '\n';
      MPI_Abort(MPI_COMM_WORLD, 1);
      return;
    }
    const unsigned nd = msh.GetElementDofNumber(e, psiType);
    if(nd != CutFemLevelSetData::NodalCount(geom, SECOND) ||
       nd != msh.GetElementDofNumber(e, 2u)) {
      std::cerr << "Unexpected Q2 nodal layout in boundary audit: " << e << '\n';
      MPI_Abort(MPI_COMM_WORLD, 1);
      return;
    }
    const GeomElType faceGeom = dim == 2 ? LINE : QUAD;
    const unsigned nf = CutFemLevelSetData::NodalCount(faceGeom, SECOND);
    const unsigned nFaces = 2 * dim;

    std::vector<int> walls(nFaces, -1);
    std::vector<std::vector<double>> X(dim, std::vector<double>(nd));
    for(unsigned i = 0; i < nd; ++i) {
      const unsigned xdof = msh.GetSolutionDof(i, e, 2u);
      for(unsigned d = 0; d < dim; ++d) X[d][i] = (*xv[d])(xdof);
    }

    bool onWall = false;
    for(unsigned f = 0; f < nFaces; ++f) {
      const unsigned* nodes = CutFemBoundaryDetection::FacetNodes(geom, f);
      for(unsigned d = 0; d < dim; ++d) {
        for(unsigned s = 0; s < 2; ++s) {
          const double bound = s == 0 ? xMin[d] : xMax[d];
          bool match = true;
          for(unsigned i = 0; i < nf; ++i) {
            if(std::abs(X[d][nodes[i]] - bound) > tol[d]) { match = false; break; }
          }
          if(match) { walls[f] = static_cast<int>(2*d + s); onWall = true; }
        }
      }
    }
    if(!onWall) continue;

    std::vector<double> cellPsi(nd);
    for(unsigned i = 0; i < nd; ++i) {
      cellPsi[i] = psi(msh.GetSolutionDof(i, e, psiType));
      if(!std::isfinite(cellPsi[i])) {
        std::cerr << "Nonfinite Psi near wall: rank=" << rank << " e=" << e << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return;
      }
    }
    const CutFemLevelSetData cell(geom, cellPsi, 12,
                                 CutFemLevelSetData::Detection::Precise);
    const int cellActive = ClassifyTwoPhaseCell(geom, cellPsi);
    const int cellPrecise = cell.GetPrecisePhase();
    const int cellNodal = nodalPhase(cellPsi);

    for(unsigned f = 0; f < nFaces; ++f) {
      if(walls[f] < 0) continue;
      const unsigned wall = static_cast<unsigned>(walls[f]);
      const unsigned* nodes = CutFemBoundaryDetection::FacetNodes(geom, f);
      std::vector<double> values(nf), lo(dim), hi(dim);
      for(unsigned d = 0; d < dim; ++d) lo[d] = hi[d] = X[d][nodes[0]];
      for(unsigned i = 0; i < nf; ++i) {
        values[i] = cellPsi[nodes[i]];
        for(unsigned d = 0; d < dim; ++d) {
          lo[d] = std::min(lo[d], X[d][nodes[i]]);
          hi[d] = std::max(hi[d], X[d][nodes[i]]);
        }
      }

      const CutFemLevelSetData face(faceGeom, values, 12,
                                   CutFemLevelSetData::Detection::Precise);
      const CutFemLevelSetData faceBoundary(faceGeom, values, 12,
                                           CutFemLevelSetData::Detection::Boundary);
      const int fn = nodalPhase(values);
      // The boundary detector on LINE is not needed: use the exact line roots below.
      const int fp = face.GetPrecisePhase();
      int fb = 0;
      const auto& B = face.GetBernsteinCoefficients();
      const auto bm = std::minmax_element(B.begin(), B.end());
      const auto nm = std::minmax_element(values.begin(), values.end());

      std::string status;
      int rootCount = -1; // not a meaningful quantity for a 3D face
      std::vector<long double> roots;
      bool confirmed = false;
      if(dim == 2) {
        const auto& line = face.GetLineAnalysis();
        if(line.identicallyZero) {
          rootCount = -1;
          status = "identically_zero";
          confirmed = true;
        } else {
          rootCount = static_cast<int>(line.rootCount);
          for(unsigned i = 0; i < line.rootCount; ++i) roots.push_back(line.roots[i].coordinate);
          confirmed = rootCount > 0;
          status = confirmed ? "root" : "no_root";
        }
        fb = confirmed ? 0 : fn;
      } else {
        fb = faceBoundary.GetPhase();
        if(std::all_of(values.begin(), values.end(), [](double v){return v == 0.;})) {
          status = "identically_zero"; confirmed = true;
        } else if(fb == 0) {
          status = "nodal_or_edge_zero"; confirmed = true;
        } else if(faceBoundary.HasClosedPlanarIntersection()) {
          status = "closed_face_zero"; confirmed = true;
        } else {
          status = fp == 0 ? "uncertified" : "no_root";
        }
      }

      auto* count = local.data() + wall*nc;
      ++count[0];
      if(confirmed) ++count[1];
      if(status == "uncertified") ++count[2];
      if(confirmed && fn != 0) ++count[3];
      if(cellActive == 0) ++count[4];
      if(cellActive != 0 && cellPrecise == 0) ++count[5];

      // Keep ALL physical faces, including certified bulk faces, so snapshots
      // can be compared without confusing disappearing rows with remeshing.
      out << step << '\t' << stage << '\t' << rank << '\t' << level << '\t' << e
          << '\t' << msh.el->GetElementLevel(e) << '\t' << f << '\t' << wall << '\t';
      printVector(lo); out << '\t'; printVector(hi);
      out << '\t' << fn << '\t' << fb << '\t' << fp << '\t' << face.GetClassification()
          << '\t' << status << '\t' << rootCount << '\t';
      printVector(roots);
      out << '\t' << *nm.first << '\t' << *nm.second << '\t' << *bm.first << '\t' << *bm.second
          << '\t' << cellNodal << '\t' << cellActive << '\t' << cellPrecise
          << '\t' << cell.GetClassification() << '\t';
      printVector(values); out << '\t'; printVector(cellPsi); out << '\n';
    }
  }

  out.close();
  MPI_Allreduce(local.data(), global.data(), static_cast<int>(global.size()),
                MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if(rank == 0) {
    for(unsigned w = 0; w < 2*dim; ++w) {
      const auto* c = global.data() + w*nc;
      std::cout << "[BoundaryAudit] step=" << step << " stage=" << stage
                << " wall=" << "xyz"[w/2] << (w%2 == 0 ? "min" : "max")
                << " faces=" << c[0] << " zeros=" << c[1]
                << " uncertified=" << c[2] << " hidden_zeros=" << c[3]
                << " adjacent_cut=" << c[4] << " ignored_candidates=" << c[5] << '\n';
    }
  }
}
