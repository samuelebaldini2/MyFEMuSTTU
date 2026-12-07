#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <numeric>
#include <limits>
#include <utility>

#include "MultiLevelSolution.hpp"

#include "BBoxToIel.hpp"
#include "FemProjection.hpp"
#include "KDTree.hpp"
#include "LevelMarkers.hpp"
#include "Mollifier.hpp"
#include "MyVector.hpp"
#include "ReinitProjectionStep.hpp"
#include "ClosestPointReinitFemus.hpp"
#include <set>

using namespace femus;

class Reinit {
  public:
    Reinit(std::string name, MultiLevelSolution &mlSol, const Mollifier &m)
      : _name(name), _mlSol(mlSol), _m(m) {
      _el_proj[0].reset(new Hex27Projection());
      _el_proj[1].reset(new Tet15Projection());
      _el_proj[2].reset(new Wedge21Projection());
      _el_proj[3].reset(new Quad9Projection());
      _el_proj[4].reset(new Tri7Projection());
      _el_proj[5].reset(new Line3Projection());

      MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();

      _mlSol1.Build(&mlMsh);
      _mlSol1.AddSolution("Psi", LAGRANGE, SECOND);
      _mlSol1.Initialize("All");
    }

    struct DofPair {
      unsigned meshDof;
      unsigned solDof;
    };

    void farFieldReinit(const std::vector<MyVector<double>> &markers,
                        const MyVector<int>* markerElements = nullptr,
                        const std::vector<double>& xMin = {},
                        const std::vector<double>& xMax = {}) {

      int my_rank, nprocs;
      MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
      MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

      MultiLevelMesh &mlMsh = *_mlSol.GetMultilevelMesh();
      const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
      Mesh &msh = *mlMsh.GetLevel(level);
      const unsigned dim = msh.GetDimension();
      Solution &solR = *_mlSol.GetLevel(level);
      Solution &solW = *_mlSol1.GetLevel(level);
      const unsigned mesh_proc = msh.processor_id();
      if (mesh_proc != my_rank)
        throw std::runtime_error("Mesh processor ID does not match MPI rank");

      const unsigned solIndex = _mlSol.GetIndex(_name.c_str());
      const unsigned solType = _mlSol.GetSolutionType(_name.c_str());
      const unsigned xType = 2u;
      int n_local = markers[0].end() - markers[0].begin();
      const unsigned markerStride = dim + (markerElements ? 1u : 0u);
      if(markerElements && (markerElements->begin()!=markers[0].begin() ||
                            markerElements->end()!=markers[0].end() || solType!=2 ||
                            (dim!=2 && dim!=3)))
        throw std::runtime_error("ClosestPoint: inconsistent marker IDs or Q2 layout");

      // >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
      // compute query points
      auto &xv = msh._topology->_Sol;
      auto &solVecR = solR._Sol[solIndex];
      auto &solVecW = solW._Sol[_mlSol1.GetIndex("Psi")];
      const unsigned offset = msh._elementOffset[my_rank];
      const unsigned offsetp1 = msh._elementOffset[my_rank + 1];
      const unsigned solOffset = msh._dofOffset[solType][my_rank];
      const unsigned solOffsetp1 = msh._dofOffset[solType][my_rank + 1];

      std::vector<DofPair> dof_pairs;

      for (unsigned iel = offset; iel < offsetp1; ++iel) {
        const unsigned nDof = msh.GetElementDofNumber(iel, solType);
        for (unsigned i = 0; i < nDof; ++i) {
          if (msh.GetSolutionDof(i, iel, solType) >= solOffset &&
              msh.GetSolutionDof(i, iel, solType) < solOffsetp1)
            dof_pairs.push_back({msh.GetSolutionDof(i, iel, xType),
                                 msh.GetSolutionDof(i, iel, solType)});
        }
      }
      std::sort(dof_pairs.begin(), dof_pairs.end(),
      [](const DofPair & a, const DofPair & b) {
        return a.meshDof < b.meshDof;
      });
      dof_pairs.erase(std::unique(dof_pairs.begin(), dof_pairs.end(),
      [](const DofPair & a, const DofPair & b) {
        return a.meshDof == b.meshDof;
      }),
      dof_pairs.end());

      const unsigned nq = dof_pairs.size();
      // Match interfaceFieldReinit's selection: owned nodes incident to a leaf
      // on the maximum mesh level. All other nodes retain far-field distances.
      std::set<unsigned> closestPointDofs, closestPointLocalCutDofs;
      std::vector<closest_point_reinit::Query> closestPointQueries;
      if(markerElements) {
        for(unsigned e=offset;e<offsetp1;++e) {
          if(msh.el->GetElementLevel(e)!=level) continue;
          const unsigned n=msh.GetElementDofNumber(e,solType);
          for(unsigned j=0;j<n;++j) {
            unsigned id=msh.GetSolutionDof(j,e,solType);
            if(id>=solOffset && id<solOffsetp1) closestPointDofs.insert(id);
          }
        }
        // Diagnostic only: mark owned nodes of locally sampled cut cells.
        // A cut cell owned by another rank is not included in this counter.
        std::set<unsigned> localCutCells;
        for(unsigned j=markerElements->begin();j<markerElements->end();++j) {
          const int e=(*markerElements)[j];
          if(e>=0 && static_cast<unsigned>(e)>=offset && static_cast<unsigned>(e)<offsetp1)
            localCutCells.insert(static_cast<unsigned>(e));
        }
        for(unsigned e:localCutCells)
          for(unsigned j=0;j<msh.GetElementDofNumber(e,solType);++j) {
            const unsigned id=msh.GetSolutionDof(j,e,solType);
            if(id>=solOffset && id<solOffsetp1) closestPointLocalCutDofs.insert(id);
          }
        closestPointQueries.reserve(closestPointDofs.size());
      }
      // <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

      // >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
      // compute bounding sphere of local points

      // baricenter of the local subdomain -> center of the sphere
      std::vector<double> c(dim, 0.);
      double r = 0.0;

      if (!dof_pairs.empty()) {
        // find farest point B from first dof A
        auto first_dof = dof_pairs.front().meshDof;

        double max_d2 = -1.0;
        size_t far_dof_B = first_dof;

        for (const auto idx : dof_pairs) {
          double d2 = 0.0;
          for (int idim = 0; idim < dim; idim++) {
            double diff = (*xv[idim])(idx.meshDof) - (*xv[idim])(first_dof);
            d2 += diff * diff;
          }
          if (d2 > max_d2) {
            max_d2 = d2;
            far_dof_B = idx.meshDof;
          }
        }

        // find farest point C from B
        max_d2 = -1.0;
        size_t far_dof_C = far_dof_B;
        for (const auto idx : dof_pairs) {
          double d2 = 0.0;
          for (int idim = 0; idim < dim; idim++) {
            double diff = (*xv[idim])(idx.meshDof) - (*xv[idim])(far_dof_B);
            d2 += diff * diff;
          }
          if (d2 > max_d2) {
            max_d2 = d2;
            far_dof_C = idx.meshDof;
          }
        }

        // initialize center as (B+C)/2 and radius as ||B-C||/2
        r = std::sqrt(max_d2) / 2.0;
        for (int idim = 0; idim < dim; idim++) {
          c[idim] = ((*xv[idim])(far_dof_B) + (*xv[idim])(far_dof_C)) * 0.5;
        }

        // correct sphere to contain all points
        for (const auto idx : dof_pairs) {
          double d2 = 0.0;
          for (int idim = 0; idim < dim; idim++) {
            double dist = (*xv[idim])(idx.meshDof) - c[idim];
            d2 += dist * dist;
          }

          if (d2 > r * r) {
            double d = std::sqrt(d2);
            double r_new = (r + d) * 0.5;
            double alpha = (r_new - r) / d;

            for (int idim = 0; idim < dim; idim++) {
              double dist = (*xv[idim])(idx.meshDof) - c[idim];
              c[idim] += dist * alpha;
            }
            r = r_new;
          }
        }
      }
      // <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

      // >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
      // gather relevant markers for this rank

      // Allgather bounding spheres on all ranks
      const int sphere_stride = dim + 1;
      std::vector<double> sphere_sendbuf(sphere_stride);
      for (int idim = 0; idim < dim; idim++) {
        sphere_sendbuf[idim] = c[idim];
      }
      sphere_sendbuf[dim] = r;

      std::vector<double> sphere_recvbuf(nprocs * sphere_stride);

      MPI_Allgather(sphere_sendbuf.data(), sphere_stride, MPI_DOUBLE,
                    sphere_recvbuf.data(), sphere_stride, MPI_DOUBLE,
                    MPI_COMM_WORLD);

      // Accessor lambda
      auto center = [&](int p, int d) -> double {
        return sphere_recvbuf[p * sphere_stride + d];
      };
      auto radius = [&](int p) -> double {
        return sphere_recvbuf[p * sphere_stride + dim];
      };

      // compute min (max distance) S of local markers from each sphere
      const unsigned b = markers[0].begin();
      std::vector<double> local_min_dist2(
        nprocs, std::numeric_limits<double>::infinity());

      for (int iproc = 0; iproc < nprocs; ++iproc) {
        double r_p = radius(iproc);
        for (int imarker = 0; imarker < n_local; ++imarker) {
          double d2 = 0.0;
          for (int idim = 0; idim < dim; idim++) {
            double dist = markers[idim][b + imarker] - center(iproc, idim);
            d2 += dist * dist;
          }
          local_min_dist2[iproc] = std::min(local_min_dist2[iproc], d2);
        }
      }

      std::vector<double> global_min_dist2(nprocs);
      MPI_Allreduce(local_min_dist2.data(), global_min_dist2.data(), nprocs,
                    MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);

      std::vector<double> S(nprocs);
      for (int p = 0; p < nprocs; ++p)
        S[p] = std::sqrt(global_min_dist2[p]) + radius(p);

      // select markers for each ranks
      //
      // we will send markers to the interested rank using MPI_Alltoallv
      //
      // int MPI_Alltoallv(const void *sendbuf, const int sendcounts[], const int
      // sdispls[], MPI_Datatype sendtype,
      //                   void *recvbuf, const int recvcounts[], const int
      //                   rdispls[], MPI_Datatype recvtype, MPI_Comm
      //                   MPI_COMM_WORLD)
      //
      // - sendbuf contains the data to send
      // - sendcounts[iproc] contain the number of elements to send from my_rank
      // to iproc
      // - sdispls[iproc] contain the displacement in sendbuf from which to take
      // the data to send to iproc
      //    : sendbuf[sdispls[iproc]:sdispls[iproc]+sendcounts[iproc]]
      // - recvbuf is the buffer to receive data from other ranks
      // - recvcounts[iproc] contain the number of elements that my_rank will
      // receive from iproc
      // - rdispls[iproc] contain the displacement in recvbuf at which to place
      // the incoming data from iproc
      //    : recvbuf[rdispls[iproc]:rdispls[iproc]+recvcounts[iproc]]
      //
      // we first compute sendcounts and recvcounts
      std::vector<int> sendcounts(nprocs, 0);

      for (int imarker = 0; imarker < n_local; ++imarker) {
        for (int iproc = 0; iproc < nprocs; iproc++) {
          double d2 = 0.0;
          for (int idim = 0; idim < dim; idim++) {
            double dist = markers[idim][b + imarker] - center(iproc, idim);
            d2 += dist * dist;
          }
          if (sqrt(d2) - radius(iproc) <= S[iproc]) {
            sendcounts[iproc] += markerStride;
          }
        }
      }

      // sendcounts[iproc] contain the number of double that my_rank will send to
      // iproc recvcounts[iproc] contain the number of double that my_rank will
      // receive from iproc MPI_Alltoall works as a transpose of the sendcounts
      // matrix
      std::vector<int> recvcounts(nprocs);
      MPI_Alltoall(sendcounts.data(), 1, MPI_INT, recvcounts.data(), 1, MPI_INT,
                   MPI_COMM_WORLD);

      // now we compute displacements for writing and riding the send and receive
      // buffers
      std::vector<int> sdispls(nprocs, 0), rdispls(nprocs, 0);
      for (int p = 1; p < nprocs; ++p) {
        sdispls[p] = sdispls[p - 1] + sendcounts[p - 1];
        rdispls[p] = rdispls[p - 1] + recvcounts[p - 1];
      }
      const int total_send = sdispls[nprocs - 1] + sendcounts[nprocs - 1];
      const int total_recv = rdispls[nprocs - 1] + recvcounts[nprocs - 1];

      // now we fill the send buffer
      std::vector<double> sendbuf(total_send);
      std::vector<int> fill_offset = sdispls;

      for (int imarker = 0; imarker < n_local; ++imarker) {
        for (int iproc = 0; iproc < nprocs; iproc++) {
          double d2 = 0.0;
          for (int idim = 0; idim < dim; idim++) {
            double dist = markers[idim][b + imarker] - center(iproc, idim);
            d2 += dist * dist;
          }
          if (sqrt(d2) - radius(iproc) <= S[iproc]) {
            for (int idim = 0; idim < dim; idim++) {
              sendbuf[fill_offset[iproc]++] = markers[idim][b + imarker];
            }
            if(markerElements)
              sendbuf[fill_offset[iproc]++] = static_cast<double>((*markerElements)[b+imarker]);
          }
        }
      }

      // now we can perform the alltoallv
      std::vector<double> recvbuf(total_recv);
      MPI_Alltoallv(sendbuf.data(), sendcounts.data(), sdispls.data(), MPI_DOUBLE,
                    recvbuf.data(), recvcounts.data(), rdispls.data(), MPI_DOUBLE,
                    MPI_COMM_WORLD);

      // finally we reconstruct the received markers
      if(total_recv % markerStride) throw std::runtime_error("ClosestPoint malformed marker exchange");
      const int total_markers_recv = total_recv / markerStride;

      std::vector<std::vector<double>> local_markers(
                                      dim, std::vector<double>(total_markers_recv));
      std::vector<int> localMarkerElements;
      if(markerElements) localMarkerElements.resize(total_markers_recv);
      for (int im = 0; im < total_markers_recv; ++im) {
        for (unsigned d = 0; d < dim; ++d)
          local_markers[d][im] = recvbuf[im * markerStride + d];
        if(markerElements) localMarkerElements[im] = static_cast<int>(recvbuf[im*markerStride+dim]);
      }
      // <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

      // >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
      // Perform KDTree search
      const auto markers_aos = soaToAos(local_markers);

      KDTreeRT kdtree(dim);
      kdtree.build(markers_aos);

      std::vector<std::size_t> nearest_marker(
        nq, std::numeric_limits<std::size_t>::max());
      std::vector<double> nearest_dist2(nq,
                                        std::numeric_limits<double>::infinity());

      for (std::size_t i = 0; i < nq; ++i) {
        std::array<double, 3> p{0.0, 0.0, 0.0};
        for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a)
          p[a] = (*xv[a])(dof_pairs[i].meshDof);

        const bool polish = markerElements && closestPointDofs.count(dof_pairs[i].solDof);
        // Use the same marker cloud; inspect up to 16 nearest available
        // samples, keeping at most four distinct parent cells.
        auto knn_res = kdtree.knn(p, polish ? 16u : 1u);
        const auto &idx = knn_res.first;
        const auto &dist2 = knn_res.second;

        if (idx.empty())
          throw std::runtime_error("empty search");

        const std::size_t j = idx[0];
        nearest_marker[i] = j;
        nearest_dist2[i] = dist2[0];

        const double dist = std::sqrt(dist2[0]);
        double sign = ((*solVecR)(dof_pairs[i].solDof) > 0) ? 1.0 : -1.0;

        const unsigned dof = dof_pairs[i].solDof;
        const double original=(*solVecR)(dof);
        solVecW->set(dof, markerElements && original==0. ? 0. : dist*sign);
        if(polish) {
          closest_point_reinit::Query query{dof,p,{}};
          query.localCut=closestPointLocalCutDofs.count(dof)!=0;
          std::set<unsigned> used;
          // The first KDTree entry still defines the backup distance, even
          // for an inflow marker (element=-1). Only real cells seed Newton.
          for(std::size_t markerIndex:idx) {
            const int e=localMarkerElements[markerIndex];
            if(e<0 || !used.insert(static_cast<unsigned>(e)).second) continue;
            query.seeds.push_back({static_cast<unsigned>(e),markers_aos[markerIndex]});
            if(query.seeds.size()==4) break;
          }
          closestPointQueries.push_back(std::move(query));
        }
      }
      solVecW->close();
      if(markerElements) {
        // Lazy expansion only for nodes for which the first KKT pass failed.
        // Retain the first-pass candidates, add up to 12 total distinct cells.
        // Dense clouds can put all 64 nearest markers in one cell, so grow
        // the search to at most 512 available samples if necessary.
        auto expandClosestPointSeeds = [&](const closest_point_reinit::Query& q) {
          std::vector<closest_point_reinit::Seed> extra;
          std::set<unsigned> used;
          for(const auto& seed:q.seeds) used.insert(seed.element);
          for(unsigned k=64;k<=512 && used.size()<12;k*=2) {
            const auto candidates=kdtree.knn(q.point,k);
            for(std::size_t j:candidates.first) {
              const int e=localMarkerElements[j];
              if(e<0 || !used.insert(static_cast<unsigned>(e)).second) continue;
              extra.push_back({static_cast<unsigned>(e),markers_aos[j]});
              if(used.size()>=12) break;
            }
            if(candidates.first.size()<k) break;
          }
          return extra;
        };
        closest_point_reinit::Polish(msh,*solVecR,*solVecW,closestPointQueries,
                                    xMin,xMax,expandClosestPointSeeds);
      }
      // <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    }

    void interfaceFieldReinit(BBoxToIel &bbox, const std::vector<double>& xMin = {}, const std::vector<double>& xMax = {}) {
      using namespace reinit_projection;
      int rank;
      MPI_Comm_rank(MPI_COMM_WORLD,&rank);
      MultiLevelMesh &mlMsh = *_mlSol.GetMultilevelMesh();
      const unsigned level = mlMsh.GetNumberOfLevels()-1u;
      Mesh &msh = *mlMsh.GetLevel(level);
      const unsigned dim = msh.GetDimension();
      const unsigned solIndex = _mlSol.GetIndex(_name.c_str());
      const unsigned solType = _mlSol.GetSolutionType(_name.c_str());
      if(dim<1 || dim>3 || solType!=2 || bbox.GetLevel()>level || xMin.empty()!=xMax.empty() || (!xMin.empty() && (xMin.size()<dim || xMax.size()<dim))) throw std::runtime_error("Invalid Q2 reinit projection configuration");
      if(!xMin.empty()) for(unsigned d=0;d<dim;++d) if(!std::isfinite(xMin[d]) || !std::isfinite(xMax[d]) || !(xMin[d]<xMax[d])) throw std::runtime_error("Invalid reinit box bounds");
      auto &xv = msh._topology->_Sol;
      auto &solVecR = _mlSol.GetLevel(level)->_Sol[solIndex];
      auto &solVecW = _mlSol1.GetLevel(level)->_Sol[_mlSol1.GetIndex("Psi")];
      bbox.SetMesh(mlMsh.GetLevel(bbox.GetLevel()));
      const unsigned bboxLevels = level+1u-bbox.GetLevel();
      const unsigned maxSteps=50, maxBacktracks=16;
      const double absoluteTol=dim==2?1.e-8:1.e-6;
      std::vector<MyVector<double>> X1;
      std::vector<unsigned> offsets;
      const auto dofPairs=GetMaxLevelSolutionPoints(_mlSol,_name,X1,offsets);
      struct State {
        Point base={{0.,0.,0.}}, full={{0.,0.,0.}};
        double residual=0., fraction=1.;
        unsigned steps=0, backtracks=0;
        bool pending=false;
      };
      std::vector<State> states(dofPairs.size());
      std::vector<std::pair<unsigned,double>> updates;
      std::vector<unsigned> activeIds(dofPairs.size());
      std::iota(activeIds.begin(),activeIds.end(),0u);
      // counts: initial, converged, improved distance, localization/nonfinite
      // fallback, stalled gradient/step, line-search failure, iteration limit,
      // backtracking trials, localization trial failures, nonfinite trial failures.
      unsigned long long counts[10]={}, totals[10]={};
      counts[0]=activeIds.size();
      unsigned long long globalActive=0, localActive=activeIds.size();
      MPI_Allreduce(&localActive,&globalActive,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
      unsigned iteration=0;
      while(globalActive) {
        ++iteration;
        LevelMarkers l0;
        std::vector<LevelMarkers> lX(bboxLevels);
        bbox.GetInverseMappingOnCoarseLevel(X1,l0,lX[0]);
        for(unsigned k=1;k<bboxLevels;++k) bbox.Project(mlMsh,lX[k-1],lX[k]);
        LevelMarkers &top=lX.back();
        auto &Xi=top.GetLocalCoordinates();
        auto &Iel=top.GetElements();
        // psi, residual tolerance, reconstructed point, proposed trial, h.
        const unsigned nFields=3+2*dim;
        std::vector<std::vector<double>> fields(nFields,std::vector<double>(Iel.end()-Iel.begin(),std::numeric_limits<double>::quiet_NaN()));
        std::vector<double> xi(dim),phi,dphi;
        for(unsigned ip=Iel.begin();ip<Iel.end();++ip) {
          const unsigned e=Iel[ip], n=msh.GetElementDofNumber(e,solType), jlocal=ip-Iel.begin();
          const unsigned geom=msh.GetElementType(e);
          if(n!=msh.GetElementDofNumber(e,2)) throw std::runtime_error("Inconsistent reinit geometry and Q2 basis");
          std::vector<std::vector<double>> coord(dim,std::vector<double>(n));
          std::vector<double> nodal(n);
          double scale=0., h=std::numeric_limits<double>::max();
          bool valid=true;
          for(unsigned d=0;d<dim;++d) { xi[d]=Xi[d][ip]; valid=valid&&std::isfinite(xi[d]); }
          for(unsigned j=0;j<n;++j) {
            nodal[j]=(*solVecR)(msh.GetSolutionDof(j,e,solType));
            valid=valid&&std::isfinite(nodal[j]); scale=std::max(scale,std::abs(nodal[j]));
            const unsigned xdof=msh.GetSolutionDof(j,e,2);
            for(unsigned d=0;d<dim;++d) { coord[d][j]=(*xv[d])(xdof); valid=valid&&std::isfinite(coord[d][j]); }
          }
          if(!valid) continue;
          for(unsigned d=0;d<dim;++d) { const auto mm=std::minmax_element(coord[d].begin(),coord[d].end()); h=std::min(h,*mm.second-*mm.first); }
          if(!(h>0.) || !std::isfinite(h)) continue;
          phi.assign(n,0.); dphi.assign(n*dim,0.);
          double weight=0.;
          _el_proj[geom]->fem().Jacobian(coord,xi,weight,phi,dphi);
          if(!std::isfinite(weight) || weight<=0. || phi.size()!=n || dphi.size()!=n*dim) continue;
          double value=0.; Point gradient={{0.,0.,0.}}, point={{0.,0.,0.}}, trial;
          for(unsigned j=0;j<n;++j) {
            value+=phi[j]*nodal[j];
            for(unsigned d=0;d<dim;++d) { gradient[d]+=dphi[j*dim+d]*nodal[j]; point[d]+=phi[j]*coord[d][j]; }
          }
          if(!std::isfinite(value) || !Inside(point,dim,xMin,xMax)) continue;
          if(!MakeTrial(point,gradient,value,scale,h,dim,xMin,xMax,trial)) trial=point;
          fields[0][jlocal]=value;
          fields[1][jlocal]=ResidualTolerance(scale,absoluteTol);
          fields[2+2*dim][jlocal]=h;
          for(unsigned d=0;d<dim;++d) { fields[2+d][jlocal]=point[d]; fields[2+dim+d][jlocal]=trial[d]; }
        }
        top.GetFields().resize(nFields);
        for(unsigned j=0;j<nFields;++j) top.GetFields()[j].buildFromLocal(fields[j]);
        std::vector<std::vector<double>> received,sent;
        for(int l=static_cast<int>(bboxLevels)-1;l>=1;--l) {
          lX[l].RebuildLocalFromField(received,nFields,true);
          lX[l-1].SendLocalField(received,sent);
          lX[l-1].RebuildFieldFromLocal(sent,nFields,true);
        }
        lX[0].RebuildLocalFromField(received,nFields,true);
        l0.SendLocalField(received,sent);
        l0.RebuildFieldFromLocal(sent,nFields,true);
        const auto &data=l0.GetFields();
        const auto &inside=l0.GetPointInsideDomain();
        std::vector<unsigned> nextIds;
        std::vector<std::vector<double>> next(dim);
        for(unsigned i=X1[0].begin();i<X1[0].end();++i) {
          const unsigned p=i-X1[0].begin(), id=activeIds[p];
          auto &state=states[id];
          Point current={{0.,0.,0.}}, mapped={{0.,0.,0.}}, trial={{0.,0.,0.}};
          for(unsigned d=0;d<dim;++d) current[d]=X1[d][i];
          const double value=data[0][i], tolerance=data[1][i], h=data[2+2*dim][i];
          bool valid=inside[p] && std::isfinite(value) && std::isfinite(tolerance) && tolerance>=0. && std::isfinite(h) && h>0. && Inside(current,dim,xMin,xMax);
          for(unsigned d=0;d<dim;++d) {
            mapped[d]=data[2+d][i]; trial[d]=data[2+dim+d][i];
            const double scale=std::max(h,std::abs(current[d]));
            valid=valid&&std::isfinite(mapped[d])&&std::abs(mapped[d]-current[d])<=1.e-12*scale;
          }
          if(!inside[p]) ++counts[8]; else if(!valid) ++counts[9];
          const double residual=std::abs(value);
          const bool root=valid && residual<=tolerance;
          auto queue=[&](const Point& x) { nextIds.push_back(id); for(unsigned d=0;d<dim;++d) next[d].push_back(x[d]); };
          if(state.pending && (!valid || (!root && !(residual<state.residual)))) {
            if(state.backtracks>=maxBacktracks) { ++counts[5]; continue; }
            state.fraction*=0.5; ++state.backtracks;
            const Point retry=Backtrack(state.base,state.full,state.fraction,dim);
            if(!Inside(retry,dim,xMin,xMax) || !Different(retry,state.base,dim)) { ++counts[5]; continue; }
            ++counts[7]; queue(retry); continue;
          }
          if(!valid) { ++counts[3]; continue; }
          if(state.pending) { ++state.steps; state.pending=false; }
          if(root) {
            // Store the evaluated point, never the unevaluated Newton proposal.
            double distance=0.;
            for(unsigned d=0;d<dim;++d) distance=std::hypot(distance,current[d]-(*xv[d])(dofPairs[id].first));
            const unsigned dof=dofPairs[id].second;
            const double original=(*solVecR)(dof), markerDistance=std::abs((*solVecW)(dof));
            ++counts[1];
            // Do not introduce a zero DOF merely because a nonzero residual
            // at the initial node satisfies the stopping tolerance.
            if(std::isfinite(distance) && distance<markerDistance && (distance>0. || original==0.)) {
              updates.emplace_back(dof,original>0.?distance:-distance); ++counts[2];
            }
            continue;
          }
          if(state.steps>=maxSteps) { ++counts[6]; continue; }
          // A no-step sentinel is returned as the mapped point. Compare with
          // that point rather than mistaking reconstruction roundoff for motion.
          if(!Inside(trial,dim,xMin,xMax) || !Different(trial,mapped,dim) || !Different(trial,current,dim)) { ++counts[4]; continue; }
          state.base=current; state.full=trial; state.residual=residual; state.fraction=1.; state.backtracks=0; state.pending=true;
          queue(trial);
        }
        activeIds.swap(nextIds);
        localActive=activeIds.size();
        MPI_Allreduce(&localActive,&globalActive,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
        if(!globalActive) break;
        for(unsigned d=0;d<dim;++d) X1[d].buildFromLocal(next[d]);
      }
      for(const auto& update : updates) solVecW->set(update.first,update.second);
      solVecW->close();
      MPI_Allreduce(counts,totals,10,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
      if(!rank) std::cout << "[ReinitProjection] initial=" << totals[0] << " converged=" << totals[1] << " improved_marker_distance=" << totals[2] << " fallback_invalid=" << totals[3] << " fallback_stalled=" << totals[4] << " fallback_line_search=" << totals[5] << " fallback_iteration_limit=" << totals[6] << " backtracks=" << totals[7] << " localization_trial_failures=" << totals[8] << " invalid_trial_evaluations=" << totals[9] << " evaluations=" << iteration << std::endl;
    }

    std::vector<std::pair<unsigned, unsigned>>
                                            GetMaxLevelSolutionPoints(MultiLevelSolution &mlSol, const std::string &name,
                                                std::vector<MyVector<double>> &X,
    std::vector<unsigned> &maxLevelDofOffset) {
      MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();
      const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
      Mesh &msh = *mlMsh.GetLevel(level);
      const unsigned dim = msh.GetDimension();
      const unsigned solType = mlSol.GetSolutionType(name.c_str());
      const unsigned xType = 2u;
      if (solType > xType)
        throw std::runtime_error(
          "coordinate FE space is too low-order for solType");

      const unsigned iproc = msh.processor_id();
      const unsigned nprocs = msh.n_processors();
      auto &xv = msh._topology->_Sol;

      const unsigned solOffset = msh._dofOffset[solType][iproc];
      const unsigned solOffsetp1 = msh._dofOffset[solType][iproc + 1];
      const unsigned elOffset = msh._elementOffset[iproc];
      const unsigned elOffsetp1 = msh._elementOffset[iproc + 1];

      std::map<unsigned, unsigned> xdof_to_sdof;
      for (unsigned iel = elOffset; iel < elOffsetp1; ++iel) {
        if (msh.el->GetElementLevel(iel) != level)
          continue;
        const unsigned nDof = msh.GetElementDofNumber(iel, solType);
        for (unsigned i = 0; i < nDof; ++i) {
          const unsigned sdof = msh.GetSolutionDof(i, iel, solType);
          const unsigned xdof = msh.GetSolutionDof(i, iel, xType);
          if (solOffset <= sdof && sdof < solOffsetp1)
            xdof_to_sdof[xdof] = sdof;
        }
      }

      std::vector<std::pair<unsigned, unsigned>> pairs(xdof_to_sdof.begin(),
                                              xdof_to_sdof.end());

      const unsigned nLocal = pairs.size();

      maxLevelDofOffset.resize(nprocs + 1, 0);
      MPI_Allgather(&nLocal, 1, MPI_UNSIGNED, maxLevelDofOffset.data() + 1, 1,
                    MPI_UNSIGNED, MPI_COMM_WORLD);
      for (unsigned p = 1; p <= nprocs; ++p)
        maxLevelDofOffset[p] += maxLevelDofOffset[p - 1];

      std::vector<std::vector<double>> Xloc(dim);
      for (unsigned k = 0; k < dim; k++)
        Xloc[k].resize(nLocal);

      for (unsigned iq = 0; iq < nLocal; ++iq) {
        const unsigned xdof = pairs[iq].first;
        for (unsigned k = 0; k < dim; k++)
          Xloc[k][iq] = (*xv[k])(xdof);
      }

      X.resize(dim);
      for (unsigned k = 0; k < dim; ++k)
        X[k].buildFromLocal(Xloc[k]);

      return pairs;
    }

    std::vector<std::array<double, 3>>
    soaToAos(const std::vector<std::vector<double>> &points_soa) {
      std::size_t n_points = points_soa[0].size();
      std::vector<std::array<double, 3>> points_aos(n_points);

      for (std::size_t a = 0; a < points_soa.size(); a++)
        for (std::size_t i = 0; i < n_points; i++)
          points_aos[i][a] = points_soa[a][i];

      return points_aos;
    }

    void updateSolution() {

      int my_rank, nprocs;
      MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
      MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

      MultiLevelMesh &mlMsh = *_mlSol.GetMultilevelMesh();
      const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
      Mesh &msh = *mlMsh.GetLevel(level);
      auto &xv = msh._topology->_Sol;
      const unsigned dim = msh.GetDimension();
      Solution &solR = *_mlSol.GetLevel(level);
      Solution &solW = *_mlSol1.GetLevel(level);
      const unsigned mesh_proc = msh.processor_id();
      if (mesh_proc != my_rank)
        throw std::runtime_error("Mesh processor ID does not match MPI rank");

      const unsigned solIndex = _mlSol.GetIndex(_name.c_str());
      const unsigned solType = _mlSol.GetSolutionType(_name.c_str());

      auto &solVecR = solR._Sol[solIndex];
      auto &solVecW = solW._Sol[_mlSol1.GetIndex("Psi")];

      const unsigned solOffset = msh._dofOffset[solType][my_rank];
      const unsigned solOffsetp1 = msh._dofOffset[solType][my_rank + 1];

      for (unsigned i = solOffset; i < solOffsetp1; i++) {
        solVecR->set(i, _m.Sigmoid((*solVecW)(i)));
      }

      solVecR->close();
    }

  private:
    const std::string _name;
    MultiLevelSolution &_mlSol;
    Mollifier _m;

    std::array<std::unique_ptr<FemProjection>, 6> _el_proj;

    MultiLevelSolution _mlSol1;
};
