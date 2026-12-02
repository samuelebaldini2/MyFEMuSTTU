#pragma once

#include "LevelSetMarkers.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class LevelSetMarkersCurved {
public:
  struct Options {
    unsigned maxDepth = 3;
    long double curvatureTolerance = 0.01L;
    long double spacing = 1.L/3.L;
    long double residualTolerance = 1.e-12L;
    long double referenceTolerance = 1.e-12L;
    bool report = false;
  };

  struct Statistics {
    unsigned long long cutCells = 0;
    unsigned long long markers = 0;
    unsigned long long graphCells = 0;
    unsigned long long multipleAxisCells = 0;
    unsigned long long unresolvedPatches = 0;
    unsigned long long rejectedRoots = 0;
    unsigned long long emptyCandidates = 0;
    long double maxRelativeResidual = 0.L;
  };

  LevelSetMarkersCurved(const std::string& name, unsigned dim, unsigned maxDepth = 3) : _name(name), _dim(dim) {
    _options.maxDepth = maxDepth;
    ValidateOptions();
  }

  LevelSetMarkersCurved(const std::string& name, unsigned dim, const Options& options) : _name(name), _dim(dim), _options(options) {
    ValidateOptions();
  }

  const Statistics& GetLastStatistics() const { return _last; }

  std::vector<std::vector<double>> GenerateElementMarkers(GeomElType geom, const std::vector<double>& psi, const std::vector<std::vector<double>>& x) const {
    Statistics statistics;
    return GenerateElementMarkersImpl(geom,psi,x,statistics);
  }

  void GetCutElementPoints(MultiLevelSolution& mlSol, std::vector<MyVector<double>>& X, MyVector<int>& Xiel, const std::vector<std::vector<double>>& inflow_markers) {
    MultiLevelMesh& mlMsh = *mlSol.GetMultilevelMesh();
    const unsigned level = mlMsh.GetNumberOfLevels()-1U;
    Mesh& msh = *mlMsh.GetLevel(level);
    Solution& sol = *mlSol.GetLevel(level);
    const unsigned rank = msh.processor_id();
    const unsigned dim = msh.GetDimension();
    const unsigned solIndex = mlSol.GetIndex(_name.c_str());
    const unsigned solType = mlSol.GetSolutionType(_name.c_str());
    const unsigned xType = 2U;
    if(dim != _dim || solType != 2U || inflow_markers.size() != dim) throw std::runtime_error("LevelSetMarkersCurved: incompatible dimension, level-set FE space or inflow markers.");
    for(unsigned d = 0; d < dim; ++d) if(inflow_markers[d].size() != inflow_markers[0].size()) throw std::runtime_error("LevelSetMarkersCurved: inconsistent inflow marker lengths.");
    auto& xv = msh._topology->_Sol;
    auto* solVec = sol._Sol[solIndex];
    std::vector<std::vector<double>> Y = inflow_markers;
    std::vector<int> Yiel(inflow_markers[0].size(),-1);
    Statistics local;

    for(unsigned iel = msh._elementOffset[rank]; iel < msh._elementOffset[rank+1U]; ++iel) {
      try {
        const GeomElType geom = static_cast<GeomElType>(msh.GetElementType(iel));
        const unsigned nDof = msh.GetElementDofNumber(iel,solType);
        const unsigned nX = msh.GetElementDofNumber(iel,xType);
        std::vector<double> psi(nDof);
        for(unsigned i = 0; i < nDof; ++i) psi[i] = (*solVec)(msh.GetSolutionDof(i,iel,solType));
        if(ClassifyTwoPhaseCell(geom,psi) != 0) continue;
        std::vector<std::vector<double>> x(dim,std::vector<double>(nX));
        for(unsigned i = 0; i < nX; ++i) {
          const unsigned dof = msh.GetSolutionDof(i,iel,xType);
          for(unsigned d = 0; d < dim; ++d) x[d][i] = (*xv[d])(dof);
        }
        const auto markers = GenerateElementMarkersImpl(geom,psi,x,local,true);
        for(unsigned j = 0; j < markers[0].size(); ++j) {
          for(unsigned d = 0; d < dim; ++d) Y[d].push_back(markers[d][j]);
          Yiel.push_back(static_cast<int>(iel));
        }
      }
      catch(const std::exception& error) {
        std::cerr << "Curved marker generation failure: rank = " << rank << ", element = " << iel << ", reason = " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        throw;
      }
    }

    X.resize(dim);
    for(unsigned d = 0; d < dim; ++d) X[d].buildFromLocal(Y[d]);
    Xiel.buildFromLocal(Yiel);
    unsigned long long counts[7] = {local.cutCells,local.markers,local.graphCells,local.multipleAxisCells,local.unresolvedPatches,local.rejectedRoots,local.emptyCandidates};
    unsigned long long global[7] = {};
    MPI_Allreduce(counts,global,7,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    _last.cutCells = global[0]; _last.markers = global[1]; _last.graphCells = global[2]; _last.multipleAxisCells = global[3]; _last.unresolvedPatches = global[4]; _last.rejectedRoots = global[5]; _last.emptyCandidates = global[6];
    MPI_Allreduce(&local.maxRelativeResidual,&_last.maxRelativeResidual,1,MPI_LONG_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if(rank == 0 && (_options.report || _last.emptyCandidates || _last.rejectedRoots)) std::cout << "Curved markers: cut cells = " << _last.cutCells << ", markers = " << _last.markers << ", graph cells = " << _last.graphCells << ", multiple-axis cells = " << _last.multipleAxisCells << ", unresolved sampling patches = " << _last.unresolvedPatches << ", rejected roots = " << _last.rejectedRoots << ", empty precise candidates = " << _last.emptyCandidates << ", max relative residual = " << _last.maxRelativeResidual << std::endl;
  }

private:
  using Point = std::vector<long double>;
  using Base = std::array<long double,2>;
  using Data = CutFemLevelSetData;

  struct Sample {
    std::vector<Point> ref;
    std::vector<Point> physical;
  };

  struct Context {
    GeomElType geom;
    unsigned dim;
    const Data& field;
    const std::vector<Data>& coordinates;
    const Options& options;
    Statistics& statistics;
    long double scale;
    long double h;
    std::array<long double,3> derivativeBounds;
    std::vector<Point> roots;
  };

  struct AxisContext {
    Context& cell;
    unsigned axis;
    std::array<unsigned,2> other;
    bool triangularBase;
    int monotoneSign;
    std::map<Base,Sample> cache;
    std::vector<Base> seeds;
  };

  std::string _name;
  unsigned _dim;
  Options _options;
  Statistics _last;

  void ValidateOptions() const {
    if(_dim != 2 && _dim != 3) throw std::invalid_argument("LevelSetMarkersCurved supports dimensions two and three.");
    if(_options.maxDepth > 8 || !std::isfinite(_options.curvatureTolerance) || !std::isfinite(_options.spacing) || !std::isfinite(_options.residualTolerance) || !std::isfinite(_options.referenceTolerance) || _options.curvatureTolerance <= 0.L || _options.spacing <= 0.L || _options.residualTolerance <= 0.L || _options.referenceTolerance <= 0.L) throw std::invalid_argument("Invalid curved marker options.");
  }

  static unsigned SimplexDimension(GeomElType geom) { return geom == TET ? 3U : (geom == TRI || geom == WEDGE ? 2U : 0U); }

  static long double Distance(const Point& a, const Point& b) {
    long double squared = 0.L;
    for(unsigned d = 0; d < a.size(); ++d) squared += (a[d]-b[d])*(a[d]-b[d]);
    return std::sqrt(squared);
  }

  static bool NormalizeReference(GeomElType geom, Point& p, long double tol) {
    for(auto& value : p) {
      if(!std::isfinite(value) || value < -tol || value > 1.L+tol) return false;
      value = std::max(0.L,std::min(1.L,value));
    }
    const unsigned simplex = SimplexDimension(geom);
    long double sum = 0.L;
    for(unsigned d = 0; d < simplex; ++d) sum += p[d];
    if(sum > 1.L+tol) return false;
    if(sum > 1.L) for(unsigned d = 0; d < simplex; ++d) p[d] /= sum;
    return true;
  }

  static Point MapPhysical(const Context& c, const Point& p) {
    Point physical(c.dim);
    for(unsigned d = 0; d < c.dim; ++d) physical[d] = c.coordinates[d].Evaluate(p);
    return physical;
  }

  static bool VerifiedRoot(Context& c, Point& p) {
    if(!NormalizeReference(c.geom,p,c.options.referenceTolerance)) { ++c.statistics.rejectedRoots; return false; }
    const long double residual = std::abs(c.field.Evaluate(p))/c.scale;
    if(!std::isfinite(residual) || residual > c.options.residualTolerance) { ++c.statistics.rejectedRoots; return false; }
    c.statistics.maxRelativeResidual = std::max(c.statistics.maxRelativeResidual,residual);
    return true;
  }

  static void AddRoot(Context& c, Point p) {
    if(!VerifiedRoot(c,p)) return;
    for(const Point& old : c.roots) if(Distance(old,p) <= c.options.referenceTolerance) return;
    c.roots.push_back(std::move(p));
  }

  static void CollectBoundaryRoots(Context& c, const std::vector<double>& psi) {
    const auto& nodes = Data::GetUnitReferenceNodes(c.geom);
    const auto& topo = ex40_topo::topologyFromTypeId(static_cast<unsigned>(c.geom));
    for(unsigned k = 0; k < topo.nEdges; ++k) {
      const auto& edge = topo.edges[k];
      if(edge.nodes.n != 3 || edge.vertices.n != 2) throw std::runtime_error("Curved markers require quadratic edges.");
      const unsigned a = edge.vertices[0], b = edge.vertices[1], m = edge.nodes.p[2];
      const Data line(LINE,{psi[a],psi[b],psi[m]},0);
      const auto& analysis = line.GetLineAnalysis();
      std::vector<long double> roots;
      if(analysis.identicallyZero) roots = {0.L,0.5L,1.L};
      else for(unsigned i = 0; i < analysis.rootCount; ++i) roots.push_back(analysis.roots[i].coordinate);
      for(long double t : roots) {
        Point p(c.dim);
        for(unsigned d = 0; d < c.dim; ++d) p[d] = (1.L-t)*nodes[a][d]+t*nodes[b][d];
        AddRoot(c,p);
      }
    }
    if(c.dim == 3) {
      std::vector<std::vector<double>> reference(c.dim,std::vector<double>(psi.size())), faceRoots(c.dim);
      for(unsigned d = 0; d < c.dim; ++d) for(unsigned i = 0; i < psi.size(); ++i) reference[d][i] = static_cast<double>(nodes[i][d]);
      AppendTwoPhaseFaceMarkers(c.geom,psi,reference,faceRoots);
      for(unsigned i = 0; i < faceRoots[0].size(); ++i) {
        Point p(c.dim);
        for(unsigned d = 0; d < c.dim; ++d) p[d] = faceRoots[d][i];
        AddRoot(c,p);
      }
    }
  }

  static long double FiberUpper(const Context& c, unsigned axis, const Point& p) {
    const unsigned simplex = SimplexDimension(c.geom);
    long double upper = 1.L;
    if(axis < simplex) for(unsigned d = 0; d < simplex; ++d) if(d != axis) upper -= p[d];
    return std::max(0.L,upper);
  }

  static Sample& SampleFiber(AxisContext& a, Base base) {
    auto inserted = a.cache.emplace(base,Sample{});
    Sample& sample = inserted.first->second;
    if(!inserted.second) return sample;
    Context& c = a.cell;
    Point p(c.dim,0.L);
    for(unsigned j = 0; j < c.dim-1U; ++j) p[a.other[j]] = base[j];
    if(!NormalizeReference(c.geom,p,c.options.referenceTolerance)) return sample;
    const long double upper = FiberUpper(c,a.axis,p);
    auto append = [&](Point root) {
      if(!VerifiedRoot(c,root)) return;
      for(const auto& old : sample.ref) if(Distance(old,root) <= c.options.referenceTolerance) return;
      sample.physical.push_back(MapPhysical(c,root));
      sample.ref.push_back(root);
      AddRoot(c,root);
    };
    if(upper <= 64.L*std::numeric_limits<long double>::epsilon()) {
      if(std::abs(c.field.Evaluate(p))/c.scale <= c.options.residualTolerance) append(p);
      return sample;
    }
    if(c.dim == 2) {
      Data::LineAnalysis line;
      c.field.AnalyzeLocalFiber(a.axis,p[a.other[0]],line);
      if(line.identicallyZero) for(long double t : {0.L,upper/2.L,upper}) { p[a.axis] = t; append(p); }
      else for(unsigned i = 0; i < line.rootCount; ++i) { p[a.axis] = line.roots[i].coordinate; append(p); }
    }
    else {
      unsigned fixed = a.other[0], remaining = a.other[1];
      if(c.geom == WEDGE && a.axis == 2 && p[fixed] > p[remaining]) std::swap(fixed,remaining);
      Data face;
      c.field.Restrict(fixed,p[fixed],face,false);
      const unsigned localFixed = remaining-(remaining>fixed), localAxis = a.axis-(a.axis>fixed);
      const long double scale = face.GetParentMap()[remaining][localFixed], origin = face.GetParentOrigin()[remaining];
      if(scale == 0.L && std::abs(p[remaining]-origin) > c.options.referenceTolerance) return sample;
      long double u = scale == 0.L ? 0.L : (p[remaining]-origin)/scale;
      if(u < -c.options.referenceTolerance || u > 1.L+c.options.referenceTolerance) return sample;
      u = std::max(0.L,std::min(1.L,u));
      Data::LineAnalysis line;
      face.AnalyzeLocalFiber(localAxis,u,line);
      Point q(2,0.L);
      q[localFixed] = u;
      const long double limit = face.GetGeometry() == TRI ? 1.L-u : 1.L;
      auto lift = [&](long double v) { q[localAxis] = v; append(face.MapToParent(q)); };
      if(line.identicallyZero) for(long double t : {0.L,limit/2.L,limit}) lift(t);
      else for(unsigned i = 0; i < line.rootCount; ++i) lift(line.roots[i].coordinate);
    }
    return sample;
  }

  static bool InBase(const AxisContext& a, const Base& p) {
    return p[0] >= 0.L && p[0] <= 1.L && p[1] >= 0.L && p[1] <= 1.L && (!a.triangularBase || p[0]+p[1] <= 1.L+32.L*std::numeric_limits<long double>::epsilon());
  }

  static Base BaseCenter(const AxisContext& a, const Base& lo, const Base& hi) {
    Base p = {{(lo[0]+hi[0])/2.L,(lo[1]+hi[1])/2.L}};
    if(a.triangularBase && p[0]+p[1] > 1.L) {
      const long double width = (p[0]-lo[0])+(p[1]-lo[1]);
      const long double factor = width > 0.L ? std::max(0.L,1.L-lo[0]-lo[1])/width : 0.L;
      for(unsigned j = 0; j < 2; ++j) p[j] = lo[j]+factor*(p[j]-lo[j]);
    }
    return p;
  }

  static bool ExcludePatch(const AxisContext& a, const Base& lo, const Base& hi) {
    const Context& c = a.cell;
    Point center(c.dim,0.L), lower(c.dim,0.L), upper(c.dim,1.L);
    const Base middle = BaseCenter(a,lo,hi);
    for(unsigned j = 0; j < c.dim-1U; ++j) { center[a.other[j]] = middle[j]; lower[a.other[j]] = lo[j]; upper[a.other[j]] = hi[j]; }
    if(!NormalizeReference(c.geom,center,c.options.referenceTolerance)) return false;
    upper[a.axis] = FiberUpper(c,a.axis,lower);
    const long double padding = 4096.L*std::numeric_limits<long double>::epsilon()*c.scale;
    if(a.monotoneSign != 0) {
      long double transverse = 0.L;
      for(unsigned j = 0; j < c.dim-1U; ++j) transverse += c.derivativeBounds[a.other[j]]*std::max(center[a.other[j]]-lo[j],hi[j]-center[a.other[j]]);
      const long double lowValue = a.monotoneSign*c.field.Evaluate(center);
      if(lowValue > transverse+padding) return true;
      center[a.axis] = FiberUpper(c,a.axis,center);
      long double heightVariation = 0.L;
      const unsigned simplex = SimplexDimension(c.geom);
      if(a.axis < simplex) for(unsigned j = 0; j < c.dim-1U; ++j) if(a.other[j] < simplex) heightVariation += std::max(center[a.other[j]]-lo[j],hi[j]-center[a.other[j]]);
      const long double highValue = a.monotoneSign*c.field.Evaluate(center);
      if(highValue < -transverse-c.derivativeBounds[a.axis]*heightVariation-padding) return true;
    }
    center[a.axis] = FiberUpper(c,a.axis,center)/2.L;
    long double radius = 0.L;
    for(unsigned d = 0; d < c.dim; ++d) radius += c.derivativeBounds[d]*std::max(std::abs(center[d]-lower[d]),std::abs(upper[d]-center[d]));
    return std::abs(c.field.Evaluate(center)) > radius+padding;
  }

  static bool HasSeed(const AxisContext& a, const Base& lo, const Base& hi) {
    const long double tol = a.cell.options.referenceTolerance;
    for(const Base& p : a.seeds) if(p[0] >= lo[0]-tol && p[0] <= hi[0]+tol && p[1] >= lo[1]-tol && p[1] <= hi[1]+tol) return true;
    return false;
  }

  static bool RefineLine(const Context& c, const Sample& a, const Sample& m, const Sample& b) {
    if(a.ref.size() != m.ref.size() || a.ref.size() != b.ref.size()) return true;
    if(a.ref.empty()) return true;
    for(unsigned i = 0; i < a.ref.size(); ++i) {
      Point midpoint(c.dim);
      for(unsigned d = 0; d < c.dim; ++d) midpoint[d] = (a.physical[i][d]+b.physical[i][d])/2.L;
      if(Distance(a.physical[i],b.physical[i]) > c.options.spacing*c.h || Distance(m.physical[i],midpoint) > c.options.curvatureTolerance*c.h) return true;
    }
    return false;
  }

  static void SampleInterval(AxisContext& a, long double lo, long double hi, unsigned depth) {
    if(!(hi > lo)) return;
    const Base lower = {{lo,0.L}}, upper = {{hi,0.L}};
    if(!HasSeed(a,lower,upper) && ExcludePatch(a,lower,upper)) return;
    const long double middle = (lo+hi)/2.L;
    const Sample& left = SampleFiber(a,lower);
    const Sample& center = SampleFiber(a,{{middle,0.L}});
    const Sample& right = SampleFiber(a,upper);
    if(depth < a.cell.options.maxDepth && RefineLine(a.cell,left,center,right)) {
      SampleInterval(a,lo,middle,depth+1U);
      SampleInterval(a,middle,hi,depth+1U);
    }
    else if(RefineLine(a.cell,left,center,right)) ++a.cell.statistics.unresolvedPatches;
  }

  static void SampleBox(AxisContext& a, const Base& lo, const Base& hi, unsigned depth) {
    if(a.triangularBase && lo[0]+lo[1] > 1.L) return;
    const bool seeded = HasSeed(a,lo,hi);
    if(!seeded && ExcludePatch(a,lo,hi)) return;
    const Base center = BaseCenter(a,lo,hi);
    const Base mid = {{(lo[0]+hi[0])/2.L,(lo[1]+hi[1])/2.L}};
    std::vector<const Sample*> samples;
    for(unsigned i = 0; i < 3; ++i) for(unsigned j = 0; j < 3; ++j) {
      const Base p = {{i == 0 ? lo[0] : (i == 1 ? mid[0] : hi[0]),j == 0 ? lo[1] : (j == 1 ? mid[1] : hi[1])}};
      if(InBase(a,p)) samples.push_back(&SampleFiber(a,p));
    }
    if(a.triangularBase && hi[0]+hi[1] > 1.L) {
      for(long double u : {lo[0],hi[0]}) if(1.L-u >= lo[1] && 1.L-u <= hi[1]) samples.push_back(&SampleFiber(a,{{u,1.L-u}}));
      for(long double v : {lo[1],hi[1]}) if(1.L-v >= lo[0] && 1.L-v <= hi[0]) samples.push_back(&SampleFiber(a,{{1.L-v,v}}));
    }
    const Sample& middle = SampleFiber(a,center);
    samples.push_back(&middle);
    bool any = false, refine = false;
    const unsigned count = static_cast<unsigned>(middle.ref.size());
    for(const Sample* s : samples) {
      any = any || !s->ref.empty();
      refine = refine || s->ref.size() != count;
      if(s->ref.size() == count) for(unsigned r = 0; r < count; ++r) if(Distance(s->physical[r],middle.physical[r]) > a.cell.options.spacing*a.cell.h) refine = true;
    }
    if(!any) refine = true;
    const bool full = !a.triangularBase || hi[0]+hi[1] <= 1.L;
    if(full && count) {
      const Sample& s00 = SampleFiber(a,lo);
      const Sample& s10 = SampleFiber(a,{{hi[0],lo[1]}});
      const Sample& s01 = SampleFiber(a,{{lo[0],hi[1]}});
      const Sample& s11 = SampleFiber(a,hi);
      if(s00.ref.size() == count && s10.ref.size() == count && s01.ref.size() == count && s11.ref.size() == count) {
        for(unsigned r = 0; r < count; ++r) {
          Point average(a.cell.dim);
          for(unsigned d = 0; d < a.cell.dim; ++d) average[d] = (s00.physical[r][d]+s10.physical[r][d]+s01.physical[r][d]+s11.physical[r][d])/4.L;
          if(Distance(middle.physical[r],average) > a.cell.options.curvatureTolerance*a.cell.h) refine = true;
        }
      }
      const Sample& sx0 = SampleFiber(a,{{mid[0],lo[1]}});
      const Sample& sx1 = SampleFiber(a,{{mid[0],hi[1]}});
      const Sample& sy0 = SampleFiber(a,{{lo[0],mid[1]}});
      const Sample& sy1 = SampleFiber(a,{{hi[0],mid[1]}});
      refine = refine || RefineLine(a.cell,s00,sx0,s10) || RefineLine(a.cell,s01,sx1,s11) || RefineLine(a.cell,s00,sy0,s01) || RefineLine(a.cell,s10,sy1,s11);
    }
    if(!full && any) {
      for(unsigned direction = 0; direction < 2; ++direction) {
        const unsigned fixed = 1U-direction;
        for(long double u : {lo[fixed],mid[fixed],hi[fixed]}) {
          const long double end = std::min(hi[direction],1.L-u);
          if(end <= lo[direction]) continue;
          Base left = lo, right = lo, middlePoint = lo;
          left[fixed] = right[fixed] = middlePoint[fixed] = u;
          right[direction] = end;
          middlePoint[direction] = (lo[direction]+end)/2.L;
          const Sample& sa = SampleFiber(a,left);
          const Sample& sm = SampleFiber(a,middlePoint);
          const Sample& sb = SampleFiber(a,right);
          if(RefineLine(a.cell,sa,sm,sb)) refine = true;
        }
      }
    }
    if(seeded && !any) refine = true;
    if(refine && depth < a.cell.options.maxDepth) {
      for(unsigned i = 0; i < 2; ++i) for(unsigned j = 0; j < 2; ++j) SampleBox(a,{{i ? mid[0] : lo[0],j ? mid[1] : lo[1]}},{{i ? hi[0] : mid[0],j ? hi[1] : mid[1]}},depth+1U);
    }
    else if(refine) ++a.cell.statistics.unresolvedPatches;
  }

  static void SampleAxis(Context& c, unsigned axis, int sign, const std::vector<Point>& boundaryRoots) {
    AxisContext a{c,axis,{{0U,0U}},false,sign,{},{}};
    unsigned next = 0;
    for(unsigned d = 0; d < c.dim; ++d) if(d != axis) a.other[next++] = d;
    a.triangularBase = c.dim == 3 && (c.geom == TET || (c.geom == WEDGE && axis == 2));
    for(const auto& root : boundaryRoots) {
      Base base = {{root[a.other[0]],c.dim == 3 ? root[a.other[1]] : 0.L}};
      a.seeds.push_back(base);
      SampleFiber(a,base);
    }
    if(!a.seeds.empty()) {
      Base barycenter = {{0.L,0.L}};
      for(const Base& p : a.seeds) for(unsigned j = 0; j < 2; ++j) barycenter[j] += p[j]/a.seeds.size();
      SampleFiber(a,barycenter);
      for(const Base& p : a.seeds) for(long double t : {0.25L,0.5L,0.75L}) SampleFiber(a,{{(1.L-t)*barycenter[0]+t*p[0],(1.L-t)*barycenter[1]+t*p[1]}});
    }
    if(c.dim == 2) {
      const auto& fiber = c.field.GetFiberProjection(axis);
      std::vector<long double> events = {0.L,1.L}, roots;
      if(!c.field.GetCompensatedDiscriminantRoots(axis,0.L,1.L,roots)) FELevelSetMoments::EndpointProjection::AddRoots(fiber.discriminant,0.L,roots);
      events.insert(events.end(),roots.begin(),roots.end());
      std::vector<long double> derivative(4,0.L);
      for(unsigned i = 1; i < fiber.discriminant.size(); ++i) derivative[i-1] = i*fiber.discriminant[i];
      FELevelSetMoments::EndpointProjection::AddRoots(derivative,0.L,events);
      for(const Base& p : a.seeds) events.push_back(p[0]);
      std::sort(events.begin(),events.end());
      events.erase(std::remove_if(events.begin(),events.end(),[](long double t) { return !std::isfinite(t) || t < 0.L || t > 1.L; }),events.end());
      events.erase(std::unique(events.begin(),events.end()),events.end());
      for(long double t : events) SampleFiber(a,{{t,0.L}});
      for(unsigned i = 1; i < events.size(); ++i) SampleInterval(a,events[i-1],events[i],0U);
    }
    else SampleBox(a,{{0.L,0.L}},{{1.L,1.L}},0U);
  }

  std::vector<std::vector<double>> GenerateElementMarkersImpl(GeomElType geom, const std::vector<double>& psi, const std::vector<std::vector<double>>& x, Statistics& statistics, bool classifiedCut = false) const {
    std::vector<std::vector<double>> output(_dim);
    if(x.size() != _dim || psi.size() != Data::NodalCount(geom,SECOND)) throw std::invalid_argument("Curved markers require a complete second-order level set.");
    for(const auto& component : x) if(component.size() != Data::NodalCount(geom,SECOND)) throw std::invalid_argument("Curved markers require complete second-order geometry coordinates.");
    if(!classifiedCut && ClassifyTwoPhaseCell(geom,psi) != 0) return output;
    const Data field(geom,psi,12,TwoPhaseCutDetection());
    if(field.GetDimension() != _dim) throw std::invalid_argument("Marker geometry dimension mismatch.");
    std::vector<Data> coordinates;
    for(const auto& component : x) coordinates.emplace_back(geom,component,0);
    long double scale = 0.L, h = 0.L;
    for(double v : psi) scale = std::max(scale,std::abs(static_cast<long double>(v)));
    if(scale == 0.L) throw std::runtime_error("Identically zero cell has no uniquely defined interface.");
    for(unsigned i = 0; i < x[0].size(); ++i) for(unsigned j = 0; j < i; ++j) {
      long double squared = 0.L;
      for(unsigned d = 0; d < _dim; ++d) { const long double difference = static_cast<long double>(x[d][i])-x[d][j]; squared += difference*difference; }
      h = std::max(h,std::sqrt(squared));
    }
    if(!(h > 0.L) || !std::isfinite(h)) throw std::runtime_error("Degenerate marker element geometry.");
    Context c{geom,_dim,field,coordinates,_options,statistics,scale,h,{{0.L,0.L,0.L}}, {}};
    ++statistics.cutCells;
    CollectBoundaryRoots(c,psi);
    const std::vector<Point> boundaryRoots = c.roots;
    for(unsigned d = 0; d < _dim; ++d) {
      const auto bounds = field.GetDerivativeBounds(d);
      c.derivativeBounds[d] = std::max(std::abs(bounds[0]),std::abs(bounds[1]));
    }
    const int graph = field.GetGraphDirection();
    if(graph >= 0) {
      ++statistics.graphCells;
      const auto bounds = field.GetDerivativeBounds(static_cast<unsigned>(graph));
      const int sign = bounds[0] > 0.L ? 1 : (bounds[1] < 0.L ? -1 : 0);
      SampleAxis(c,static_cast<unsigned>(graph),sign,boundaryRoots);
    }
    else {
      ++statistics.multipleAxisCells;
      for(unsigned axis = 0; axis < _dim; ++axis) SampleAxis(c,axis,0,boundaryRoots);
    }
    if(c.roots.empty()) {
      if(TwoPhaseCutDetection() == Data::Detection::Boundary || field.GetClassification() != "uncertified") throw std::runtime_error("Cut cell without a verified polynomial root.");
      ++statistics.emptyCandidates;
      return output;
    }
    for(const auto& root : c.roots) {
      const Point physical = MapPhysical(c,root);
      for(unsigned d = 0; d < _dim; ++d) {
        const double value = static_cast<double>(physical[d]);
        if(!std::isfinite(value)) throw std::runtime_error("Nonfinite physical marker.");
        output[d].push_back(value);
      }
    }
    statistics.markers += c.roots.size();
    return output;
  }
};
