#ifndef FEMUS_CUT_FEM_BOUNDARY_DETECTION_HPP
#define FEMUS_CUT_FEM_BOUNDARY_DETECTION_HPP

#include <boost/multiprecision/cpp_int.hpp>

namespace CutFemBoundaryDetection {

// Facets use RestrictBoundary's chart and the lower element's FEMuS node order.
inline const unsigned* FacetNodes(GeomElType geometry, unsigned side) {
  static constexpr unsigned hex[6][9] = {{0,3,7,4,11,19,15,16,23},{1,2,6,5,9,18,13,17,21},{0,1,5,4,8,17,12,16,20},{3,2,6,7,10,18,14,19,22},{0,1,2,3,8,9,10,11,24},{4,5,6,7,12,13,14,15,25}};
  static constexpr unsigned tet[4][7] = {{1,2,3,5,9,8,12},{0,2,3,6,9,7,13},{0,1,3,4,8,7,11},{0,1,2,4,5,6,10}};
  static constexpr unsigned wedge[5][9] = {{1,2,5,4,7,14,10,13,16},{0,2,5,3,8,14,11,12,17},{0,1,4,3,6,13,9,12,15},{0,1,2,6,7,8,18},{3,4,5,9,10,11,19}};
  static constexpr unsigned quad[4][3] = {{0,3,7},{1,2,5},{0,1,4},{3,2,6}};
  static constexpr unsigned tri[3][3] = {{1,2,4},{0,2,5},{0,1,3}};
  if(geometry == HEX) return hex[side];
  if(geometry == TET) return tet[side];
  if(geometry == WEDGE) return wedge[side];
  return geometry == QUAD ? quad[side] : tri[side];
}

// In y=t/(1-t) the signed edge has numerator left + 2*control*y + right*y*y.
inline unsigned EdgeRoots(double first, double midpoint, double last, int sign, bool& positiveControl, std::array<long double,2>& roots) {
  int exponent = 0;
  std::frexp(std::max({std::abs(first),std::abs(midpoint),std::abs(last)}),&exponent);
  const long double left = std::ldexp(static_cast<long double>(first)*sign,-exponent), middle = std::ldexp(static_cast<long double>(midpoint)*sign,-exponent), right = std::ldexp(static_cast<long double>(last)*sign,-exponent);
  const long double control = 2*middle-(left+right)/2, padding = 32*std::numeric_limits<long double>::epsilon();
  positiveControl = control > padding;
  if(positiveControl) return 0;
  long double discriminant = std::fma(control,control,-left*right);
  long double negativeControl = -control;
  if(discriminant < -padding) return 0;
  if(std::abs(control) <= padding || discriminant <= padding) {
    const boost::multiprecision::cpp_rational exactLeft(first), exactRight(last), exactMiddle(midpoint);
    const boost::multiprecision::cpp_rational exactControl = boost::multiprecision::cpp_rational(sign)*(4*exactMiddle-exactLeft-exactRight)/2;
    if(exactControl >= 0) return 0;
    const boost::multiprecision::cpp_rational exactDiscriminant = exactControl*exactControl-exactLeft*exactRight;
    if(exactDiscriminant < 0) return 0;
    const boost::multiprecision::cpp_rational scale = boost::multiprecision::cpp_rational(std::ldexp(0.5,exponent))*2;
    negativeControl = (-exactControl/scale).convert_to<long double>();
    discriminant = (exactDiscriminant/(scale*scale)).convert_to<long double>();
    if(exactDiscriminant == 0) { roots[0] = left/(left+negativeControl); return 1; }
  }
  const long double large = negativeControl+std::sqrt(discriminant);
  roots[0] = left/(left+large);
  roots[1] = large/(right+large);
  return 2;
}

inline std::array<long double,5> QuarticControls(const std::array<long double,5>& p) {
  return {{p[0],p[0]+p[1]/4,p[0]+p[1]/2+p[2]/6,p[0]+3*p[1]/4+p[2]/2+p[3]/4,p[0]+p[1]+p[2]+p[3]+p[4]}};
}

inline void BisectQuartic(std::array<long double,5> controls, std::array<long double,5>& left, std::array<long double,5>& right) {
  for(unsigned level = 0; level < 5; ++level) {
    left[level] = controls[0];
    right[4-level] = controls[4-level];
    for(unsigned i = 0; i < 4-level; ++i) controls[i] = (controls[i]+controls[i+1])/2;
  }
}

// With positive end values a fiber hits zero iff its middle Bernstein control is negative and its discriminant is nonnegative.
inline int FilterFibers(const std::array<long double,5>& middle, const std::array<long double,5>& disc, long double middleError, long double discError, unsigned depth) {
  if(*std::min_element(middle.begin(),middle.end()) > middleError || *std::max_element(disc.begin(),disc.end()) < -discError) return -1;
  for(unsigned i : {0U,4U}) if(middle[i] < -middleError && disc[i] > discError) return 1;
  if(depth == 0) return 0;
  std::array<long double,5> leftMiddle, rightMiddle, leftDisc, rightDisc;
  BisectQuartic(middle,leftMiddle,rightMiddle);
  BisectQuartic(disc,leftDisc,rightDisc);
  const int left = FilterFibers(leftMiddle,leftDisc,middleError,discError,depth-1);
  if(left == 1) return 1;
  const int right = FilterFibers(rightMiddle,rightDisc,middleError,discError,depth-1);
  return right == 1 ? 1 : std::max(left,right);
}

inline void Trim(std::vector<boost::multiprecision::cpp_rational>& polynomial) {
  while(!polynomial.empty() && polynomial.back() == 0) polynomial.pop_back();
}

inline void Remainder(std::vector<boost::multiprecision::cpp_rational>& a, const std::vector<boost::multiprecision::cpp_rational>& b) {
  Trim(a);
  while(a.size() >= b.size()) {
    const std::size_t shift = a.size()-b.size();
    const boost::multiprecision::cpp_rational ratio = a.back()/b.back();
    for(std::size_t i = 0; i < b.size(); ++i) a[i+shift] -= ratio*b[i];
    Trim(a);
  }
}

// Sign just inside (0,1), including endpoint roots of any multiplicity.
inline int EndpointSign(const std::vector<boost::multiprecision::cpp_rational>& polynomial, bool right) {
  if(!right) { for(const boost::multiprecision::cpp_rational& c : polynomial) if(c != 0) return c > 0 ? 1 : -1; }
  std::vector<boost::multiprecision::cpp_rational> derivative = polynomial;
  int orientation = 1;
  while(!derivative.empty()) {
    boost::multiprecision::cpp_rational value = 0;
    for(const boost::multiprecision::cpp_rational& c : derivative) value += c;
    if(value != 0) return value > 0 ? orientation : -orientation;
    for(unsigned i = 1; i < derivative.size(); ++i) derivative[i-1] = derivative[i]*i;
    derivative.pop_back();
    orientation = -orientation;
  }
  return 0;
}

// The signed remainder sequence counts distinct roots of p weighted by sign(q) on the open interval.
inline int TarskiQuery(const std::vector<boost::multiprecision::cpp_rational>& p, const std::vector<boost::multiprecision::cpp_rational>& q) {
  std::vector<boost::multiprecision::cpp_rational> first = p, second(p.size()+q.size()-2);
  for(unsigned i = 1; i < p.size(); ++i) for(unsigned j = 0; j < q.size(); ++j) second[i-1+j] += i*p[i]*q[j];
  Remainder(second,first);
  int previousLeft = EndpointSign(first,false), previousRight = EndpointSign(first,true), count = 0;
  while(!second.empty()) {
    const int left = EndpointSign(second,false), right = EndpointSign(second,true);
    count += (left != previousLeft)-(right != previousRight);
    previousLeft = left;
    previousRight = right;
    Remainder(first,second);
    for(boost::multiprecision::cpp_rational& c : first) c = -c;
    first.swap(second);
  }
  return count;
}

}

inline bool CutFemLevelSetData::FaceHasZero(const CutFemLevelSetData& face, int sign) {
  const FiberProjection& fiber = face.GetFiberProjection(1);
  const bool triangle = face.GetGeometry() == TRI;
  std::array<long double,5> middle = {}, disc = {};
  long double norm = 1;
  for(unsigned i = 0; i < 3; ++i) {
    middle[i] += sign*(2*fiber.coefficients[0][i]+fiber.coefficients[1][i]);
    if(triangle) middle[i+1] -= sign*fiber.coefficients[1][i];
    for(unsigned k = 0; k < 3; ++k) norm += std::abs(fiber.coefficients[k][i]);
  }
  std::copy(fiber.discriminant.begin(),fiber.discriminant.end(),disc.begin());
  const long double padding = 65536*std::numeric_limits<long double>::epsilon()*norm;
  const int result = CutFemBoundaryDetection::FilterFibers(CutFemBoundaryDetection::QuarticControls(middle),CutFemBoundaryDetection::QuarticControls(disc),padding,padding*norm,6);
  if(result != 0) return result > 0;
  const std::vector<double>& nodes = face.GetNodalValues();
  const std::array<std::array<long double,27>,27>& basis = NodalBasis(face.GetGeometry(),nodes.size());
  std::array<boost::multiprecision::cpp_rational,9> power = {};
  // All planar FEMuS nodal basis coefficients in this power layout are integers.
  for(unsigned n = 0; n < nodes.size(); ++n) {
    const boost::multiprecision::cpp_rational value(nodes[n]);
    for(unsigned i = 0; i < 9; ++i) if(basis[n][i] != 0) power[i] += std::lround(basis[n][i])*value;
  }
  std::vector<boost::multiprecision::cpp_rational> exactDisc(5), exactMiddle(4);
  for(unsigned i = 0; i < 3; ++i) {
    exactMiddle[i] += sign*(2*power[3*i]+power[3*i+1]);
    if(triangle) exactMiddle[i+1] -= sign*power[3*i+1];
    for(unsigned j = 0; j < 3; ++j) exactDisc[i+j] += power[3*i+1]*power[3*j+1]-4*power[3*i]*power[3*j+2];
  }
  CutFemBoundaryDetection::Trim(exactDisc);
  if(exactDisc.size() < 2) return false;
  if(exactDisc.size() == 2 || (exactDisc.size() == 3 && exactDisc[1]*exactDisc[1] == 4*exactDisc[0]*exactDisc[2])) {
    const boost::multiprecision::cpp_rational root = exactDisc.size() == 2 ? boost::multiprecision::cpp_rational(-exactDisc[0]/exactDisc[1]) : boost::multiprecision::cpp_rational(-exactDisc[1]/(2*exactDisc[2]));
    return root > 0 && root < 1 && ((exactMiddle[3]*root+exactMiddle[2])*root+exactMiddle[1])*root+exactMiddle[0] < 0;
  }
  // A component inside a face has a leftmost fiber with D=0 and negative middle control; the root-free perimeter excludes common zeros.
  const int count = CutFemBoundaryDetection::TarskiQuery(exactDisc,{1});
  return count > 0 && CutFemBoundaryDetection::TarskiQuery(exactDisc,exactMiddle) < count;
}

// Coarse full and empty cells have constant integration fields; each thread prepares each constant once.
inline const CutFemLevelSetData& CutFemLevelSetData::GetIntegrationData() const {
  if(_detection != Detection::Boundary || GetPhase() == 0) return *this;
  static thread_local std::array<std::array<std::unique_ptr<CutFemLevelSetData>,2>,6> phases;
  std::unique_ptr<CutFemLevelSetData>& field = phases[_geometry][_boundaryPhase > 0];
  if(!field) field = std::make_unique<CutFemLevelSetData>(_geometry,std::vector<double>(NodalCount(_geometry,FIRST),_boundaryPhase));
  return *field;
}

inline int CutFemLevelSetData::BoundaryNodalPhase(GeomElType geometry, FEOrder family, const std::vector<double>& nodes) {
  const unsigned count = nodes.size()-(family == SECOND ? 1U : 0U);
  const int sign = nodes[0] > 0 ? 1 : -1;
  double minimum = std::abs(nodes[0]), maximum = minimum;
  for(unsigned n = 0; n < count; ++n) {
    const double value = sign*nodes[n];
    if(value <= 0) return 0;
    minimum = std::min(minimum,value);
    maximum = std::max(maximum,value);
  }
  // Every native face Bernstein control has negative interpolation weights summing in magnitude to at most four.
  if(geometry == LINE || family == FIRST || maximum-minimum <= 0.125L*minimum) return sign;
  return 2;
}

inline int CutFemLevelSetData::ClassifyBoundary() const {
  RequireInitialized();
  if(_classified && _phase != 0) return _phase;
  const int nodalPhase = BoundaryNodalPhase(_geometry,_family,_nodalValues);
  if(nodalPhase != 2) return nodalPhase;
  const int sign = _nodalValues[0] > 0 ? 1 : -1;
  _detectionTraces = std::make_shared<DetectionTraces>();
  const unsigned vertices = NodalCount(_geometry,FIRST);
  for(unsigned side = 0; side < GetBoundaryCount(); ++side) {
    const unsigned* facet = CutFemBoundaryDetection::FacetNodes(_geometry,side);
    const GeomElType shape = _dimension == 2 ? LINE : (_geometry == TET || (_geometry == WEDGE && side >= 3) ? TRI : QUAD);
    const unsigned corners = NodalCount(shape,FIRST), edges = shape == LINE ? 1 : corners;
    bool controlsPositive = true;
    long double cornerSum = 0, midSum = 0, scale = 0;
    for(unsigned k = 0; k < edges; ++k) {
      const unsigned first = facet[k], last = facet[(k+1)%corners], mid = facet[corners+k], index = mid-vertices;
      DetectedEdge& edge = _detectionTraces->edges[index];
      if(!(_detectionTraces->checkedEdges & (1U<<index))) {
        edge.count = CutFemBoundaryDetection::EdgeRoots(_nodalValues[std::min(first,last)],_nodalValues[mid],_nodalValues[std::max(first,last)],sign,edge.positiveControl,edge.roots);
        _detectionTraces->checkedEdges |= 1U<<index;
      }
      if(edge.count) return 0;
      controlsPositive = controlsPositive && edge.positiveControl;
      cornerSum += sign*static_cast<long double>(_nodalValues[first]);
      midSum += sign*static_cast<long double>(_nodalValues[mid]);
    }
    if(shape != LINE) {
      const unsigned size = NodalCount(shape,_family);
      scale = cornerSum+midSum;
      long double centerControl = scale;
      if(shape == QUAD && size == 8) centerControl = midSum-0.75L*cornerSum;
      if(size == 9 || size == 7) {
        const long double center = sign*static_cast<long double>(_nodalValues[facet[size-1]]);
        centerControl = shape == QUAD ? 4*center-midSum+cornerSum/4 : 27*center+cornerSum-8*midSum;
        scale += center;
      }
      if(!controlsPositive || centerControl <= 128*std::numeric_limits<long double>::epsilon()*scale) {
        std::vector<double> nodes(size);
        for(unsigned n = 0; n < size; ++n) nodes[n] = _nodalValues[facet[n]];
        const std::shared_ptr<CutFemLevelSetData> face = std::make_shared<CutFemLevelSetData>(shape,nodes,0);
        _detectionTraces->faces[side] = face;
        if(!face->GetPhase() && FaceHasZero(*face,sign)) return 0;
      }
    }
    _detectionTraces->clearFaces |= 1U<<side;
  }
  return sign;
}

inline bool CutFemLevelSetData::AppendDetectedEdgeRoots(unsigned side, unsigned outer, long double lower, long double upper, std::vector<long double>& roots) const {
  if(!_detectionTraces || _dimension != 2 || side >= GetBoundaryCount() || outer >= 2) return false;
  const unsigned* facet = CutFemBoundaryDetection::FacetNodes(_geometry,side);
  return AppendEdgeRoots(facet[0],facet[1],facet[2],outer,lower,upper,roots);
}

inline bool CutFemLevelSetData::AppendDetectedFaceEdgeRoots(unsigned face, unsigned edge, unsigned outer, long double lower, long double upper, std::vector<long double>& roots) const {
  if(!_detectionTraces || _dimension != 3 || face >= GetBoundaryCount() || outer >= 3) return false;
  const GeomElType shape = _geometry == TET || (_geometry == WEDGE && face >= 3) ? TRI : QUAD;
  if(edge >= NodalCount(shape,FIRST)) return false;
  const unsigned* facet = CutFemBoundaryDetection::FacetNodes(_geometry,face);
  const unsigned* local = CutFemBoundaryDetection::FacetNodes(shape,edge);
  return AppendEdgeRoots(facet[local[0]],facet[local[1]],facet[local[2]],outer,lower,upper,roots);
}

inline bool CutFemLevelSetData::AppendEdgeRoots(unsigned first, unsigned last, unsigned mid, unsigned outer, long double lower, long double upper, std::vector<long double>& roots) const {
  const unsigned edge = mid-NodalCount(_geometry,FIRST);
  if(!(_detectionTraces->checkedEdges & (1U<<edge))) return false;
  const DetectedEdge& result = _detectionTraces->edges[edge];
  const std::vector<std::array<long double,3>>& vertices = ReferenceNodes(_geometry);
  if(vertices[first][outer] == vertices[last][outer]) return false;
  const bool reverse = vertices[std::min(first,last)][outer] == 1;
  for(unsigned i = 0; i < result.count; ++i) {
    const long double t = reverse ? 1-result.roots[result.count-1-i] : result.roots[i];
    if(t >= lower && t <= upper) roots.push_back(t);
  }
  return true;
}

#endif
