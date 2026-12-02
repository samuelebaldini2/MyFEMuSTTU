#pragma once

#include "TwoPhaseQuadrature.hpp"

void BestFitLinearInterpolation(std::vector<const double*>& xg, std::vector<double>& psi, std::vector<double>& B) {
  const unsigned n = psi.size();
  const unsigned dim = xg.size();
  const unsigned m = dim + 1;

  if(n == 0) {
    throw std::runtime_error("BestFitLinearInterpolation: empty psi vector");
  }

  for(unsigned d = 0; d < dim; d++) {
    if(xg[d] == nullptr) {
      throw std::runtime_error("BestFitLinearInterpolation: null Gauss coordinate pointer");
    }
  }

  double s2 = 0.;
  double maxAbsPsi = 0.;

  for(unsigned i = 0; i < n; i++) {
    s2 += psi[i] * psi[i];
    maxAbsPsi = std::max(maxAbsPsi, std::fabs(psi[i]));
  }

  s2 /= static_cast<double>(n);

  if(maxAbsPsi <= std::numeric_limits<double>::min() || s2 <= std::numeric_limits<double>::min()) {
    throw std::runtime_error("BestFitLinearInterpolation: degenerate level-set values");
  }

  const double beta = 10.;

  std::vector<double> weights(n, 0.);
  double maxWeight = 0.;

  for(unsigned i = 0; i < n; i++) {
    const double q = psi[i] * psi[i] / s2;
    weights[i] = std::exp(-beta * q);
    maxWeight = std::max(maxWeight, weights[i]);
  }

  if(maxWeight <= std::numeric_limits<double>::min()) {
    throw std::runtime_error("BestFitLinearInterpolation: all weights vanished");
  }

  for(unsigned i = 0; i < n; i++) {
    weights[i] /= maxWeight;
  }

  std::vector<std::vector<double>> M(m, std::vector<double>(m, 0.));
  std::vector<double> F(m, 0.);

  for(unsigned i = 0; i < n; i++) {
    const double f = psi[i];
    const double w = weights[i];

    for(unsigned d = 0; d < dim; d++) {
      F[d] += w * xg[d][i] * f;

      for(unsigned e = 0; e < dim; e++) {
        M[d][e] += w * xg[d][i] * xg[e][i];
      }

      M[d][dim] += w * xg[d][i];
      M[dim][d] += w * xg[d][i];
    }

    M[dim][dim] += w;
    F[dim] += w * f;
  }

  double matrixScale = 0.;

  for(unsigned i = 0; i < m; i++) {
    for(unsigned j = 0; j < m; j++) {
      matrixScale = std::max(matrixScale, std::fabs(M[i][j]));
    }
  }

  if(matrixScale <= std::numeric_limits<double>::min()) {
    throw std::runtime_error("BestFitLinearInterpolation: zero least-squares matrix");
  }

  B = F;

  const double pivotTolerance = 1.e-12;

  for(unsigned k = 0; k < m; k++) {
    unsigned pivot = k;

    for(unsigned i = k + 1; i < m; i++) {
      if(std::fabs(M[i][k]) > std::fabs(M[pivot][k])) {
        pivot = i;
      }
    }

    if(std::fabs(M[pivot][k]) <= pivotTolerance * matrixScale) {
      throw std::runtime_error("BestFitLinearInterpolation: singular least-squares matrix");
    }

    if(pivot != k) {
      std::swap(M[k], M[pivot]);
      std::swap(B[k], B[pivot]);
    }

    for(unsigned i = k + 1; i < m; i++) {
      const double factor = M[i][k] / M[k][k];

      M[i][k] = 0.;

      for(unsigned j = k + 1; j < m; j++) {
        M[i][j] -= factor * M[k][j];
      }

      B[i] -= factor * B[k];
    }
  }

  for(int ii = static_cast<int>(m) - 1; ii >= 0; ii--) {
    const unsigned i = static_cast<unsigned>(ii);

    double rhs = B[i];

    for(unsigned j = i + 1; j < m; j++) {
      rhs -= M[i][j] * B[j];
    }

    if(std::fabs(M[i][i]) <= pivotTolerance * matrixScale) {
      throw std::runtime_error("BestFitLinearInterpolation: singular back substitution");
    }

    B[i] = rhs / M[i][i];
  }

  double normGradient = 0.;

  for(unsigned d = 0; d < dim; d++) {
    normGradient += B[d] * B[d];
  }

  normGradient = std::sqrt(normGradient);

  if(normGradient <= 1.e-12) {
    throw std::runtime_error("BestFitLinearInterpolation: degenerate fitted gradient");
  }

  for(unsigned d = 0; d < m; d++) {
    B[d] /= normGradient;
  }

  double correlation = 0.;

  for(unsigned i = 0; i < n; i++) {
    double fittedPsi = B[dim];

    for(unsigned d = 0; d < dim; d++) {
      fittedPsi += B[d] * xg[d][i];
    }

    correlation += weights[i] * psi[i] * fittedPsi;
  }

  if(correlation < 0.) {
    for(unsigned d = 0; d < m; d++) {
      B[d] *= -1.;
    }
  }
}

#include "../FEFieldExtraction.hpp"

inline bool BestFitQuadraticCandidate(const std::vector<const double*>& xg, const std::vector<double>& normalizedPsi, const std::vector<double>& squareRootWeights, const bool& xSquared, std::vector<double>& B, double& error, double& graphQuality) {
  const unsigned n = static_cast<unsigned>(normalizedPsi.size());
  const unsigned m = 4;
  const double rankTolerance = 1.e-12;
  const double graphTolerance = 1.e-12;

  B.clear();
  error = std::numeric_limits<double>::infinity();
  graphQuality = 0.;

  std::vector<std::vector<double>> matrix(n, std::vector<double>(m, 0.));
  std::vector<double> rhs(n, 0.);
  std::vector<double> columnScale(m, 0.);
  std::vector<unsigned> permutation = {0, 1, 2, 3};

  for(unsigned i = 0; i < n; i++) {
    const double independent = xSquared ? xg[0][i] : xg[1][i];
    const double dependent = xSquared ? xg[1][i] : xg[0][i];
    matrix[i][0] = squareRootWeights[i] * independent * independent;
    matrix[i][1] = squareRootWeights[i] * independent;
    matrix[i][2] = squareRootWeights[i] * dependent;
    matrix[i][3] = squareRootWeights[i];
    rhs[i] = squareRootWeights[i] * normalizedPsi[i];
    for(unsigned j = 0; j < m; j++) columnScale[j] = std::hypot(columnScale[j], matrix[i][j]);
  }

  for(unsigned j = 0; j < m; j++) {
    if(columnScale[j] == 0. || !std::isfinite(columnScale[j])) return false;
    for(unsigned i = 0; i < n; i++) matrix[i][j] /= columnScale[j];
  }

  std::vector<double> reflector(n, 0.);

  for(unsigned k = 0; k < m; k++) {
    unsigned pivot = k;
    double pivotNorm = 0.;

    for(unsigned j = k; j < m; j++) {
      double columnNorm = 0.;
      for(unsigned i = k; i < n; i++) columnNorm = std::hypot(columnNorm, matrix[i][j]);
      if(columnNorm > pivotNorm) {
        pivotNorm = columnNorm;
        pivot = j;
      }
    }

    if(pivotNorm <= rankTolerance) return false;

    if(pivot != k) {
      for(unsigned i = 0; i < n; i++) std::swap(matrix[i][k], matrix[i][pivot]);
      std::swap(permutation[k], permutation[pivot]);
    }

    const double diagonal = -std::copysign(pivotNorm, matrix[k][k]);
    double reflectorNorm = 0.;

    for(unsigned i = k; i < n; i++) {
      reflector[i] = matrix[i][k];
      if(i == k) reflector[i] -= diagonal;
      reflectorNorm = std::hypot(reflectorNorm, reflector[i]);
    }

    if(reflectorNorm == 0.) return false;
    for(unsigned i = k; i < n; i++) reflector[i] /= reflectorNorm;

    for(unsigned j = k; j < m; j++) {
      double projection = 0.;
      for(unsigned i = k; i < n; i++) projection += reflector[i] * matrix[i][j];
      for(unsigned i = k; i < n; i++) matrix[i][j] -= 2. * projection * reflector[i];
    }

    double projection = 0.;
    for(unsigned i = k; i < n; i++) projection += reflector[i] * rhs[i];
    for(unsigned i = k; i < n; i++) rhs[i] -= 2. * projection * reflector[i];

    matrix[k][k] = diagonal;
    for(unsigned i = k + 1; i < n; i++) matrix[i][k] = 0.;
  }

  std::vector<double> solution(m, 0.);
  std::vector<double> coefficients(m, 0.);

  for(int ii = static_cast<int>(m) - 1; ii >= 0; ii--) {
    const unsigned i = static_cast<unsigned>(ii);
    double value = rhs[i];
    for(unsigned j = i + 1; j < m; j++) value -= matrix[i][j] * solution[j];
    solution[i] = value / matrix[i][i];
    if(!std::isfinite(solution[i])) return false;
  }

  for(unsigned j = 0; j < m; j++) {
    coefficients[permutation[j]] = solution[j] / columnScale[permutation[j]];
    if(!std::isfinite(coefficients[permutation[j]])) return false;
  }

  const double gradientScale = std::hypot(2. * std::fabs(coefficients[0]) + std::fabs(coefficients[1]), coefficients[2]);
  if(!std::isfinite(gradientScale) || gradientScale <= graphTolerance * std::max(1., std::fabs(coefficients[3]))) return false;
  if(std::fabs(coefficients[2]) <= graphTolerance * gradientScale) return false;

  double residualNorm = 0.;
  double weightNorm = 0.;

  for(unsigned i = 0; i < n; i++) {
    const double independent = xSquared ? xg[0][i] : xg[1][i];
    const double dependent = xSquared ? xg[1][i] : xg[0][i];
    const double fittedPsi = (coefficients[0] * independent + coefficients[1]) * independent + coefficients[2] * dependent + coefficients[3];
    residualNorm = std::hypot(residualNorm, squareRootWeights[i] * (fittedPsi - normalizedPsi[i]));
    weightNorm = std::hypot(weightNorm, squareRootWeights[i]);
  }

  error = residualNorm / weightNorm;
  if(!std::isfinite(error)) return false;
  graphQuality = std::fabs(coefficients[2]) / gradientScale;
  B.swap(coefficients);
  return true;
}

inline void BestFitQuadraticInterpolation(const std::vector<const double*>& xg, const std::vector<double>& psi, std::vector<double>& BX, std::vector<double>& BY, bool& xSquared) {
  BX.clear();
  BY.clear();
  if(xg.size() != 2 || psi.size() < 4) throw std::runtime_error("BestFitQuadraticInterpolation: requires 2D coordinates and at least four samples");
  if(xg[0] == nullptr || xg[1] == nullptr) throw std::runtime_error("BestFitQuadraticInterpolation: null coordinate pointer");

  const unsigned n = static_cast<unsigned>(psi.size());
  double psiScale = 0.;

  for(unsigned i = 0; i < n; i++) {
    if(!std::isfinite(psi[i]) || !std::isfinite(xg[0][i]) || !std::isfinite(xg[1][i])) throw std::runtime_error("BestFitQuadraticInterpolation: nonfinite input");
    psiScale = std::max(psiScale, std::fabs(psi[i]));
  }

  if(psiScale == 0.) throw std::runtime_error("BestFitQuadraticInterpolation: zero level-set field");

  std::vector<double> normalizedPsi(n, 0.);
  std::vector<double> squareRootWeights(n, 0.);
  double meanSquare = 0.;

  for(unsigned i = 0; i < n; i++) {
    normalizedPsi[i] = psi[i] / psiScale;
    meanSquare += normalizedPsi[i] * normalizedPsi[i];
  }

  meanSquare /= static_cast<double>(n);
  double minimumRatio = std::numeric_limits<double>::infinity();

  for(unsigned i = 0; i < n; i++) minimumRatio = std::min(minimumRatio, normalizedPsi[i] * normalizedPsi[i] / meanSquare);

  const double beta = 100.;
  for(unsigned i = 0; i < n; i++) squareRootWeights[i] = std::exp(-0.5 * beta * (normalizedPsi[i] * normalizedPsi[i] / meanSquare - minimumRatio));

  double errorX = 0.;
  double errorY = 0.;
  double graphQualityX = 0.;
  double graphQualityY = 0.;

  const bool validX = BestFitQuadraticCandidate(xg, normalizedPsi, squareRootWeights, true, BX, errorX, graphQualityX);
  const bool validY = BestFitQuadraticCandidate(xg, normalizedPsi, squareRootWeights, false, BY, errorY, graphQualityY);

  if(!validX && !validY) throw std::runtime_error("BestFitQuadraticInterpolation: neither parabola fit is usable");

  if(!validY) xSquared = true;
  else if(!validX) xSquared = false;
  else {
    const double tieTolerance = 100. * std::numeric_limits<double>::epsilon() * std::max(1., std::max(errorX, errorY));
    if(std::fabs(errorX - errorY) > tieTolerance) xSquared = errorX < errorY;
    else xSquared = graphQualityX >= graphQualityY;
  }

  for(unsigned i = 0; i < BX.size(); i++) {
    BX[i] *= psiScale;
    if(!std::isfinite(BX[i])) throw std::runtime_error("BestFitQuadraticInterpolation: coefficient overflow");
  }

  for(unsigned i = 0; i < BY.size(); i++) {
    BY[i] *= psiScale;
    if(!std::isfinite(BY[i])) throw std::runtime_error("BestFitQuadraticInterpolation: coefficient overflow");
  }
}

inline double Quad9CheckValues(const std::vector<double>& psi, const double tolerance) {
  if(psi.size() != 9) throw std::runtime_error("QUAD9 reconstruction requires nine nodal values");
  if(!std::isfinite(tolerance) || tolerance <= 0. || tolerance >= 1.) throw std::runtime_error("Invalid QUAD9 reconstruction tolerance");
  double scale = 0.;
  for(unsigned i = 0; i < 9; i++) {
    if(!std::isfinite(psi[i])) throw std::runtime_error("Nonfinite QUAD9 nodal value");
    scale = std::max(scale, std::fabs(psi[i]));
  }
  if(scale == 0.) throw std::runtime_error("Identically zero QUAD9 level set");
  return scale;
}

inline void Quad9PolynomialCoefficients(const std::vector<double>& psi, std::vector<std::vector<double>>& C) {
  Quad9CheckValues(psi, 1.e-12);

  std::vector<std::vector<std::vector<double>>> coefficients;
  ExtractFEFieldPolynomial<double>(QUAD, 2, psi, coefficients);

  C.assign(3, std::vector<double>(3, 0.));

  for(unsigned i = 0; i < 3; i++) {
    for(unsigned j = 0; j < 3; j++) {
      C[i][j] = coefficients[i][j][0];
    }
  }
}

inline double Quad9PolynomialValue(const std::vector<std::vector<double>>& C, const double x, const double y) {
  double value = 0.;
  for(int i = 2; i >= 0; i--) value = value * x + (C[i][2] * y + C[i][1]) * y + C[i][0];
  return value;
}

inline void Quad9AddIntervalRoot(const double value, std::vector<double>& roots, const double tolerance) {
  if(!std::isfinite(value) || value < -1. - tolerance || value > 1. + tolerance) return;
  const double root = std::max(-1., std::min(1., value));
  for(unsigned i = 0; i < roots.size(); i++) {
    if(std::fabs(root - roots[i]) <= tolerance) return;
  }
  roots.push_back(root);
}

inline bool Quad9QuadraticRoots(double a, double b, double c, std::vector<double>& roots, const double tolerance) {
  roots.clear();
  const double scale = std::max(std::fabs(a), std::max(std::fabs(b), std::fabs(c)));
  if(scale == 0.) return false;
  a /= scale;
  b /= scale;
  c /= scale;
  if(a == 0.) {
    if(b != 0.) Quad9AddIntervalRoot(-c / b, roots, tolerance);
    return true;
  }
  double discriminant = std::fma(b, b, -4. * a * c);
  const double roundoff = 32. * std::numeric_limits<double>::epsilon() * (b * b + std::fabs(4. * a * c));
  if(discriminant < -roundoff) return true;
  if(discriminant <= 0.) {
    Quad9AddIntervalRoot(-0.5 * b / a, roots, tolerance);
    return true;
  }
  const double q = -0.5 * (b + std::copysign(std::sqrt(discriminant), b));
  Quad9AddIntervalRoot(q / a, roots, tolerance);
  Quad9AddIntervalRoot(c / q, roots, tolerance);
  std::sort(roots.begin(), roots.end());
  return true;
}

inline bool Quad9BoundaryZeros(const std::vector<double>& psi, std::vector<std::vector<double>>& intersections, const double tolerance) {
  const unsigned nodes[4][3] = {{0, 4, 1}, {1, 5, 2}, {3, 6, 2}, {0, 7, 3}};
  intersections.clear();
  for(unsigned edge = 0; edge < 4; edge++) {
    const double scale = std::max(std::fabs(psi[nodes[edge][0]]), std::max(std::fabs(psi[nodes[edge][1]]), std::fabs(psi[nodes[edge][2]])));
    if(scale == 0.) {
      intersections.clear();
      return false;
    }
    const double left = psi[nodes[edge][0]] / scale;
    const double middle = psi[nodes[edge][1]] / scale;
    const double right = psi[nodes[edge][2]] / scale;
    std::vector<double> roots;
    Quad9QuadraticRoots(0.5 * (left + right) - middle, 0.5 * (right - left), middle, roots, tolerance);
    for(unsigned r = 0; r < roots.size(); r++) {
      std::vector<double> point(2, 0.);
      if(edge == 0 || edge == 2) {
        point[0] = roots[r];
        point[1] = edge == 0 ? -1. : 1.;
      }
      else {
        point[0] = edge == 1 ? 1. : -1.;
        point[1] = roots[r];
      }
      bool duplicate = false;
      for(unsigned p = 0; p < intersections.size(); p++) {
        if(std::hypot(point[0] - intersections[p][0], point[1] - intersections[p][1]) <= 4. * tolerance) duplicate = true;
      }
      if(!duplicate) intersections.push_back(point);
    }
  }
  std::sort(intersections.begin(), intersections.end());
  return true;
}

inline void GetQuad9ZeroIntersections(const std::vector<double>& psi, std::vector<std::vector<double>>& intersections, const double tolerance = 1.e-12) {
  Quad9CheckValues(psi, tolerance);
  if(!Quad9BoundaryZeros(psi, intersections, tolerance)) throw std::runtime_error("QUAD9 zero set contains an entire element edge");
}

inline void Quad9BernsteinCoefficients(const std::vector<std::vector<double>>& C, std::vector<std::vector<double>>& B) {
  const double transform[3][3] = {{1., -1., 1.}, {1., 0., -1.}, {1., 1., 1.}};
  B.assign(3, std::vector<double>(3, 0.));
  for(unsigned i = 0; i < 3; i++) {
    for(unsigned j = 0; j < 3; j++) {
      for(unsigned p = 0; p < 3; p++) {
        for(unsigned q = 0; q < 3; q++) B[i][j] += transform[i][p] * C[p][q] * transform[j][q];
      }
    }
  }
}

inline void Quad9SplitBernstein(const std::vector<std::vector<double>>& B, const bool splitX, std::vector<std::vector<double>>& first, std::vector<std::vector<double>>& second) {
  first.assign(3, std::vector<double>(3, 0.));
  second.assign(3, std::vector<double>(3, 0.));
  for(unsigned i = 0; i < 3; i++) {
    const double a = splitX ? B[0][i] : B[i][0];
    const double b = splitX ? B[1][i] : B[i][1];
    const double c = splitX ? B[2][i] : B[i][2];
    const double left = 0.5 * (a + b);
    const double right = 0.5 * (b + c);
    const double middle = 0.5 * (left + right);
    if(splitX) {
      first[0][i] = a;
      first[1][i] = left;
      first[2][i] = middle;
      second[0][i] = middle;
      second[1][i] = right;
      second[2][i] = c;
    }
    else {
      first[i][0] = a;
      first[i][1] = left;
      first[i][2] = middle;
      second[i][0] = middle;
      second[i][1] = right;
      second[i][2] = c;
    }
  }
}

inline bool Quad9RegularGraph(const std::vector<std::vector<double>>& B, const bool xSquared, const double sign, const double widthX, const double widthY, const double tolerance, const unsigned depth, unsigned& visited) {
  visited++;
  if(visited > 8192) return false;
  double minimum = B[0][0];
  double maximum = B[0][0];
  double scale = 1.;
  for(unsigned i = 0; i < 3; i++) {
    for(unsigned j = 0; j < 3; j++) {
      minimum = std::min(minimum, B[i][j]);
      maximum = std::max(maximum, B[i][j]);
      scale = std::max(scale, std::fabs(B[i][j]));
    }
  }
  const double roundoff = 128. * std::numeric_limits<double>::epsilon() * scale;
  if(minimum > tolerance + roundoff || maximum < -tolerance - roundoff) return true;
  double minimumDerivative = std::numeric_limits<double>::infinity();
  const double width = xSquared ? widthY : widthX;
  for(unsigned i = 0; i < 3; i++) {
    for(unsigned j = 0; j < 2; j++) {
      const double difference = xSquared ? B[i][j + 1] - B[i][j] : B[j + 1][i] - B[j][i];
      minimumDerivative = std::min(minimumDerivative, sign * 2. * difference / width);
    }
  }
  if(minimumDerivative > tolerance + 2. * roundoff / width) return true;
  if(depth == 24) return false;
  const bool splitX = widthX >= widthY;
  std::vector<std::vector<double>> first;
  std::vector<std::vector<double>> second;
  Quad9SplitBernstein(B, splitX, first, second);
  const double nextWidthX = splitX ? 0.5 * widthX : widthX;
  const double nextWidthY = splitX ? widthY : 0.5 * widthY;
  if(!Quad9RegularGraph(first, xSquared, sign, nextWidthX, nextWidthY, tolerance, depth + 1, visited)) return false;
  return Quad9RegularGraph(second, xSquared, sign, nextWidthX, nextWidthY, tolerance, depth + 1, visited);
}

inline bool Quad9ParabolaCandidate(const std::vector<std::vector<double>>& C, const std::vector<std::vector<double>>& bernstein, const std::vector<std::vector<double>>& intersections, const bool xSquared, std::vector<double>& B, std::vector<std::vector<double>>& points, const double tolerance) {
  B.clear();
  points.clear();
  const unsigned independent = xSquared ? 0 : 1;
  const unsigned dependent = 1 - independent;
  const unsigned first = intersections[0][independent] <= intersections[1][independent] ? 0 : 1;
  const unsigned last = 1 - first;
  const double middle = 0.5 * (intersections[first][independent] + intersections[last][independent]);
  const double halfSpan = 0.5 * (intersections[last][independent] - intersections[first][independent]);
  if(halfSpan <= 32. * tolerance) return false;

  std::vector<double> slice(3, 0.);
  for(unsigned i = 0; i < 3; i++) slice[i] = xSquared ? (C[2][i] * middle + C[1][i]) * middle + C[0][i] : (C[i][2] * middle + C[i][1]) * middle + C[i][0];
  std::vector<double> roots;
  if(!Quad9QuadraticRoots(slice[2], slice[1], slice[0], roots, tolerance) || roots.size() != 1) return false;
  if(std::fabs(roots[0]) >= 1. - tolerance) return false;
  const double transverseDerivative = 2. * slice[2] * roots[0] + slice[1];
  if(std::fabs(transverseDerivative) <= tolerance) return false;
  const double sign = transverseDerivative > 0. ? 1. : -1.;
  unsigned visited = 0;
  if(!Quad9RegularGraph(bernstein, xSquared, sign, 2., 2., tolerance, 0, visited)) return false;

  const double firstValue = intersections[first][dependent];
  const double lastValue = intersections[last][dependent];
  const double alpha = ((firstValue - roots[0]) + (lastValue - roots[0])) / (2. * halfSpan * halfSpan);
  const double beta = (lastValue - firstValue) / (2. * halfSpan) - 2. * alpha * middle;
  const double gamma = roots[0] - (alpha * middle + beta) * middle;
  std::vector<double> candidate = {-sign * alpha, -sign * beta, sign, -sign * gamma};
  for(unsigned i = 0; i < 4; i++) {
    if(!std::isfinite(candidate[i])) return false;
  }
  std::vector<std::vector<double>> candidatePoints(3, std::vector<double>(2, 0.));
  candidatePoints[0] = intersections[first];
  candidatePoints[1][independent] = middle;
  candidatePoints[1][dependent] = roots[0];
  candidatePoints[2] = intersections[last];
  for(unsigned i = 0; i < 3; i++) {
    const double t = candidatePoints[i][independent];
    const double value = (candidate[0] * t + candidate[1]) * t + candidate[2] * candidatePoints[i][dependent] + candidate[3];
    if(std::fabs(value) > 32. * tolerance) return false;
    if(std::fabs(Quad9PolynomialValue(C, candidatePoints[i][0], candidatePoints[i][1])) > 32. * tolerance) return false;
  }

  const double nodes[9][2] = {{-1., -1.}, {1., -1.}, {1., 1.}, {-1., 1.}, {0., -1.}, {1., 0.}, {0., 1.}, {-1., 0.}, {0., 0.}};
  std::vector<double> fittedValues(9, 0.);
  for(unsigned i = 0; i < 9; i++) fittedValues[i] = (candidate[0] * nodes[i][independent] + candidate[1]) * nodes[i][independent] + candidate[2] * nodes[i][dependent] + candidate[3];
  std::vector<std::vector<double>> fittedIntersections;
  if(!Quad9BoundaryZeros(fittedValues, fittedIntersections, tolerance) || fittedIntersections.size() != 2) return false;
  for(unsigned i = 0; i < 2; i++) {
    double distance = std::numeric_limits<double>::infinity();
    for(unsigned j = 0; j < 2; j++) distance = std::min(distance, std::hypot(fittedIntersections[i][0] - intersections[j][0], fittedIntersections[i][1] - intersections[j][1]));
    if(distance > 32. * tolerance) return false;
  }
  B.swap(candidate);
  points.swap(candidatePoints);
  return true;
}

inline void BuildQuad9Parabola(const std::vector<double>& psi, std::vector<double>& BX, std::vector<double>& BY, bool& xSquared, std::vector<std::vector<double>>& points, const double tolerance = 1.e-12) {
  BX.clear();
  BY.clear();
  points.clear();
  const double scale = Quad9CheckValues(psi, tolerance);
  std::vector<std::vector<double>> intersections;
  GetQuad9ZeroIntersections(psi, intersections, tolerance);
  if(intersections.size() != 2) throw std::runtime_error("QUAD9 parabola requires exactly two distinct boundary intersections");

  std::vector<double> normalizedPsi(9, 0.);
  for(unsigned i = 0; i < 9; i++) normalizedPsi[i] = psi[i] / scale;
  std::vector<std::vector<double>> C;
  Quad9PolynomialCoefficients(normalizedPsi, C);
  std::vector<std::vector<double>> bernstein;
  Quad9BernsteinCoefficients(C, bernstein);
  std::vector<std::vector<double>> pointsX;
  std::vector<std::vector<double>> pointsY;
  const bool validX = Quad9ParabolaCandidate(C, bernstein, intersections, true, BX, pointsX, tolerance);
  const bool validY = Quad9ParabolaCandidate(C, bernstein, intersections, false, BY, pointsY, tolerance);
  if(!validX && !validY) throw std::runtime_error("QUAD9 zero contour cannot be verified as a single admissible X or Y graph");

  if(!validY) xSquared = true;
  else if(!validX) xSquared = false;
  else xSquared = std::fabs(intersections[1][0] - intersections[0][0]) >= std::fabs(intersections[1][1] - intersections[0][1]);
  points = xSquared ? pointsX : pointsY;
}

inline void BuildQuad9Parabola(const std::vector<double>& psi, std::vector<double>& BX, std::vector<double>& BY, bool& xSquared) {
  std::vector<std::vector<double>> points;
  BuildQuad9Parabola(psi, BX, BY, xSquared, points);
}

double FindLevelSetZeroOnNodalLine(Mesh* msh, Solution* sol, const unsigned psiIndex, const unsigned psiType, const std::vector<double>& lineCoordinates, const double coordTol = 1.e-12, const double psiTol = 1.e-14) {
  const unsigned dim = msh->GetDimension();
  const unsigned iproc = msh->processor_id();
  const unsigned xType = 2;

  if(lineCoordinates.size() != dim - 1u) {
    throw std::runtime_error("FindLevelSetZeroOnNodalLine: lineCoordinates must have dim - 1 entries");
  }

  struct LineNode {
    unsigned dof;
    double xVertical;
    double psi;
  };

  std::vector<unsigned> localDof;
  std::vector<double> localX;
  std::vector<double> localPsi;

  for(unsigned iel = msh->_elementOffset[iproc]; iel < msh->_elementOffset[iproc + 1u]; ++iel) {
    const unsigned nDofsPsi = msh->GetElementDofNumber(iel, psiType);
    const unsigned nDofsX = msh->GetElementDofNumber(iel, xType);

    if(nDofsPsi != nDofsX) {
      throw std::runtime_error("FindLevelSetZeroOnNodalLine: psi and coordinate spaces must have the same nodal structure");
    }

    for(unsigned i = 0; i < nDofsPsi; ++i) {
      const unsigned psiDof = msh->GetSolutionDof(i, iel, psiType);
      const unsigned xDof = msh->GetSolutionDof(i, iel, xType);

      bool onLine = true;

      for(unsigned d = 0; d < dim - 1u; ++d) {
        const double xd = (*msh->_topology->_Sol[d])(xDof);

        if(std::abs(xd - lineCoordinates[d]) > coordTol) {
          onLine = false;
        }
      }

      if(!onLine) {
        continue;
      }

      const double xVertical = (*msh->_topology->_Sol[dim - 1u])(xDof);
      const double psiValue = (*sol->_Sol[psiIndex])(psiDof);

      localDof.push_back(psiDof);
      localX.push_back(xVertical);
      localPsi.push_back(psiValue);
    }
  }

  int nprocs = 1;

  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  const int localSize = static_cast<int>(localDof.size());

  std::vector<int> counts(nprocs, 0);
  std::vector<int> displs(nprocs, 0);

  MPI_Allgather(&localSize, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

  int globalSize = 0;

  for(int p = 0; p < nprocs; ++p) {
    displs[p] = globalSize;
    globalSize += counts[p];
  }

  std::vector<unsigned> globalDof(globalSize);
  std::vector<double> globalX(globalSize);
  std::vector<double> globalPsi(globalSize);

  MPI_Allgatherv(localDof.data(), localSize, MPI_UNSIGNED, globalDof.data(), counts.data(), displs.data(), MPI_UNSIGNED, MPI_COMM_WORLD);

  MPI_Allgatherv(localX.data(), localSize, MPI_DOUBLE, globalX.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

  MPI_Allgatherv(localPsi.data(), localSize, MPI_DOUBLE, globalPsi.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

  std::vector<LineNode> nodes(globalSize);

  for(int i = 0; i < globalSize; ++i) {
    nodes[i].dof = globalDof[i];
    nodes[i].xVertical = globalX[i];
    nodes[i].psi = globalPsi[i];
  }

  std::sort(nodes.begin(), nodes.end(), [](const LineNode & a, const LineNode & b) {
    return a.dof < b.dof;
  });

  nodes.erase(std::unique(nodes.begin(), nodes.end(), [](const LineNode & a, const LineNode & b) {
    return a.dof == b.dof;
  }), nodes.end());

  std::sort(nodes.begin(), nodes.end(), [](const LineNode & a, const LineNode & b) {
    return a.xVertical < b.xVertical;
  });

  if(nodes.size() < 2u) {
    throw std::runtime_error("FindLevelSetZeroOnNodalLine: fewer than two nodes found on line");
  }

  std::vector<double> roots;

  for(const LineNode& node : nodes) {
    if(std::abs(node.psi) <= psiTol) {
      roots.push_back(node.xVertical);
    }
  }

  for(unsigned i = 0; i + 1u < nodes.size(); ++i) {
    const double psi0 = nodes[i].psi;
    const double psi1 = nodes[i + 1u].psi;

    if(psi0 * psi1 < 0.0) {
      const double x0 = nodes[i].xVertical;
      const double x1 = nodes[i + 1u].xVertical;

      const double root = x0 - psi0 * (x1 - x0) / (psi1 - psi0);

      roots.push_back(root);
    }
  }

  std::sort(roots.begin(), roots.end());

  roots.erase(std::unique(roots.begin(), roots.end(), [coordTol](const double a, const double b) {
    return std::abs(a - b) <= coordTol;
  }), roots.end());

  if(roots.empty()) {
    throw std::runtime_error("FindLevelSetZeroOnNodalLine: no zero crossing found");
  }

  if(roots.size() != 1u) {
    throw std::runtime_error("FindLevelSetZeroOnNodalLine: multiple zero crossings found");
  }

  return roots[0];
}
