#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace unsupported_pressure {

// The same viscous/inertial pressure scale used by the pressure ghost penalty.
inline double MeanFreePressureCoefficient(const double gamma, const double mu,
                                          const double rho, const double h,
                                          const double dt) {
  if(!std::isfinite(gamma) || gamma < 0. ||
     !std::isfinite(mu) || mu < 0. ||
     !std::isfinite(rho) || rho < 0. ||
     !std::isfinite(h) || h <= 0. ||
     !std::isfinite(dt) || dt <= 0.) {
    throw std::invalid_argument("Invalid mean-free pressure stabilization scale");
  }
  const long double denominator = static_cast<long double>(mu) +
      static_cast<long double>(rho) * h * h / dt;
  if(!std::isfinite(denominator) || denominator <= 0.) {
    throw std::invalid_argument("Mean-free pressure scale requires positive viscosity or inertia");
  }
  const double coefficient = static_cast<double>(gamma / denominator);
  if(!std::isfinite(coefficient)) {
    throw std::overflow_error("Nonfinite mean-free pressure stabilization coefficient");
  }
  return coefficient;
}

// Return the row-major local matrix coefficient * (M - m*m^T/V), where
// M_ij = sum_q weights[q]*shape[q][i]*shape[q][j], m_i = sum_q weights[q]*shape[q][i]
// and V = sum_q weights[q]. Use NONNEGATIVE FULL-CELL quadrature weights, including
// the physical Jacobian and (for axisymmetry) radius. Cut-fit weights can be
// negative and must not be passed here. Shape functions must form a partition
// of unity, so equal pressure coefficients represent a physical constant.
//
// This projects out the mean of EACH CELL. For a connected continuous Q1
// pressure patch, shared DOFs make its remaining constant a component constant.
// It creates no couplings beyond the ordinary element pressure block. It does
// not stabilize a component's mean or establish an inf-sup bound for that mode.
// Piecewise constant pressure is intentionally rejected: its local projection
// would be identically zero and would not supply the intended stabilization.
inline std::vector<double> BuildMeanFreePressureMatrix(
    const std::vector<double>& weights,
    const std::vector<std::vector<double>>& shape,
    const double coefficient) {
  if(weights.empty() || weights.size() != shape.size() ||
     !std::isfinite(coefficient) || coefficient < 0.) {
    throw std::invalid_argument("Invalid mean-free pressure quadrature or coefficient");
  }
  const std::size_t n = shape.front().size();
  if(n < 2u || n > std::numeric_limits<std::size_t>::max() / n) {
    throw std::invalid_argument("Mean-free pressure stabilization requires a nonconstant local basis");
  }

  double maximumWeight = 0.;
  for(std::size_t q = 0; q < weights.size(); ++q) {
    if(!std::isfinite(weights[q]) || weights[q] < 0. || shape[q].size() != n) {
      throw std::invalid_argument("Mean-free pressure weights must be finite and nonnegative");
    }
    maximumWeight = std::max(maximumWeight, weights[q]);
    long double sum = 0., absoluteSum = 0.;
    for(std::size_t i = 0; i < n; ++i) {
      if(!std::isfinite(shape[q][i])) {
        throw std::invalid_argument("Nonfinite mean-free pressure shape function");
      }
      sum += shape[q][i];
      absoluteSum += std::abs(static_cast<long double>(shape[q][i]));
    }
    const long double tolerance = 256.L * std::numeric_limits<double>::epsilon() *
        std::max(1.L, absoluteSum);
    if(std::abs(sum - 1.L) > tolerance) {
      throw std::invalid_argument("Mean-free pressure basis must form a partition of unity");
    }
  }
  if(maximumWeight <= 0.) {
    throw std::invalid_argument("Mean-free pressure quadrature has zero measure");
  }

  // Scale weights before summation and center before taking products. This
  // avoids the cancellation in a direct M - m*m^T/V calculation and permits
  // very small/large physical cells without overflowing the weighted means.
  long double normalizedMeasure = 0.;
  std::vector<long double> mean(n - 1u, 0.);
  for(std::size_t q = 0; q < weights.size(); ++q) {
    const long double w = static_cast<long double>(weights[q]) / maximumWeight;
    normalizedMeasure += w;
    for(std::size_t i = 0; i + 1u < n; ++i) mean[i] += w * shape[q][i];
  }
  if(!std::isfinite(normalizedMeasure) || normalizedMeasure <= 0.) {
    throw std::overflow_error("Invalid mean-free pressure quadrature measure");
  }
  for(std::size_t i = 0; i + 1u < n; ++i) mean[i] /= normalizedMeasure;

  std::vector<long double> covariance(n * n, 0.);
  std::vector<long double> centered(n - 1u, 0.);
  for(std::size_t q = 0; q < weights.size(); ++q) {
    const long double w = static_cast<long double>(weights[q]) / maximumWeight;
    for(std::size_t i = 0; i + 1u < n; ++i) {
      centered[i] = static_cast<long double>(shape[q][i]) - mean[i];
    }
    for(std::size_t i = 0; i + 1u < n; ++i) {
      for(std::size_t j = i; j + 1u < n; ++j) {
        covariance[i * n + j] += w * centered[i] * centered[j];
      }
    }
  }

  const long double scale = static_cast<long double>(coefficient) * maximumWeight;
  std::vector<double> matrix(n * n, 0.);
  for(std::size_t i = 0; i + 1u < n; ++i) {
    for(std::size_t j = i; j + 1u < n; ++j) {
      const double value = static_cast<double>(scale * covariance[i * n + j]);
      if(!std::isfinite(value)) {
        throw std::overflow_error("Nonfinite mean-free pressure matrix entry");
      }
      matrix[i * n + j] = matrix[j * n + i] = value;
    }
  }

  // Complete the dependent shape function by partition of unity. In exact
  // arithmetic this is the same covariance matrix, with a constant kernel.
  // Use the same double-precision summation order as a row sum to retain that
  // kernel to roundoff after conversion from long double.
  for(std::size_t i = 0; i + 1u < n; ++i) {
    double sum = 0.;
    for(std::size_t j = 0; j + 1u < n; ++j) sum += matrix[i * n + j];
    if(!std::isfinite(sum)) {
      throw std::overflow_error("Nonfinite mean-free pressure matrix row");
    }
    matrix[i * n + n - 1u] = matrix[(n - 1u) * n + i] = -sum;
  }
  double sum = 0.;
  for(std::size_t j = 0; j + 1u < n; ++j) sum += matrix[(n - 1u) * n + j];
  if(!std::isfinite(sum)) {
    throw std::overflow_error("Nonfinite mean-free pressure matrix diagonal");
  }
  matrix[n * n - 1u] = -sum;
  return matrix;
}

} // namespace unsupported_pressure
