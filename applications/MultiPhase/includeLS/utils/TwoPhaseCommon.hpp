#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../RungeKutta.hpp"
#include "../BBoxToIel.hpp"
#include "../Shape.hpp"
#include "../Boundary.hpp"
#include "../GradientApproximation.hpp"
#include "CutFemWeight.hpp"
#include "CDWeights.hpp"
#include "MultiLevelProblem.hpp"
typedef double TypeIO;
// typedef cpp_bin_float_oct TypeA;
typedef long double TypeA;
typedef cpp_bin_float_oct oct;

const RungeKutta::VelKind velocityType = RungeKutta::VelKind::Zero;
