cmake_minimum_required(VERSION 3.15)
project(${APP_FOLDER_NAME_PARENT}_ex48)
femusMacroBuildApplication(ex48 ${PROJECT_NAME})

# The project macro links the bundled static archives by filename.
foreach(dependency IN ITEMS adept b64 jsoncpp)
  if(TARGET ${dependency})
    add_dependencies(${PROJECT_NAME} ${dependency})
  endif()
endforeach()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(${PROJECT_NAME} OpenMP::OpenMP_CXX)
  target_compile_definitions(${PROJECT_NAME} PRIVATE FEMUS_USE_OPENMP=1)
endif()

configure_file(run_ex48.sh run_ex48.sh COPYONLY)
configure_file(check_rb1.py check_rb1.py COPYONLY)
configure_file(run_benchmarks.sh run_benchmarks.sh COPYONLY)
configure_file(compare_bubbles.py compare_bubbles.py COPYONLY)
configure_file(input/benchmark.options input/benchmark.options COPYONLY)
add_executable(ex48_mass_test EXCLUDE_FROM_ALL test_mass.cpp)
target_link_libraries(ex48_mass_test PRIVATE Eigen3::Eigen)
