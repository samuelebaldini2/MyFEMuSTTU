#include "RisingBubble.hpp"

int main(int argc, char** argv) {
  try {
    const ex48::Options options(argc, argv);
    femus::FemusInit init(argc, argv, MPI_COMM_WORLD);
    ex48::runRisingBubble(options);
  } catch (const std::exception& error) {
    std::cerr << "ex48: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
